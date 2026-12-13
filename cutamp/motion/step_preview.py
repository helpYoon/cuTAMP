"""Motion generation (paper §III-E): connect the searched foot commands to supported pick/place trajectories in the
learned model."""

import gc
from copy import copy, deepcopy
from dataclasses import replace
from threading import local
from time import monotonic

import torch
from curobo._src.collision.attachment_manager import AttachmentManager
from curobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
from curobo.kinematics import Kinematics
from curobo.types import JointState, Pose, ToolPoseCriteria

from cutamp._curobo_internals import reset_planner
from cutamp.motion import motion_solver as ms
from cutamp.robots.curobo import MOTION_INTERPOLATION_DT, get_kinematics, curobo_cfg
from cutamp.utils.common import check_deadline
from cutamp.stepping.landing_predictor import prediction_precision
from cutamp.optimization.loop.plan_optimization import landing_constraint_rows
from cutamp.optimization.loop.plan_result import _take
from cutamp.optimization.objective.balance import fk_state, hand_poses
from cutamp.optimization.objective.judging import IKTol
from cutamp.stepping.step_validation import (
    CONTROL_DT,
    StepStateAdapter,
    boundary_errors,
    compatible_boundary,
    validate_step_geometry,
)
from cutamp.stepping.chart import ROOM, chart_heading, chart_key, charted, from_room, to_room
from cutamp.stepping.stance import stance_joint_limits
from cutamp.stepping.step_set import source_urdf
from cutamp.utils.common import get_world_cfg


_PLANNERS = local()  # each worker thread's fallback cache (run_planners)

#: The obstacle kinds of a cuRobo scene, each with its own storage in a planner (``SceneData.from_scene_cfg``).
_OBSTACLE_KINDS = ("cuboid", "capsule", "cylinder", "mesh", "voxel")


def run_planners() -> dict:
    """The fallback cache a plan's tries share (``PredictedSteppedMotion.fallback_planner``), which this worker thread
    keeps between plans (a captured graph's replay buffers belong to its worker): the next plan resets the planner
    the last one built and loads its own scene into it. Building one for every plan costs about 3.7 s a plan on the T2
    (1.3 s to build it, 2.4 s to capture its graphs again; blocks at 0.75 m).

    Each call marks the scene as not loaded, so the plan's first try loads it: the scene object may be the last
    plan's, changed since.

    GPU memory: while a planner is kept its captured graphs are alive, so a run's end does not free torch's cuBLAS
    workspaces (``cutamp.algorithm.free_cublas_workspaces``). They stop growing on their own: each graph capture
    takes a stream from torch's pool of 32, and a thread that multiplies matrices on a stream gets one 8.125 MiB
    workspace for it. Two threads do, the caller's and autograd's (the backward), so at most 2 x 32 x 8.125 = 520 MiB
    in a process. Measured: 520.00 MiB with every pair made, after which each T2 plan of blocks at 0.75 m kept
    0.25 MiB."""
    if not hasattr(_PLANNERS, "cache"):
        _PLANNERS.cache = {}
    _PLANNERS.cache.pop("env", None)
    return _PLANNERS.cache


def _obstacle_counts(scene) -> dict:
    return {kind: len(getattr(scene, kind, None) or ()) for kind in _OBSTACLE_KINDS}


def _holds(planners, world, scene) -> bool:
    """Whether the kept fallback of ``planners`` can plan on ``world``: it was built for this robot model on this
    device with its heading joint locked at the heading ``world``'s is (the start stance's), and its obstacle storage holds ``scene``, the scene to load into it (None: its own is loaded). cuRobo
    sizes the storage when the planner is built, for as many obstacles of each kind as that scene has
    (``SceneData.from_scene_cfg``), and loading a scene past it raises."""
    same_robot = planners["model"] is world.model and planners["device"] == world.device_cfg.device
    same_robot = same_robot and abs(planners["heading"] - world.locked_heading) <= 1e-6
    return same_robot and (scene is None
                           or all(n <= planners["holds"][kind] for kind, n in _obstacle_counts(scene).items()))


def _drop_on_curobo_error(planner, planners):
    """Make an error out of ``planner.plan_cspace``, raised inside cuRobo (a capture error, an out-of-memory warm-up, a
    launch error), drop ``planner`` from the run's fallback cache ``planners``: the failure may have left its graphs
    and buffers half made, so the next try builds a fresh one (``PredictedSteppedMotion.fallback_planner``, which
    first frees this one). cuTAMP's own rejections (the balance gate's, a plan cuRobo calls failed, a line check) are
    raised after ``plan_cspace`` returns and keep it."""
    plan_cspace = planner.plan_cspace

    def dropping(*args, **kwargs):
        try:
            return plan_cspace(*args, **kwargs)
        except Exception:
            if planners.get("start") is planner:
                del planners["start"]
                planners["dropped"] = True
            raise

    planner.plan_cspace = dropping


def set_stance_base_limits(cfg, soles, model, *, heading):
    """Write the virtual-base XY range of the stance ``soles`` (two sole poses x, y, yaw), both legs' reach boxes
    intersected (:func:`cutamp.stepping.stance.stance_joint_limits`, ``model``'s boxes), into the kinematics ``cfg``'s
    base limits: along the chart of ``heading``, the one ``cfg`` locks its heading joint at."""
    soles = torch.as_tensor(soles, dtype=torch.float64)
    if soles.shape != (2, 3) or not torch.isfinite(soles).all():
        raise ValueError("Expected two finite sole poses (x, y, yaw)")
    none = torch.zeros(2, dtype=torch.float64)
    lower, upper = stance_joint_limits(soles, none, none, model=model, heading=heading)
    if (lower >= upper).any():
        raise ValueError("The two leg workspaces have no shared virtual-base XY range")
    for k, axis in enumerate("xy"):
        cfg["extra_links"]["base_link_" + axis]["joint_limits"] = [float(lower[k]), float(upper[k])]


def _check_issued_landings(predictor, initial, order, commands, prediction, model):
    """Check the searched controller domain and the phase and landing requirements of ``model``'s robot again at
    issue."""
    before = predictor.model.feet(initial.tensors[:6])[0]
    rows, phase_ok = landing_constraint_rows(predictor, before, order, commands, prediction, model)
    if not phase_ok.all() or not (torch.cat([v.flatten() for v in rows.values()]) <= 0).all():
        raise ValueError("Reissued commands violate the controller domain, phase or landing limits")


#: The projection's iterations from a pick or place posture to an approach target 5 cm away.
APPROACH_ITERS = 10


def sole_tracking_scale(held) -> float:
    """The motion stage's cuRobo fallback holds both soles on the stance by a pose cost at every waypoint; this is that
    cost's non-terminal scale (``ToolPoseCriteria.track_position_and_orientation``) on a stance the robot enters
    holding ``held`` (``{arm: (object, grasp)}``): 24 with an object held, else 8. Neither value has a recorded
    derivation; the planner factory's own 1.0 (``get_motion_planner``, the least weight that passed on ten T1 table
    reaches) let the T2's soles drift 2-14 mm past the gate's 5 mm on its floor motions, where 8 held 30 replayed
    segments within 1.06 mm."""
    return 24.0 if held else 8.0


class PredictedSteppedMotion:
    """One model-only step/arm motion attempt, shared across the grounded operators. All mutable FK and obstacle
    state belongs to this attempted trajectory: ``world`` is a private copy, ``neutral_world`` the planner's own.

    ``heading`` is the chart (:mod:`cutamp.stepping.chart`) the arm motions of the stance the robot stands on are
    planned, checked and handed between segments in: that stance's heading, which ``world``'s kinematics and the
    cuRobo fallback's lock their heading joint at (the start's from the first; a stepped stance's from
    ``configure_stance``). The steps between are the step model's, in room coordinates; each arm segment of the
    joined trajectory leaves in this heading, named beside it (``motion_solver.solve_curobo``)."""

    direct_dt = MOTION_INTERPOLATION_DT

    def __init__(self, skeleton, particle, inputs, adapter, world, deadline, planners):
        self.inputs, self.adapter = inputs, StepStateAdapter(adapter.predictor, world.model)
        self.world = copy(world)
        self.world._site_kinematics = {}
        self.stance = self.adapter.predictor.model.feet(self.adapter.physical(world.q_init[None], heading=ROOM))[0][0]
        self.heading = self.world.locked_heading = float(chart_heading(world.model, self.stance[None])[0])
        if world.model.heading_joint is not None:
            # The motion stage plans on kinematics with the heading locked, as cuRobo's planner has them: at the
            # start stance's here, at each stepped stance's in configure_stance.
            self.world.robot_container = replace(
                world.robot_container, kinematics=get_kinematics(world.model, world.device_cfg, heading=self.heading))
        self.neutral_world = world
        self.by_op = {}
        self.last_state = None
        block, offset = 0, 0
        for idx, op in enumerate(skeleton):
            typ = op.operator.metadata.action_type
            if typ == "step":
                self.by_op[idx] = (block, offset)
                offset += 1
            elif typ in ("pick", "place"):
                offset = 0
                block += 1
        self.skeleton = skeleton
        self.bindings = particle
        self.deadline = deadline
        self.charts = curobo_cfg(world.model)
        self.replayed = {}
        self.physical_cfg = None
        self._fallback = None
        # The run's fallback on the stance it starts on, which its tries share: {"start": planner} (fallback_planner).
        self.planners = planners
        # The plan's first stance gets the soles' hold of a stance a step reaches: it starts holding nothing.
        self.sole_tracking_scale = sole_tracking_scale({})

    def room_state(self, state):
        """``state`` (a JointState ``[1, n]`` in the heading the robot stands in: an arm motion's last frame) in room
        coordinates, where the step model's segments are; at rest where it has no velocity."""
        velocity = torch.zeros_like(state.position) if state.velocity is None else state.velocity
        q, v = to_room(state.position, self.heading, velocity)
        return JointState(position=q, velocity=v, joint_names=state.joint_names)

    def arriving_state(self, plan):
        """The last frame of ``plan`` (a step's segment, room coordinates) in the heading the robot stands in now: the
        state the next arm motion starts from, its velocity and acceleration converted with it."""
        q, v, a = from_room(plan.position[-1:], self.heading, plan.velocity[-1:], plan.acceleration[-1:])
        return JointState(position=q, velocity=v, acceleration=a, joint_names=plan.joint_names)

    def initial_velocity(self):
        initial, _, _, *preparations = self.inputs[0]
        source = preparations[0].initial if preparations and preparations[0] is not None else initial
        return self.adapter.planner(source.tensors[:6], heading=self.heading)[1]

    def approach(self, op, particle, ik_tol):
        """``(q_pre, q_post, insert_direction, leave_direction)``: the pre and post postures of pick or place ``op``
        on ``stance``, and the world direction ``[3]`` its straight insert and its straight leave run along (None:
        along the goal hand's own +x).

        The postures come from ``particle[q]``, which the loop's last refresh left on that stance and which is taken as
        it is, read in the stance's heading (to rounding the chart the loop left it in), as the two returned are: the planner's IK projection (:func:`~cutamp.optimization.ik.projection.gn_project_balanced`) takes the
        hand to each of the two approach targets (:func:`~cutamp.motion.approach.approach_targets`), balance and feet
        first, and the constraint projection closes the hand and the feet
        (:func:`~cutamp.optimization.ik.pose_constraints.project`). Its collision row is on (the static scene and the
        robot itself: cuRobo cannot plan to a posture in contact), and its one preference is the mass centre (x, y)
        toward where ``particle[q]`` has it (the projection's ``com_goal``), on the model's human posture weights as
        levels 1 and 2 are; the side lean's and the posture's levels never run. The straight segments between these
        postures take about 0.5 s, and a mass centre that starts and stops within one throws the ZMP past both its
        ends: left free here it moved a median 8 mm on the T2 benchmark's 80 such segments, and their ZMP came up
        to 30 mm nearer the region's side than either end posture.

        A posture left in contact gets its target moved: the hand's spheres are rigid with the target, so no posture
        clears them, and :func:`~cutamp.motion.approach.clear_shift` translates them at that target out of the static
        scene, with the object's spheres where that pose carries the object (a pick's post, a place's pre; the
        object's pose is the hand's with the grasp). The target keeps its rotation, and the same solve reaches it.
        Its straight segment then runs along the line between the solved pose and the grasp or place pose, which
        must keep the open hand off the object (:func:`~cutamp.motion.approach.hand_meets_object`) where the hand
        moves without it, and be within ``VERTICAL_CONE`` of vertical where it carries it: the support's collision is
        off there, so nothing else would notice the object dragged along it.

        Raises where a solve leaves the hand or a sole outside ``ik_tol``, where a posture ends in contact with the
        static scene or the robot itself, or where a moved pose's line fails a check above."""
        from cutamp.motion.approach import (approach_targets, clear_shift, hand_meets_object, line_directions,
                                            near_vertical)
        from cutamp.optimization.ik import pose_constraints
        from cutamp.optimization.ik.projection import GN_COLL_MARGIN, collision_penetration, gn_project_balanced
        from cutamp.utils.common import grasp_7dof_to_mat4x4, transform_spheres

        self.check_supported_start()
        kind, arm = op.operator.metadata.action_type, op.operator.metadata.arm
        q = charted(self.world.model, particle, op.arg("q"), self.heading).reshape(1, -1)
        hand = hand_poses(self.world, q, arm, heading=self.heading)[0]
        default = torch.stack(approach_targets(hand, kind))
        world, stances = self.neutral_world, self.stance.reshape(1, 2, 3).expand(2, -1, -1).to(q)
        # The posture's mass centre (x, y), which the two postures keep where the hand and balance leave it free.
        com = fk_state(world, q, world.kinematics_jac, heading=self.heading).robot_com.reshape(-1, 4)[:, :2].clone()
        com = com.expand(2, -1)

        def solve(targets):
            """The two postures on ``targets`` and whether each is in contact."""
            linked = gn_project_balanced(world, q.expand(2, -1), targets, arm, stances, iters=APPROACH_ITERS,
                                         preferences=False, com_goal=com, heading=self.heading).to(q)
            linked = pose_constraints.project(world, linked, stances, targets, arm, heading=self.heading)[0]
            # Per posture: the hand's, the left sole's and the right sole's position and rotation misses.
            miss = pose_constraints.residuals(world, linked, stances, targets, arm,
                                              heading=self.heading)[0].reshape(2, 3, 2, 3).norm(dim=-1)
            reached = ((miss[:, 0, 0] <= ik_tol.pos) & (miss[:, 0, 1] <= ik_tol.rot)
                       & (miss[:, 1:, 0] <= ik_tol.sole_pos).all(1) & (miss[:, 1:, 1] <= ik_tol.sole_rot).all(1))
            if not reached.all():
                raise ValueError("Actual stance cannot reach manipulation pre/post keyframes")
            spheres = fk_state(world, linked.contiguous(), heading=self.heading).robot_spheres
            return linked, collision_penetration(world, spheres) > 0

        linked, hit = solve(default)
        directions = list(line_directions(hand, kind))
        if not hit.any():
            return linked[0].detach(), linked[1].detach(), directions[0], directions[1]

        # The motion stage accepts no frame in contact (_motion_collisions), so a keyframe that stays in contact
        # fails here, before cuRobo's 20 attempts.
        blocked = ValueError("Manipulation pre/post keyframe is in collision")
        frame = world.tool_frame_for_arm(arm)
        world_from_obj = (hand @ torch.inverse(world.tool_from_ee[frame])
                          @ torch.inverse(grasp_7dof_to_mat4x4(particle[op.arg("grasp")]).to(hand)))
        obj = transform_spheres(world.get_collision_spheres(op.arg("obj")), world_from_obj)
        carries = (kind == "place", kind == "pick")  # which of pre, post holds the object
        targets = default.clone()
        for k in hit.nonzero().flatten().tolist():
            body = transform_spheres(world.hand_spheres(arm), default[k])
            if carries[k]:
                carried = obj.clone()
                carried[:, :3] += default[k, :3, 3] - hand[:3, 3]
                body = torch.cat([body, carried])
            shift = clear_shift(world.collision_fn, body, GN_COLL_MARGIN)
            if shift is None or not shift.any():  # boxed in, or the contact is not the hand's: no target clears it
                raise blocked
            targets[k, :3, 3] += shift.to(targets)
            if not (targets[k, :3, 3] - hand[:3, 3]).norm() > 1e-6:
                raise ValueError("A guided pre/post pose leaves no line to the grasp")
        again, still = solve(targets)
        if (still & hit).any():
            raise blocked
        linked = torch.where(hit[:, None], again, linked)
        palms = hand_poses(self.world, linked, arm, heading=self.heading)
        for k in hit.nonzero().flatten().tolist():
            start, end = (palms[0], hand) if k == 0 else (hand, palms[1])
            line = end[:3, 3] - start[:3, 3]
            length = line.norm()
            if carries[k]:
                away = (line if k == 1 else -line) / length  # from the grasp or place pose toward this pose
                if not near_vertical(-away):
                    raise ValueError("A guided line would drag the carried object along its support")
            elif hand_meets_object(world.hand_spheres(arm), start, end, obj):
                raise ValueError("The open hand meets the object on its straight line")
            directions[k] = (line / length).detach().float().cpu()
        return linked[0].detach(), linked[1].detach(), directions[0], directions[1]

    def get_planner(self):
        world = self.world
        self.scene_collision_checker = SceneCollision.from_config(
            SceneCollisionCfg(device_cfg=world.device_cfg, scene_model=get_world_cfg(world.env, include_movables=True))
        )
        self._install_collision_kinematics()
        return self

    def _install_collision_kinematics(self):
        # Motion collision FK has its own workspace and writable attachment slots. The
        # rest of its robot geometry is the exact immutable geometry of this stance.
        cfg = self.world.kinematics.config
        params = copy(cfg.kinematics_config)
        params.link_spheres = params.link_spheres.clone()
        self.kinematics = Kinematics(replace(cfg, kinematics_config=params), compute_com=True)
        self.attachment_manager = AttachmentManager(self.kinematics, self.scene_collision_checker, self.world.device_cfg)

    def set_support_stance(self, stance):
        self.stance = stance
        if self._fallback is not None:
            self._fallback.set_support_stance(stance)

    def fallback_planner(self, object_poses, held):
        """Build trajopt on demand with the exact head, foot bounds, scene and attachments checked by the direct path,
        holding the soles at ``sole_tracking_scale`` on every stance, the first included. On the stance the plan
        starts on (no ``physical_cfg``) the planner is the worker's (``planners``, :func:`run_planners`): built by the
        first try that needs it, and reset by each later one, of this plan or a later one (``reset_planner``, the
        balance cost back on this stance), so it plans what a fresh one would; a try that dies inside its
        ``plan_cspace`` drops it (:func:`_drop_on_curobo_error`). A plan's first try on a kept planner loads the
        plan's scene into it by cuRobo's own ``MotionPlanner.update_world``; a kept planner of another robot, or one
        whose obstacle storage is too small for the scene, or one built on a start stance of another heading
        (:func:`_holds`), is dropped and a new one built. A stance a
        step reaches gets its own.

        A preview holding the run's planner after it was dropped lets go of it. cuRobo's planner sits in reference
        cycles (its graph executors hold its own bound methods), so dropped, it would keep its GPU memory until the
        cyclic collector ran: the next one is built only after it is collected and its cached memory released, for
        after an out-of-memory error both would not fit."""
        dropped = self.physical_cfg is None and self.planners.get("start") is not self._fallback
        if self._fallback is not None and dropped:
            self._fallback = None
        if self._fallback is None:
            shared = self.planners.get("start") if self.physical_cfg is None else None
            scene = None
            if shared is not None:
                if self.planners.get("env") is not self.world.env:  # this plan's first try on it loads its scene
                    scene = get_world_cfg(self.world.env, include_movables=True)
                if not _holds(self.planners, self.world, scene):
                    shared = None
                    del self.planners["start"]
                    self.planners["dropped"] = True
            if shared is None:
                if self.physical_cfg is None and self.planners.pop("dropped", False):
                    gc.collect()
                    torch.cuda.empty_cache()
                shared = ms.build_motion_planner(self.world, initial_soles=self.stance, robot_cfg=self.physical_cfg)
                if self.physical_cfg is None:
                    built_on = get_world_cfg(self.world.env, include_movables=True)
                    self.planners.update(start=shared, env=self.world.env, model=self.world.model,
                                         device=self.world.device_cfg.device, holds=_obstacle_counts(built_on),
                                         heading=self.heading)
                    _drop_on_curobo_error(shared, self.planners)
            else:
                reset_planner(shared)
                shared.set_support_stance(self.stance)
                if scene is not None:
                    try:
                        shared.update_world(scene)
                    except Exception:  # the storage may be half loaded: the next try builds a fresh planner
                        del self.planners["start"]
                        self.planners["dropped"] = True
                        raise
                    self.planners["env"] = self.world.env
            self._fallback = shared
            self._fallback.update_tool_pose_criteria({
                f: ToolPoseCriteria.track_position_and_orientation(non_terminal_scale=self.sole_tracking_scale,
                                                                   device_cfg=self.world.device_cfg)
                for f in self.world.model.sole_frames
            })
        planner = self._fallback
        for name, pose in object_poses.items():
            planner.scene_collision_checker.update_obstacle_pose(
                name=name, w_obj_pose=Pose.from_matrix(pose.reshape(1, 4, 4))
            )
            planner.scene_collision_checker.enable_obstacle(name=name, enable=True)
        for name, _ in held.values():
            planner.scene_collision_checker.enable_obstacle(name=name, enable=False)
        # The real attachment fit was done at grasp time. Copy its link-local sphere slots,
        # including any subsequently detached arm, into trajopt's FK buffers.
        planner.attachment_manager.kinematics_params.link_spheres.copy_(self.attachment_manager.kinematics_params.link_spheres)
        return planner

    def configure_stance(self, held):
        """Make the stance the last step reached the one the arm motions are planned on: ``heading`` becomes its
        heading, and ``world``'s kinematics are rebuilt with the heading joint locked there, the head where the step
        left it and the base's x, y range the stance's, along that heading. The cuRobo fallback is built on the same
        when a segment needs it."""
        world = self.world
        angles = self.last_state.tensors[4][0, self.adapter.columns]
        self.heading = world.locked_heading = float(chart_heading(world.model, self.stance[None])[0])
        cfg = deepcopy(self.charts)
        kin_cfg = cfg["robot_cfg"]["kinematics"]
        kin_cfg["lock_joints"].update(dict(zip(world.model.head_joints, angles.tolist())))
        set_stance_base_limits(kin_cfg, self.stance.tolist(), model=world.model, heading=self.heading)

        # The supported endpoints respect the operating envelope. The joined trajectory starts
        # at the controller's actual terminal state and is bounded by the source joint ranges.
        physical_cfg = deepcopy(cfg)
        physical = physical_cfg["robot_cfg"]["kinematics"]
        physical["urdf_path"] = str(source_urdf(world.model))
        physical["cspace"]["position_limit_clip"] = [0.0] * len(physical["cspace"]["joint_names"])
        kin = get_kinematics(world.model, world.device_cfg, robot_cfg=physical_cfg, heading=self.heading)
        world.robot_container = replace(
            world.robot_container, kinematics=kin, joint_limits=kin.get_joint_limits().position
        )
        world._kinematics_jac = world._segment_torques = None
        world._site_kinematics.clear()
        self.physical_cfg = physical_cfg
        self.sole_tracking_scale = sole_tracking_scale(held)
        self._fallback = None
        old = self.attachment_manager.kinematics_params
        self._install_collision_kinematics()
        new = self.attachment_manager.kinematics_params
        for arm in held:
            link = ms._ATTACH_LINK_FOR_ARM[arm]
            new_ids = new.get_sphere_index_from_link_name(link)
            new.link_spheres[:, new_ids] = old.link_spheres[:, old.get_sphere_index_from_link_name(link)]
        self.adapter.head = angles

    def check_supported_start(self):
        check_deadline(self.deadline, "step refinement exceeded the planner deadline")

    def _segment(self, trace, arrival, phase, **details):
        """The step model's ``trace`` as a segment, in room coordinates as the model wrote it, once it is checked to
        join ``arrival`` (the state before it, room coordinates)."""
        q, v = self.adapter.planner(trace, heading=ROOM)
        q, v = q[0].contiguous(), v[0].contiguous()
        arriving_v = arrival.velocity if arrival.velocity is not None else torch.zeros_like(arrival.position)
        if not compatible_boundary(boundary_errors(q[:1], v[:1], arrival.position, arriving_v)).all():
            raise ValueError(f"{phase} cannot join incoming position and velocity")
        plan = JointState(
            position=q,
            velocity=v,
            acceleration=torch.gradient(v, spacing=CONTROL_DT, dim=0)[0].contiguous(),
            joint_names=list(self.world.model.joint_names),
        )
        return plan, dict(
            phase=phase,
            dt=CONTROL_DT,
            source="frozen_policy_world_model",
            head=trace[4][0, :, self.adapter.columns].detach(),
            head_velocity=trace[5][0, :, self.adapter.columns].detach(),
            **details,
        )

    def step_segments(self, idx, last, object_poses, held):
        """Step ``idx``'s segments from the hold and rollout of the loop's last refresh; the learned dynamics model is
        not run again. A block's first step starts with its stored hold, when it has one, once the stored start is
        checked to join ``last``, the state the arm motion arrives in (in ``heading``; it is compared in room
        coordinates, where the segments are)."""
        check_deadline(self.deadline, "step refinement exceeded the planner deadline")
        block, j = self.by_op[idx]
        last = self.room_state(last)
        segments = []
        if j == 0:
            start, commands, prediction, prep = self.inputs[block]
            first = tuple(x[:, 0] for x in prep.steps[0].trajectory) if prep is not None else start.tensors[:6]
            q, v = self.adapter.planner(first, heading=ROOM)
            arriving = last.velocity if last.velocity is not None else torch.zeros_like(last.position)
            if not compatible_boundary(boundary_errors(q, v, last.position, arriving)).all():
                raise ValueError("Stored step does not start where the arm motion ended")
            bound = {
                arm: (name, torch.linalg.inv(self.world.tool_from_ee[self.world.tool_frame_for_arm(arm)]) @ tf)
                for arm, (name, tf) in held.items()
            }
            if prep is not None:
                segments.append(self._segment(prep.steps[0].trajectory, last, "model_preparation"))
                q, v = self.adapter.planner(start.tensors[:6], heading=ROOM)
                last = JointState(position=q, velocity=v, joint_names=list(self.world.model.joint_names))
            order = "".join(s.side for s in prediction.steps)
            _check_issued_landings(self.adapter.predictor, start, order, commands, prediction, self.world.model)
            geometry = validate_step_geometry(
                self.neutral_world, self.adapter, prediction, object_poses=object_poses, held=bound
            )
            if not geometry["valid"].all():
                raise ValueError("Predicted step trajectory violates collision or support constraints")
            self.replayed[block] = self.inputs[block]
        start, commands, prediction, _ = self.replayed[block]
        state = self.last_state if j else start
        step = prediction.steps[j]
        ticks = int(step.valid_ticks.sum())
        trace = tuple(torch.cat((x[:, None], y[:, :ticks]), dim=1) for x, y in zip(state.tensors, step.trajectory))
        plan, summary = self._segment(
            trace,
            last,
            "model_step_" + step.side,
            foot=step.side,
            command=commands[0, j].tolist(),
            xy_error_m=step.xy_error[0].tolist(),
            yaw_error_rad=step.yaw_error[0].tolist(),
            hold_ticks=ticks - int(step.clock[0]),
        )
        segments.append((plan, summary))
        self.last_state, self.stance = step.terminal, step.achieved[0]
        op = self.skeleton[idx]
        self.bindings[op.arg("q_land")] = plan.position[-1]  # room coordinates, as the step model landed
        self.bindings[chart_key(op.arg("q_land"))] = plan.position.new_zeros(())
        self.bindings[op.arg("sole_to")] = self.stance["LR".index(step.side)]
        if j + 1 == len(prediction.steps):
            self.configure_stance(held)
        return segments



@torch.no_grad()
def head_stop(angle, rate, acceleration, count, dt, *, max_acceleration, max_jerk):
    """The head's two angles ``[count, 2]`` over an arm segment of ``count`` frames ``dt`` s apart that starts as a
    step ends: from ``angle`` at ``rate`` and ``acceleration`` (``[2]`` each: the step's last frame) to rest at
    ``angle`` again, where the arm motions hold the head (``configure_stance``'s lock), then held. The stop is the
    shortest minimum-jerk one (``motion_solver._quintic_segment``) whose frames keep ``max_acceleration`` and
    ``max_jerk``. Raises ``ValueError`` where the segment ends before the head rests."""
    if not (rate.any() or acceleration.any()):
        return angle.expand(count, -1)
    rest = torch.zeros_like(rate)
    for frames in range(2, count + 1):
        stop, _, acc, jerk = ms._quintic_segment(angle, angle, rate, rest, acceleration, rest, frames, dt)
        if acc.abs().max() <= max_acceleration and jerk.abs().max() <= max_jerk:
            return torch.cat((stop, angle.expand(count - frames, -1)))
    raise ValueError("Predicted head velocity cannot come to rest within the arm motion")


def head_series(plan, world):
    """Give each entry of ``plan`` its ``head``, the two head angles of its frames ``[T, 2]``: a step's as the step
    model predicted them (taken out of its record, with their speeds), and an arm segment's held where the last step
    left them, zero before any step. The head still moves as a step ends, so the arm segment after a step first
    brings it to rest (:func:`head_stop`) within the acceleration and jerk cuRobo holds the joints of an arm motion
    to, the tightest of them. Raises ``ValueError`` where that segment is too short for the stop."""
    # ponytail: the stop swings the head past the step's last angle by under a fifth of its speed times its length
    # (0.4 deg at 0.156 rad/s) and is not checked against the head joints' range; clamp if a head ever ends a step
    # at its limit.
    limits = world.robot_container.kinematics.get_joint_limits()
    head = rate = acceleration = world.q_init.new_zeros(2)
    for entry in plan:
        if "step" in entry:
            series, rates = entry["step"].pop("head"), entry["step"].pop("head_velocity")
            head, rate, acceleration = series[-1], rates[-1], (rates[-1] - rates[-2]) / CONTROL_DT
        else:
            count = entry["plan"].position.reshape(-1, entry["plan"].position.shape[-1]).shape[0]
            series = head_stop(head, rate, acceleration, count, entry["dt"],
                               max_acceleration=float(limits.acceleration[1].min()),
                               max_jerk=float(limits.jerk[1].min()))
            rate = acceleration = torch.zeros_like(head)
        entry["head"] = series


def plan_predicted_step_motion(skeleton, row, predictions, adapter, world, *, timer, ik_tol, deadline, planners):
    """Return and label a model-only preview after actual handoff, geometry and supported motion checks.
    ``planners`` is the run's fallback cache, which its tries share (``PredictedSteppedMotion.fallback_planner``)."""
    from cutamp.optimization.loop.plan_result import _evidence

    bindings = dict(row.particle)  # each posture in its stance's chart, with its heading entry
    motion = PredictedSteppedMotion(skeleton, bindings, predictions, adapter, world, deadline, planners)
    try:
        plan, metrics = ms.solve_curobo(skeleton, bindings, motion.world, timer, step_motion=motion, ik_tol=ik_tol)
        head_series(plan, world)
    except (ValueError, RuntimeError, TimeoutError) as exc:
        return None, {"motion_validation": "rejected", "reason": str(exc)}
    # The postures are the loop's, so their balance is the one its last refresh measured.
    centers, margins = row.metrics["com_center_distances_m"], row.metrics["com_margins_m"]
    places = [idx for idx, op in enumerate(skeleton) if op.operator.metadata.action_type in ("pick", "place")]
    connected = []
    for i, (idx, record) in enumerate(zip(places, row.metrics["gaps"], strict=True)):
        block = dict(record, op_idx=idx, center_distance_m=centers[i], margin_m=margins[i], steps=[])
        if i in motion.replayed:
            _, commands, pred, _ = motion.replayed[i]
            block.update(
                commands=commands[0].tolist(),
                final_xy_error_m=pred.final_xy_error[0].tolist(),
                final_yaw_error_deg=pred.final_yaw_error[0].rad2deg().tolist(),
            )
            block["steps"] = [
                dict(foot=s.side, xy_error_m=s.xy_error[0].tolist(), yaw_error_deg=s.yaw_error[0].rad2deg().tolist())
                for s in pred.steps
            ]
        connected.append(block)
    row.particle.update(bindings)
    row.evidence = _evidence(motion.adapter, motion.replayed)
    return plan, {
        **metrics,
        "motion_validation": "model_predicted",
        "connected_motion_gaps": connected,
        # None: a plan without steps predicts no landing.
        "max_predicted_landing_xy_m": max(
            (max(pred.final_xy_error.max().item(), *(s.xy_error.max().item() for s in pred.steps))
             for _, _, pred, _ in motion.replayed.values()),
            default=None,
        ),
        "max_predicted_landing_yaw_deg": max(
            (max(pred.final_yaw_error.rad2deg().max().item(), *(s.yaw_error.rad2deg().max().item() for s in pred.steps))
             for _, _, pred, _ in motion.replayed.values()),
            default=None,
        ),
    }


#: The most rows the arm-motion check tries per plan (1 = no retry), in ``PlanRow.order``: the human posture cost of
#: the row's worst pick or place posture, then the score (whole units of the worst side lean, off centre and forward
#: lean, added), then the rank (whole units of side lean, then of centring), then the worst joint effort. It covers
#: trajopt failures on rows that look feasible but never converge; 10, as a gate run on the T1 first planned on its
#: 6th candidate.
MOTION_PLAN_TRIES = 10


def _validate_motion_rows(rows, attempt, *, deadline, tries=MOTION_PLAN_TRIES):
    """The arm-motion check on ``rows`` in ``row.order``, up to ``tries`` tries, until one
    passes or the deadline; one retry budget for the plan. A row is built into its motion from its posture values
    (``row.particle``) and its ``row.motion_inputs`` (the adapter and its saved refresh) alone.
    ``motion_plan_rank`` is the winner's place in the order."""
    diagnostics = {"motion_plan_attempts": 0, "motion_plan_failures": []}
    if not rows or (deadline is not None and monotonic() >= deadline):
        return diagnostics
    for rank, row in enumerate(sorted(rows, key=lambda row: row.order)):
        if diagnostics["motion_plan_attempts"] >= tries:
            break
        if deadline is not None and monotonic() >= deadline:
            break
        row.motion_plan, info = attempt(row)
        row.metrics.update(info)
        diagnostics["motion_plan_attempts"] += 1
        if row.motion_plan is not None:
            row.metrics["motion_plan_rank"] = rank
            break
        diagnostics["motion_plan_failures"].append(info.get("reason", info["motion_validation"]))
    return diagnostics


def check_arm_motion(rows, skeleton, world, checker, *, timer, deadline) -> dict:
    """The arm-motion check on a plan's valid ``rows`` (:func:`_validate_motion_rows`): each row tried plans its
    motion from its own postures and the steps the controller is predicted to take
    (:func:`plan_predicted_step_motion`, on the row's ``motion_inputs``) and keeps it as ``row.motion_plan``. Returns
    ``motion_plan_attempts`` and ``motion_plan_failures``. The planner plays the
    winner's motion after the search, so none is shown here."""
    ik_tol = IKTol.from_checker(checker)
    planners = run_planners()  # the cuRobo fallback on the start stance: built once, reset for each try and plan

    def attempt(row):
        adapter, saved = row.motion_inputs
        traces = {block: _take(trace, 0, world.q_init.device) for block, trace in saved.items()}
        return plan_predicted_step_motion(skeleton, row, traces, adapter, world, timer=timer, ik_tol=ik_tol,
                                          deadline=deadline, planners=planners)

    with prediction_precision():  # the step model's FP32 matmuls, as in the loop's refreshes
        return _validate_motion_rows(rows, attempt, deadline=deadline)
