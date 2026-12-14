"""Conversion between planner and step-controller states, and the checks of a step's handoff and geometry."""

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple

import roma
import torch
from torch import Tensor

from cutamp.robots.curobo import curobo_cfg
from cutamp.stepping.chart import ROOM, angular_axes, chart_heading, from_room, to_room, trunk_angles
from cutamp.stepping.landing_predictor import LandingState, _sole_trajectory, landing_errors, prediction_precision
from cutamp.stepping.stance import UNIT_M, UNIT_RAD, atan2_wrap
from cutamp.stepping.step_set import UrdfJoint, hard_joint_limits, urdf_joints

CONTROL_DT = 0.02  # s, the step controller's tick.


@dataclass
class StepStart:
    state: LandingState
    compatible: Tensor
    preparation: object | None


def boundary_errors(current, velocity, expected, expected_velocity):
    """Each row's position, angle and velocity differences between two states in planner coordinates."""
    delta = current - expected
    turn = atan2_wrap(delta[..., 3:])
    return {
        "base_position_m": delta[..., :3].norm(dim=-1),
        "angle_rad": turn.abs().amax(-1),
        "linear_velocity_m_s": (velocity[..., :3] - expected_velocity[..., :3]).norm(dim=-1),
        "angular_velocity_rad_s": (velocity[..., 3:] - expected_velocity[..., 3:]).abs().amax(-1),
    }


def boundary_joins(current, velocity, expected, expected_velocity) -> bool:
    """Whether every row of a state joins the state it follows within :func:`compatible_boundary`."""
    return bool(compatible_boundary(boundary_errors(current, velocity, expected, expected_velocity)).all())


def finite_rows(state):
    """Which rows of a physical state have only finite values."""
    return torch.stack([t.reshape(len(t), -1).isfinite().all(-1) for t in state]).all(0)


def compatible_boundary(errors):
    """Which rows' boundary ``errors`` are within the pose and velocity-difference tolerances."""
    return (
        (errors["base_position_m"] <= UNIT_M)
        & (errors["angle_rad"] <= UNIT_RAD)
        & (errors["linear_velocity_m_s"] <= 0.02)
        & (errors["angular_velocity_rad_s"] <= 0.05)
    )


class StepStateAdapter:
    """Converts between ``model``'s planner coordinates and ``predictor``'s controller state, joints matched by name."""

    head: Tensor | None = None  # [2] or [B, 2] head angles the last rollout ended with, None for zero

    def __init__(self, predictor, model):
        self.predictor = predictor
        self.robot = model
        self.names = tuple(predictor.metadata["joint_names"])
        base = tuple("base_j_" + n for n in ("x", "y", "z", "pitch", "roll", "yaw"))
        if model.joint_names[:6] != base:
            raise ValueError(f"The {model.name} model's first six joints are not the base's {list(base)}")
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"The step controller names a joint twice: {list(self.names)}")
        head, lacked = set(model.head_joints), set(self.names) - set(model.joint_names)
        if lacked != head:
            raise ValueError(f"The step controller's joints that the {model.name} model lacks are not its head joints "
                             f"{list(model.head_joints)}: they differ by {sorted(lacked ^ head)}")
        missing = [n for n in model.joint_names[6:] if n not in self.names]
        if missing:
            raise ValueError(f"The step controller lacks the {model.name} model's joints {missing}")
        self.bfm_columns = [self.names.index(n) for n in model.joint_names[6:]]
        self.columns = [self.names.index(n) for n in model.head_joints]

    def physical(self, q, qd=None, *, heading):
        """The world p, R, v, w and controller joints and rates of planner state ``q``, ``qd`` in chart ``heading``."""
        if q.shape[-1] != len(self.robot.joint_names) or (qd is not None and qd.shape != q.shape):
            raise ValueError(f"Expected the {self.robot.name} model's {len(self.robot.joint_names)} coordinates and "
                             f"matching velocities")
        qd = torch.zeros_like(q) if qd is None else qd
        q, qd = to_room(q, heading, qd)
        joint = q.new_zeros(*q.shape[:-1], len(self.names))
        joint_vel = torch.zeros_like(joint)
        joint[..., self.bfm_columns] = q[..., 6:]
        joint_vel[..., self.bfm_columns] = qd[..., 6:]
        if self.head is not None:
            joint[..., self.columns] = self.head.to(joint)
        angle = q[..., 3:6]
        R = roma.euler_to_rotmat("YXZ", angle)
        w = (angular_axes(angle) @ qd[..., 3:6, None]).squeeze(-1)
        return q[..., :3], R, qd[..., :3], w, joint, joint_vel

    def planner(self, physical, *, heading):
        """The planner coordinates and rates, in the chart of ``heading``, of ``physical`` states."""
        p, R, v, w, joint, joint_vel = physical
        angle = trunk_angles(R)
        rates = torch.linalg.solve(angular_axes(angle), w.unsqueeze(-1)).squeeze(-1)
        return from_room(
            torch.cat((p, angle, joint[..., self.bfm_columns]), -1), heading,
            torch.cat((v, rates, joint_vel[..., self.bfm_columns]), -1),
        )

    def raw_context(self, dynamics):
        """The dynamics context in the controller's raw units, with delays in 5 ms physics substeps."""
        return dynamics.new_tensor(self.predictor.context_center) + dynamics.new_tensor(
            self.predictor.context_scale) * dynamics

    @prediction_precision()
    def initialize(self, q, dynamics, qd=None, *, heading, world, observed=None, object_poses=None, held=None,
                   after_motion=False):
        """The issue state for a block of steps from postures ``q`` in chart ``heading``, with a mask of usable rows."""
        q = q.reshape(-1, len(self.robot.joint_names))
        qd = torch.zeros_like(q) if qd is None else qd.reshape_as(q)
        if dynamics.shape != (q.shape[0], self.predictor.context_dim):
            raise ValueError(f"Expected normalized [{q.shape[0]}, {self.predictor.context_dim}] dynamics, not "
                             f"{list(dynamics.shape)}")
        physical = self.physical(q, qd, heading=heading)
        preparation = None
        diagnostics = {}
        at_once = observed is None and after_motion
        if at_once:
            state = LandingState(self.predictor.hold_start(physical), dynamics, "fresh_after_motion")
        elif observed is None:
            full = self.predictor.hold_start(physical)
            initial = LandingState(full, dynamics, "synthetic_hold_issue")
            full, following, actions = self.predictor.hold(full, dynamics)
            # The 50-tick hold is kept as the step's preparation, from the incoming state to the issue state.
            state = LandingState(full, dynamics, "synthetic_supported_hold_50")
            trajectory = tuple(torch.cat((start[:, None], tail), dim=1) for start, tail in zip(physical, following))
            sole, height, tilt = _sole_trajectory(self.predictor.model, trajectory)
            b, t = trajectory[0].shape[:2]
            prepared = HoldPreparation(
                trajectory,
                sole,
                height,
                tilt,
                torch.ones((b, t), device=q.device, dtype=torch.bool),
                landing_errors(sole, sole[:, :1])[2].all(1),
                actions,
            )
            preparation = HoldPrediction((prepared,), initial)
        else:
            state = observed
            if (
                len(state.tensors) != 9
                or state.dynamics.shape != dynamics.shape
                or not torch.equal(state.dynamics, dynamics)
            ):
                raise ValueError("Observed state and requested dynamics differ")
            n, h, j = len(q), self.predictor.metadata["history_ticks"], len(self.names)
            shapes = ((n, 3), (n, 3, 3), (n, 3), (n, 3), (n, j), (n, j), (n, 2 * j), (n, h, 3 * j + 6), (n, 8))
            if any(
                v.shape != shape or v.device != q.device or v.dtype != q.dtype
                for v, shape in zip(state.tensors, shapes)
            ):
                raise ValueError("Observed state is missing named joints, history, clock or delay queue")
        _, R, _, w, joints, joint_rates, previous, history, _ = state.tensors
        actual_obs = self.predictor.observation(R, w, joints, joint_rates, previous)
        synchronized = (actual_obs - history[:, -1]).abs().amax(-1) < 1.0e-4
        synchronized &= finite_rows(state.tensors)
        diagnostics["joint_hard_limit_rad"] = _physical_joint_excess(
            joints.new_tensor(_physical_joint_limits(self.robot, self.names)), joints)
        current, velocity = self.planner(state.tensors[:6], heading=heading)
        diagnostics.update(boundary_errors(current, velocity, q, qd))
        now, _, _ = self.predictor.model.feet(state.tensors[:6])
        expected, _, _ = self.predictor.model.feet(physical)
        xy, yaw, _ = landing_errors(now, expected)
        diagnostics["sole_xy_m"], diagnostics["sole_yaw_rad"] = xy.amax(-1), yaw.amax(-1)
        phase = state.tensors[8]
        # The exported tick needs zero joint-encoder offsets.
        applicable = (dynamics[..., self.predictor.context_slices["joint_offset"]] == 0).all(-1)
        ready = ((phase[:, 0] > 0.5) | at_once) & (phase[:, 2:4] == 0).all(-1)  # HOLD, or fresh for a step at once
        usable = (
            compatible_boundary(diagnostics)
            & (diagnostics["sole_xy_m"] <= UNIT_M)
            & (diagnostics["sole_yaw_rad"] <= UNIT_RAD)
            & ready
            & applicable
        )
        if preparation is not None:
            geom = validate_step_geometry(world, self, preparation, object_poses=object_poses, held=held)
            usable = geom["valid"] & applicable & ready
        usable &= synchronized & (diagnostics["joint_hard_limit_rad"] <= 1.0e-6)
        return StepStart(state, usable, preparation)


@dataclass
class HoldPreparation:
    trajectory: tuple
    sole_trace: Tensor
    sole_height: Tensor
    sole_tilt: Tensor
    valid_ticks: Tensor
    tracking_ok: Tensor
    actions: Tensor
    side: str = "HOLD"


@dataclass
class HoldPrediction:
    steps: tuple
    initial: LandingState


def obb_gap(A, ah, B, bh):
    """The signed separating-axis gap of boxes ``A`` and ``B`` of half extents ``ah``, ``bh``, positive when apart."""
    # each box's axes, the columns of its rotation, as rows
    ar, br = torch.broadcast_tensors(A[..., :3, :3].transpose(-1, -2), B[..., :3, :3].transpose(-1, -2))
    cross = torch.linalg.cross(ar[..., :, None, :], br[..., None, :, :], dim=-1).flatten(-3, -2)
    axes = torch.cat((ar, br, cross), dim=-2)
    length = axes.norm(dim=-1)
    unit = axes / length.clamp_min(1.0e-8)[..., None]
    a_radius = (unit @ ar.transpose(-1, -2)).abs() @ ah
    b_radius = ((unit @ br.transpose(-1, -2)).abs() @ bh[..., None]).squeeze(-1)
    delta = (A[..., :3, 3] - B[..., :3, 3])[..., None, :]
    return ((unit * delta).sum(-1).abs() - a_radius - b_radius).masked_fill(length < 1.0e-6, -torch.inf).amax(-1)


def _local_box(obj, like):
    """The centre and half extents of ``obj``'s box in its own frame, as tensors like ``like``."""
    from cutamp.task_planning.reachability_tests import local_bounds

    bounds = local_bounds(obj)
    if bounds is None:
        raise ValueError(f"No bounds for scene object {obj.name}")
    a, b = like.new_tensor(bounds)
    return (a + b) / 2, (b - a) / 2


def object_box(obj, world_from_obj, local=None):
    """The world pose of ``obj``'s box centre at ``world_from_obj`` and its half extents, from ``local`` when given."""
    centre, half = _local_box(obj, world_from_obj) if local is None else local
    transform = world_from_obj.clone()
    transform[..., :3, 3] += (transform[..., :3, :3] @ centre[..., None]).squeeze(-1)
    return transform, half


def foot_object_depth(feet, half, boxes, halves):
    """How deep each foot box is in each object box, 0 for an object whose top is at the floor or below."""
    top = boxes[..., 2, 3] + (boxes[..., 2, :3].abs() * halves).sum(-1)
    overlap = -obb_gap(feet[..., :, None, :, :], half, boxes[..., None, :, :, :], halves)
    return torch.where(top[..., None, :] <= 1e-6, 0.0, overlap).clamp_min(0)


def _extra_links(model) -> dict:
    """The extra links ``model``'s cuRobo config adds to its URDF."""
    return curobo_cfg(model)["robot_cfg"]["kinematics"]["extra_links"]


@lru_cache(maxsize=8)
def leg_joints(model) -> Tuple[Tuple[str, ...], ...]:
    """Each sole frame's leg joints, those on its URDF path from the root, in ``model.joint_names`` order."""
    joints, extra = urdf_joints(model), _extra_links(model)
    by_child = {j.child: j for j in joints.values()}
    legs = []
    for frame in model.sole_frames:
        link, path = extra[frame]["parent_link_name"] if frame in extra else frame, set()
        while link in by_child:
            path.add(by_child[link].name)
            link = by_child[link].parent
        legs.append(tuple(n for n in model.joint_names[model.legs] if n in path))
    return tuple(legs)


@lru_cache(maxsize=8)
def foot_links(model) -> Tuple[Tuple[str, ...], ...]:
    """Each sole frame's links moved by its leg's last three joints, which the foot-to-body check leaves out."""
    joints = urdf_joints(model)
    return tuple(tuple(joints[n].child for n in leg[-3:]) for leg in leg_joints(model))


@lru_cache(maxsize=8)
def head_chain(model) -> Tuple[UrdfJoint, UrdfJoint]:
    """``model.head_joints``' URDF joints, yaw then pitch, raising unless the yaw hangs from the trunk and the pitch
    from the yaw."""
    joints = urdf_joints(model)
    yaw, pitch = (joints[n] for n in model.head_joints)
    trunk = next(link["child_link_name"] for link in _extra_links(model).values() if link["joint_name"] == "base_j_yaw")
    if (yaw.parent, pitch.parent) != (trunk, yaw.child):
        raise ValueError(f"The {model.name} model's head joints {list(model.head_joints)} do not hang from its trunk "
                         f"{trunk}, the pitch from the yaw: their parents are {yaw.parent} and {pitch.parent}")
    return yaw, pitch


@lru_cache(maxsize=8)
def _head_turns(model) -> tuple:
    """Each head joint's link and the floats of ``A``, ``B``, ``C`` and its origin, its turn by ``t`` being
    ``A + sin(t) B + (1 - cos(t)) C``."""
    turns = []
    for j in head_chain(model):
        A = roma.euler_to_rotmat("xyz", torch.tensor(j.rpy, dtype=torch.float64))  # URDF rpy: Rz Ry Rx
        x, y, z = (v / math.hypot(*j.axis) for v in j.axis)
        K = torch.tensor([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=torch.float64)
        turns.append((j.child, [*A.flatten().tolist(), *(A @ K).flatten().tolist(), *(A @ K @ K).flatten().tolist(),
                                *j.xyz]))
    return tuple(turns)


def head_spheres(world) -> tuple:
    """Each head joint's sphere ids in ``world``'s sphere model and its turn's ``A``, ``B``, ``C`` and origin."""
    kp, like = world.kinematics.kinematics_config, world.q_init
    turns = _head_turns(world.model)
    constants = like.new_tensor([floats for _, floats in turns])  # one copy to the device
    return tuple(
        (kp.get_sphere_index_from_link_name(link).long(), *(c[k:k + 9].view(3, 3) for k in (0, 9, 18)), c[27:])
        for (link, _), c in zip(turns, constants)
    )


def _moving_head(spheres, p, R, angles, head):
    """``spheres`` with the head links' centres moved from the zero head angles of cuRobo's model to ``angles``."""
    spheres = spheres.clone()
    locked = turned = (R, p)  # world_from_link with the head joints at zero and at the angles
    for (ids, A, B, C, xyz), angle in zip(head, angles.unbind(-1)):
        s, c = angle.sin()[:, None, None], angle.cos()[:, None, None]
        locked = (locked[0] @ A, locked[1] + locked[0] @ xyz)
        turned = (turned[0] @ (A + s * B + (1 - c) * C), turned[1] + turned[0] @ xyz)
        if ids.numel():
            local = (spheres[:, ids, :3] - locked[1][:, None]) @ locked[0]
            spheres[:, ids, :3] = local @ turned[0].transpose(-1, -2) + turned[1][:, None]
    return spheres


@lru_cache(maxsize=8)
def _physical_joint_limits(robot, names):
    """The source URDF's hard limits of the joints ``names``."""
    hard = hard_joint_limits(robot)
    return tuple(hard[n] for n in names)


def _physical_joint_excess(limits, positions):
    """How far, at most, the joints ``positions`` lie past their ``limits``."""
    return torch.maximum(limits[:, 0] - positions, positions - limits[:, 1]).amax(-1).clamp_min(0.0)


def spheres_excluding(kp, names):
    """The ascending ids of ``kp``'s robot spheres on no link of ``names``."""
    link_ids = kp.link_sphere_idx_map.flatten()
    mask = torch.ones_like(link_ids, dtype=torch.bool)
    for name in names:
        if name in kp.link_name_to_idx_map:
            mask &= link_ids != kp.link_name_to_idx_map[name]
    return mask.nonzero().flatten()


def standing_body(model, kinematics, pair: Tensor) -> Tensor:
    """``model``'s collision spheres, less arms and feet, standing on ``pair`` in its stance frame."""
    from cutamp.optimization.objective.posture_cost import standing_posture
    from cutamp.robots.curobo import joint_state
    from cutamp.task_planning.reachability import stance_frame, yaw_rotation

    pair = pair.detach().to("cpu", torch.float64)
    heading = chart_heading(pair[None])
    q = standing_posture(model, pair[None], heading=heading).to(kinematics.device_cfg.device,
                                                               kinematics.device_cfg.dtype)
    moved = q.clone()
    for arm in (model.left_arm, model.right_arm):
        moved[:, arm] += 0.3

    def spheres(x):  # cloned because cuRobo reuses its output buffer
        state = kinematics.compute_kinematics(joint_state(kinematics, x, heading.to(x), locked=ROOM))
        return state.robot_spheres.reshape(-1, 4).clone()

    still, shifted = spheres(q), spheres(moved)
    keep = ((still[:, :3] - shifted[:, :3]).norm(dim=1) < 1e-5) & (still[:, 3] > 0)
    off_feet = torch.zeros_like(keep)
    off_feet[spheres_excluding(kinematics.kinematics_config, [n for leg in foot_links(model) for n in leg[-2:]])] = True
    body = still[keep & off_feet].to("cpu", torch.float64)
    frame = stance_frame(pair.numpy()[None])[0]
    body[:, :2] = (body[:, :2] - torch.from_numpy(frame[:2])) @ torch.from_numpy(yaw_rotation(-frame[2]))
    return body


def payload_body_ids(world, kp, arm):
    """The robot spheres outside ``arm``'s hand, which an object that arm carries is checked against."""
    return spheres_excluding(kp, world.model.hand_links[arm])


def foot_half_extents(robot):
    """The half sizes of ``robot``'s foot box in metres."""
    return tuple(size * 0.5 for size in robot.foot_box)


@torch.no_grad()
@prediction_precision()
def validate_step_geometry(world, adapter, prediction, *, object_poses=None, held=None, ticks=None):
    """Each row's verdict, peak depth per check and deepest ticks from the collision, floor, landing and balance checks
    of every step of ``prediction``."""
    from cutamp.utils.collision import sphere_to_sphere_overlap
    from cutamp.optimization.ik.projection import collision_penetration
    from cutamp.utils.common import transform_spheres

    held = dict(held or {})
    carried = {name: arm for arm, (name, _) in held.items()}
    objects = world.movables + world.statics
    poses = {obj.name: world.get_object_pose(obj) for obj in objects}
    poses.update(object_poses or {})
    B = len(prediction.steps[0].valid_ticks)
    kp = world.kinematics.kinematics_config

    foot_body_ids = {arm: spheres_excluding(kp, links)
                     for arm, links in zip(("left", "right"), foot_links(world.model))}
    payload_ids = {arm: payload_body_ids(world, kp, arm) for arm in held}
    head = head_spheres(world)
    like = world.q_init
    physical_limits = like.new_tensor(_physical_joint_limits(adapter.robot, adapter.names))
    half = like.new_tensor(foot_half_extents(world.model))
    # Every object's box [O, 3] in its own frame and its pose [B, O, 4, 4] on every row.
    column = {obj.name: k for k, obj in enumerate(objects)}
    local = [_local_box(obj, like) for obj in objects]
    centres, halves = (torch.stack([box[k] for box in local]) if local else like.new_zeros(0, 3) for k in (0, 1))
    placed = (torch.stack([poses[obj.name].reshape(-1, 4, 4).expand(B, -1, -1) for obj in objects], 1)
              if objects else like.new_zeros(B, 0, 4, 4))
    local_spheres = {obj.name: world.get_collision_spheres(obj) for obj in objects
                     if obj in world.movables or obj.name in carried}
    # The largest sphere-pair count of one frame, which sets how many frames a chunk checks.
    sphere_count = sum(s.shape[-2] for s in local_spheres.values())
    max_pairs = max(1, world.kinematics.get_self_collision_config().collision_pairs.shape[0],
                    kp.link_sphere_idx_map.numel() * sphere_count, sphere_count ** 2)
    validation_chunk = max(1, min(16384, (32 << 20) // max_pairs))
    soles = world.model.sole_frames
    names, totals = [], None
    passed = prediction.steps[0].valid_ticks.new_ones(B)
    peak_ticks = []
    for index, step in enumerate(prediction.steps):
        q, _ = adapter.planner(step.trajectory, heading=ROOM)  # room coordinates, the frame of the checks
        T = q.shape[1]
        chosen = torch.arange(B * T, device=q.device)
        if ticks is not None and step.side != "HOLD":
            chosen = (torch.arange(B, device=q.device)[:, None] * T + ticks[index]).flatten().unique()

        per_tick = None  # [checks, B * T] depth of every whole-body check at every tick read
        moments = []
        for start in range(0, len(chosen), validation_chunk):
            frames = chosen[start:start + validation_chunk]
            rows = frames // T
            valid = step.valid_ticks.flatten()[frames]
            qpart = q.flatten(0, 1)[frames].contiguous()
            fk = world.kinematics.compute_kinematics(world.joint_state(qpart, heading=ROOM))
            if step.side == "HOLD":
                moments.append(fk.robot_com.reshape(-1, 4)[:, :2].clone())

            def link(name, state=fk):
                return state.tool_poses.get_link_pose(name, make_contiguous=True).get_matrix().reshape(-1, 4, 4)

            spheres = fk.robot_spheres.reshape(len(qpart), -1, 4)
            actual_joints = step.trajectory[4].flatten(0, 1)[frames]
            p, R = (v.flatten(0, 1)[frames] for v in step.trajectory[:2])
            spheres = _moving_head(spheres, p, R, actual_joints[:, adapter.columns], head)
            body_poses = placed[rows]  # [F, O, 4, 4]
            for name, arm in carried.items():
                grasp = held[arm][1].reshape(-1, 4, 4).expand(B, -1, -1)[rows]
                body_poses[:, column[name]] = link(world.tool_frame_for_arm(arm)) @ grasp
            boxes, _ = object_box(None, body_poses, (centres, halves))
            sphere_poses = {name: transform_spheres(local, body_poses[:, column[name]])
                            for name, local in local_spheres.items()}
            fixed = [s for name, s in sphere_poses.items() if name not in carried]
            pen = {
                "joint_hard_limit_rad": _physical_joint_excess(physical_limits, actual_joints),
                "robot_collision_m": collision_penetration(world, spheres, torch.cat(fixed, 1) if fixed else None),
                "body_floor_m": (spheres[..., 3] - spheres[..., 2]).amax(-1).clamp_min(0),
            }
            for name, arm in carried.items():
                obj_s = sphere_poses[name]
                # The payload against every robot sphere outside its holding hand.
                pen["payload_robot_" + arm] = sphere_to_sphere_overlap(obj_s, spheres.index_select(1, payload_ids[arm]))
                pen["payload_scene_" + arm] = world.collision_fn(obj_s[:, None].contiguous()).reshape(-1)
                others = [sp for other, sp in sphere_poses.items() if other != name]
                if others:
                    pen["payload_movables_" + arm] = sphere_to_sphere_overlap(obj_s, torch.cat(others, 1))
                pen["payload_floor_" + arm] = (obj_s[..., 3] - obj_s[..., 2]).amax(1).clamp_min(0)
            # [F, 2, 4, 4] both foot boxes, checked against the floor, the objects, each other and the body.
            feet = torch.stack([link(instr) for instr in soles], 1)
            feet[..., :3, 3] += feet[..., :3, 2] * half[2]
            bottom = feet[..., 2, 3] - (feet[..., 2, :3].abs() * half).sum(-1)
            foot_floor = (-UNIT_M - bottom).clamp_min(0)
            foot_objects = foot_object_depth(feet, half, boxes, halves)  # [F, 2, O]
            foot_checks = [(-obb_gap(feet[:, 0], half, feet[:, 1], half)).clamp_min(0)]
            for k, arm in enumerate(("left", "right")):
                # Every robot sphere off this foot's knee and ankle links, in the foot box's frame.
                body = spheres.index_select(1, foot_body_ids[arm])
                rel = ((body[..., :3] - feet[:, k, None, :3, 3]) @ feet[:, k, :3, :3]).abs() - half
                dist = rel.clamp_min(0.0).norm(dim=-1) + rel.amax(-1).clamp_max(0.0)
                foot_checks.append((body[..., 3] - dist).clamp_min(0).amax(-1))
            # Every check's depth on these frames as one [checks, F] table, in the order of ``names``.
            depths = [torch.stack(tuple(pen.values()))]
            for k in range(len(soles)):
                depths += [foot_floor[None, :, k], foot_objects[:, k].T]
            depths = torch.cat((*depths, torch.stack(foot_checks))).masked_fill(~valid, 0.0)
            if per_tick is None:
                per_tick = q.new_zeros(len(depths), B * T)
                if not names:
                    names += pen
                    for instr in soles:
                        names += [f"{instr}_floor_m"] + [f"{instr}_{obj.name}" for obj in objects]
                    names += ["foot_to_foot_m", "foot_body_left", "foot_body_right",
                              "floor_penetration_m", "landed_height_m", "landed_tilt_rad"]
            per_tick[:, frames] = depths
        per_tick = per_tick.reshape(len(per_tick), B, T)
        peak_ticks.append(per_tick.argmax(2).T.contiguous())
        # Each check's peak, then the soles' floor penetration and their landed height and tilt.
        peaks = torch.cat((per_tick.amax(2), torch.stack((  # [len(names), B]: no depth is below zero
            (-step.sole_height - UNIT_M).masked_fill(~step.valid_ticks[:, :, None], 0.0).amax((1, 2)).clamp_min(0.0),
            (step.sole_height[:, -1].abs() - UNIT_M).amax(-1).clamp_min(0.0),
            (step.sole_tilt[:, -1] - UNIT_RAD).amax(-1).clamp_min(0.0),
        ))))
        # A sole may sink up to UNIT_M into the floor.
        ground_ok = ((step.sole_height >= -UNIT_M) | ~step.valid_ticks[:, :, None]).all((1, 2))
        landed = (step.sole_height[:, -1].abs() <= UNIT_M).all(-1) & (step.sole_tilt[:, -1] <= UNIT_RAD).all(-1)
        ok = (peaks.amax(0) <= 1e-6) & ground_ok & landed
        if step.side == "HOLD":
            ok &= step.tracking_ok
            ok &= (step.sole_height.abs() <= UNIT_M).all((1, 2)) & (step.sole_tilt <= UNIT_RAD).all((1, 2))
            # The preparatory hold keeps its mass centre in its stance's functional stability region.
            from cutamp.optimization.objective.balance import functional_region_planes, margin_from_support_planes
            from cutamp.robots.model import hip_height_percent

            com = torch.cat(moments).reshape(B, T, 2)
            region = functional_region_planes(step.sole_trace[:, None, 0], world.model.sole_box,
                                              hip_height_percent(world.model, q))
            ok &= (margin_from_support_planes(com, *region) >= 0).all(1)
        else:
            p = step.phases
            ok &= p.deadline_ok & p.support_ok & p.hold_ok
        totals = peaks if totals is None else torch.maximum(totals, peaks)
        passed &= ok
    return {"valid": passed, "penetration": dict(zip(names, totals)), "peak_ticks": peak_ticks}


def model_step_record(adapter, initial, step, command, *, preparation=None):
    """A CPU replay record for the first row, including its actual control and whole-body traces."""
    labels = (
        "root_position",
        "root_rotation",
        "root_linear_velocity",
        "root_angular_velocity",
        "joint_position",
        "joint_velocity",
        "previous_actions",
        "observation_history",
        "command_state",
    )

    def array(value):
        # lists, so the record serializes to both JSON and pickle
        return value.detach().cpu().tolist()

    def snapshot(state):
        return {name: array(value[0]) for name, value in zip(labels, state.tensors)}

    ticks = int(step.valid_ticks[0].sum())
    model = adapter.predictor
    record = {
        "foot": step.side,
        "command": array(command[0]),
        "dt_s": CONTROL_DT,
        "step_ticks": int(step.clock[0]),
        "hold_ticks": ticks - int(step.clock[0]),
        "joint_names": list(adapter.names),
        "checkpoint_sha256": model.metadata["checkpoint_sha256"],
        "deployment_sha256": model.metadata["deployment_sha256"],
        "history_source": initial.history_source,
        "dynamics_normalized": array(initial.dynamics[0]),
        "dynamics_raw": array(adapter.raw_context(initial.dynamics[0])),
        "profile": dict(vars(model.profile)),
        "initial": snapshot(initial),
        "terminal": snapshot(step.terminal),
        "actions": array(step.actions[0, :ticks]),
        "trajectory": {name: array(value[0, :ticks]) for name, value in zip(labels, step.trajectory)},
        "issued_soles": array(step.reference[0]),
        "sole_trace": array(step.sole_trace[0, :ticks]),
        "sole_height": array(step.sole_height[0, :ticks]),
        "sole_tilt": array(step.sole_tilt[0, :ticks]),
    }
    if preparation is not None:
        hold = preparation.steps[0]
        frames = int(hold.valid_ticks[0].sum())
        record["preparation"] = {
            "mode": "HOLD",
            "hold_ticks": frames - 1,
            "dt_s": CONTROL_DT,
            "history_source": preparation.initial.history_source,
            "initial": snapshot(preparation.initial),
            "terminal": record["initial"],
            "actions": array(hold.actions[0, : frames - 1]),
            "trajectory": {name: array(value[0, :frames]) for name, value in zip(labels, hold.trajectory)},
            "sole_trace": array(hold.sole_trace[0, :frames]),
            "sole_height": array(hold.sole_height[0, :frames]),
            "sole_tilt": array(hold.sole_tilt[0, :frames]),
            "sole_drift_ok": bool(hold.tracking_ok[0]),
        }
    return record
