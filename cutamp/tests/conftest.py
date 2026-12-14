"""Shared pytest fixtures and helpers for cuTAMP's tests."""

import dataclasses
import functools
import gc
import importlib.util
import math
import os
import sys
import weakref
from pathlib import Path

import pytest
import torch

from cutamp.config import TAMPConfiguration
from cutamp.stepping.stance import UNIT_M, UNIT_RAD, planar

_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
#: Skips unless a GPU is visible, without touching CUDA at collection.
needs_cuda = pytest.mark.skipif(
    _cvd in ("", "-1") or (_cvd is None and not os.path.exists("/dev/nvidia0")),
    reason="Requires a CUDA device.",
)
#: Whether GraspGenX, which installs on x86_64 only, is installed.
HAS_GRASPGENX = importlib.util.find_spec("graspgenx") is not None
_NO_GRASPGENX = "Requires GraspGenX, which installs on x86_64 only: every picked object's grasps come from it."
#: Skips unless GraspGenX is installed.
needs_graspgenx = pytest.mark.skipif(not HAS_GRASPGENX, reason=_NO_GRASPGENX)

#: The IK's success tolerances, and the balance gate's sole drift.
POS_TOL, ROT_TOL = UNIT_M, UNIT_RAD


def link_kinematics(world):
    """Return a Kinematics of ``world``'s model whose tool frames are its support frame and every massive link."""
    import copy
    from curobo.kinematics import Kinematics, KinematicsCfg
    from cutamp.robots.curobo import _check_joint_order, curobo_cfg
    kp, support = world.kinematics.kinematics_config, world.model.support_link
    tools = [support] + [n for n, i in kp.link_name_to_idx_map.items() if kp.link_masses_com[i, 3] > 0 and n != support]
    cached = curobo_cfg(world.model)["robot_cfg"]["kinematics"]
    before = list(cached["tool_frames"])
    cfg = copy.deepcopy(curobo_cfg(world.model))  # from_robot_yaml_file writes tool_frames into the dict it is given
    kin = Kinematics(KinematicsCfg.from_robot_yaml_file(cfg, tool_frames=tools, device_cfg=world.kinematics.device_cfg),
                     compute_spheres=False)
    _check_joint_order(world.model, kin.joint_names)
    assert cached["tool_frames"] == before  # a rewritten cache would break every later solver in the process
    return kin


#: The blocks scene's task plan, block3 in the left hand and block2 in the right, both picked before either is placed.
BLOCKS_ACTIONS = (("LeftPick", "block3"), ("RightPick", "block2"), ("LeftPlace", "block3"), ("RightPlace", "block2"))


def skeleton_through(initial, goal, *actions):
    """Return the task plan from ``initial`` to ``goal`` whose picks and places are the ``(operator, object)``
    ``actions`` in order."""
    from collections import deque

    from cutamp.domain.domain import ARM_OPERATORS
    from cutamp.task_planning.grounding import _Node, get_valid_ground_operators
    from cutamp.task_planning.step_task import _search_key

    def through_motions(node):
        """Return the nodes reached from ``node`` by arm motions alone that end in a pick, a place or the goal."""
        found, frontier, seen = [], deque([node]), {_search_key(node.state)}
        while frontier:
            at = frontier.popleft()
            for op in sorted(get_valid_ground_operators(at, ARM_OPERATORS), key=lambda op: op.name):
                child = _Node(op.apply(at.state), at, op)
                if op.operator.metadata.is_actionable or goal.issubset(child.state):
                    found.append(child)
                elif _search_key(child.state) not in seen:
                    seen.add(_search_key(child.state))
                    frontier.append(child)
        return found

    node = _Node(initial, None, None)
    for name, obj in actions:
        (node,) = [n for n in through_motions(node)
                   if n.operator.operator.metadata.is_actionable and (n.operator.operator.name, n.operator.arg("obj")) == (name, obj)]
    if not goal.issubset(node.state):
        (node,) = through_motions(node)  # the closing motions, when the goal also asks for free hands
    assert goal.issubset(node.state)
    return node.extract_solution()


STEP_OF = {"L": "LeftStep", "R": "RightStep"}


def with_steps(skeleton, blocks, initial, goal):
    """Return ``skeleton`` re-grounded with the feet of ``blocks``, such as ``{0: "LRL"}``, stepping before those picks'
    and places' approaches."""
    from cutamp.domain.domain import ARM_OPERATORS, STEP_OPERATORS
    from cutamp.task_planning.grounding import _Node, get_valid_ground_operators

    actions = [i for i, op in enumerate(skeleton) if op.operator.metadata.action_type in ("pick", "place")]
    prefixes = {}
    for block, order in blocks.items():
        if not 0 <= block < len(actions) or not order or set(order) - set(STEP_OF):
            raise ValueError(f"Invalid step block {block}: {order!r}; expected a manipulation index and feet L, R")
        approach = actions[block] - 1
        meta = skeleton[approach].operator.metadata if approach >= 0 else None
        if meta is None or not meta.is_motion or meta.action_type is not None:
            raise ValueError(f"Manipulation {block} must follow an approach")
        prefixes[approach] = tuple(STEP_OF[foot] for foot in order)

    operators = {op.name: op for op in (*ARM_OPERATORS, *STEP_OPERATORS)}
    wanted = []
    for i, ground in enumerate(skeleton):
        wanted.extend((name, {}) for name in prefixes.get(i, ()))
        bindings = {p.name: ground.arg(p.name) for p in ground.operator.parameters if p.type in ("movable", "surface")}
        wanted.append((ground.operator.name, bindings))

    node = _Node(initial, None, None)
    for name, bindings in wanted:
        candidates = [
            op
            for op in get_valid_ground_operators(node, [operators[name]])
            if all(op.arg(param) == value for param, value in bindings.items())
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected one applicable grounding for {name} {bindings}, found {len(candidates)}")
        op = candidates[0]
        node = _Node(op.apply(node.state), node, op)
    if not goal.issubset(node.state):
        raise ValueError(f"Re-grounded skeleton misses goal facts {goal - node.state}")
    return node.extract_solution()


def blocks_env(height: float = 0.75):
    """Return the blocks scene with its blocks and goal pad raised onto a table top ``height`` metres up."""
    from cutamp.problem.utils import get_env_dir, load_env, raise_surface_height

    return raise_surface_height(load_env(os.path.join(get_env_dir(), "blocks.yml")), height)


def left_pick(env):
    """Return ``env`` with its goal narrowed to the left hand holding block3."""
    from cutamp.domain.domain import FLUENTS

    env.goal_state = frozenset([next(f for f in FLUENTS if f.name == "LeftHolding").ground("block3")])
    return env


def make_world():
    """Return :func:`blocks_env`'s T2 world at home with each hand's GraspGenX grasps, or skip without GraspGenX."""
    if not HAS_GRASPGENX:
        pytest.skip(_NO_GRASPGENX)
    from cutamp.problem.tamp_world import home_world
    from cutamp.robots import load_t2
    from cutamp.robots.model import load_sweep_volume
    from cutamp.sampling.grasps import grasp_sets

    model, env = load_t2(), blocks_env()
    world = home_world(model, env)
    for arm, path in model.sweep_volume.items():
        sets = grasp_sets(env.movables, world.device_cfg.device, max_grasps=TAMPConfiguration().num_particles,
                          sweep_volume=load_sweep_volume(path), counts={})
        world.grasps.update({(name, arm): grasps for name, grasps in sets.items()})
    return world


@pytest.fixture(autouse=True)
def _free_cuda_between_tests():
    """Free GPU memory and a failed test's traceback after a test that grew reserved memory past 1 GiB."""
    cuda = torch.cuda.is_available()
    before = torch.cuda.memory_reserved() if cuda else 0
    yield
    # drop the test's cached fallback planner so its memory does not trip the gate below
    preview = sys.modules.get("cutamp.motion.step_preview")
    if preview is not None:
        getattr(preview._PLANNERS, "cache", {}).clear()
    if cuda and torch.cuda.memory_reserved() > max(before, 1 << 30):
        sys.last_type = sys.last_value = sys.last_traceback = None
        gc.collect()
        torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def _world_slot():
    """Hold the module's world so teardown can free it."""
    slot = [make_world()]
    yield slot
    slot.clear()
    sys.last_type = sys.last_value = sys.last_traceback = None  # a failed test's traceback holds its locals
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def world(_world_slot):
    """:func:`make_world`'s world, one per module."""
    return _world_slot[0]


@pytest.fixture(scope="module")
def planner(world):
    """``world``'s motion planner on the world's stance, as solve_curobo builds it."""
    from cutamp.motion.motion_solver import build_motion_planner
    with build_motion_planner(world, initial_soles=planar(world.stance_soles)) as mp:
        yield mp


def landing_predictor(bundle=None):
    """Return the landing predictor of the step model ``bundle``, the T2's by default, loaded once per bundle."""
    if bundle is None:
        from cutamp.robots import load_t2
        bundle = load_t2().step.bundle
    return _loaded_predictor(Path(bundle))


@functools.cache
def _loaded_predictor(bundle: Path):
    from cutamp.stepping.landing_predictor import LandingPredictor
    return LandingPredictor(bundle)


def zero_step_plan(world, num_particles: int = 64, actions=BLOCKS_ACTIONS, seed: int = 0, **config):
    """Return the planner's stepless ``PlanOptimization`` on ``world`` through ``actions``, seeded with ``seed``."""
    from cutamp.optimization.loop.plan_optimization import start_optimization
    from cutamp.task_planning.plan_search import RankedPlan

    initial, goal = world.initial_state, world.goal_state
    skeleton = with_steps(skeleton_through(initial, goal, *actions), {}, initial, goal)
    proposal = RankedPlan(skeleton, ("none",) * len(actions), 0.0)
    cfg = TAMPConfiguration(num_particles=num_particles, **config)
    torch.manual_seed(seed)
    return start_optimization(proposal, world, cfg, landing_predictor(world.model.step.bundle), None,
                              default_checker(), reducer=default_reducer())


@pytest.fixture(scope="module")
def zero_plan(world):
    """Read-only ``[skeleton, particles]`` of :func:`zero_step_plan`'s 64-particle plan without its grasp indices."""
    plan = zero_step_plan(world)
    held = [plan.arm_skeleton, {k: v for k, v in plan.particles.items() if not k.endswith("_idx")}]
    del plan  # the list holds the only references
    yield held
    held.clear()


def make_plan(c, **kw):
    """Return ``start_optimization`` on the captured call ``c`` after ``torch.manual_seed(0)``."""
    from cutamp.optimization.loop.plan_optimization import start_optimization

    torch.manual_seed(0)
    return start_optimization(c["proposal"], c["world"], c["config"], c["predictor"], c["initial_state"], c["checker"],
                              reducer=c["reducer"], **kw)


@pytest.fixture(scope="module")
def stepped_call():
    """The planner's call into the stepped route for block3 onto the floor's goal pad with one left step first."""
    from cutamp.domain.domain import On

    env = blocks_env(0.0)
    env.goal_state = frozenset([On.ground("block3", "goal")])
    return _captured_stepped_call(env)


@pytest.fixture(scope="module")
def stepped_near_call():
    """The planner's call into the stepped route for block3 from a 0.4 m table onto a small pad beside it."""
    from cutamp.domain.domain import On

    env = blocks_env(0.4)
    block = next(o for o in env.movables if o.name == "block3")
    pad = next(o for o in env.statics if o.name == "goal")
    pad.pose[:3] = [block.pose[0] - 0.03, block.pose[1] + 0.025, block.pose[2] - 0.036]  # its top at the table's height
    pad.dims[:2] = [0.19, 0.11]
    env.goal_state = frozenset([On.ground("block3", "goal")])
    return _captured_stepped_call(env)


def _captured_stepped_call(env):
    """Return the planner's call into the stepped route for ``env`` with one left step before the left pick."""
    import tempfile

    from cutamp import algorithm as alg
    from cutamp.optimization.loop.plan_result import PlanResult

    if not HAS_GRASPGENX:
        pytest.skip(_NO_GRASPGENX)
    got = {}

    def capture(proposal, world, config, reducer, checker, **kw):
        got.update(proposal=proposal, world=world, config=config, reducer=reducer, checker=checker, **kw)
        return PlanResult([], None, "unresolved", "captured")

    with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as out:
        only_schedule(mp, ("L", "none"), "left")
        first_schedules(mp, 1)
        mp.setattr(alg, "_refine_step_schedule", capture)
        torch.manual_seed(641)
        cfg = TAMPConfiguration(enable_visualizer=False, curobo_plan=False, experiment_root=out, num_particles=16)
        alg.run_cutamp(env, cfg, default_reducer(), default_checker(), experiment_id="capture")
    return got


def only_schedule(monkeypatch, orders, arm):
    """Pass on only the plan search's plans whose picks and places all use ``arm`` with these foot ``orders``."""
    from cutamp.task_planning import plan_search as search_module

    skeletons = search_module.plan_search

    def matching(*args, **kwargs):
        for proposal in skeletons(*args, **kwargs):
            arms = {op.operator.metadata.arm for op in proposal.skeleton if op.operator.metadata.is_actionable}
            if proposal.orders == tuple(orders) and arms == {arm}:
                yield proposal

    monkeypatch.setattr(search_module, "plan_search", matching)


def first_schedules(monkeypatch, count):
    """Pass on only the first ``count`` plans of the plan search."""
    from itertools import islice

    from cutamp.task_planning import plan_search as search_module

    skeletons = search_module.plan_search
    monkeypatch.setattr(search_module, "plan_search", lambda *a, **kw: islice(skeletons(*a, **kw), count))


def clone_particles(particles: dict) -> dict:
    """Return fresh leaf copies of ``particles``, each keeping its ``requires_grad``."""
    return {k: v.detach().clone().requires_grad_(v.requires_grad) for k, v in particles.items()}


def world_stances(world, n: int) -> torch.Tensor:
    """Return the world's ``[n, 2, 3]`` stance, each sole as (x, y, yaw), once per row."""
    return planar(world.stance_soles).expand(n, -1, -1)


def fixed_stances(world, particles: dict) -> dict:
    """Return ``CostFunction``'s ``achieved_stances`` for feet that never move, under every key of ``particles``."""
    return {k: world_stances(world, v.shape[0]) for k, v in particles.items()}


def poses(world, q: torch.Tensor, frame: str) -> torch.Tensor:
    """Return the ``[B, 4, 4]`` world poses of ``frame`` at the postures ``q``."""
    from cutamp.optimization.objective.balance import fk_state
    state = fk_state(world, q.contiguous(), heading=0.0)
    return state.tool_poses.get_link_pose(frame, make_contiguous=True).get_matrix().reshape(-1, 4, 4)


def sole_errors(world, q: torch.Tensor, goals=None):
    """Return each sole's position and rotation error at ``q`` against ``goals``, by default the world's stance."""
    from cutamp.optimization.objective.balance import fk_state
    from cutamp.utils.common import curobo_pose_error, sole_matrices
    soles = sole_matrices(fk_state(world, q.contiguous(), heading=0.0).tool_poses, world.model.sole_frames, -1)
    return curobo_pose_error(soles, (world.stance_soles if goals is None else goals).expand_as(soles))


def balanced(world, q) -> torch.Tensor:
    """Return whether each posture of ``q`` has its CoM inside the stance's functional stability region."""
    from cutamp.optimization.objective.balance import COM_TOL, functional_stability_penalties
    particles = {"q": q, "q@heading": q.new_zeros(len(q))}
    return functional_stability_penalties(world, particles, {"q": world_stances(world, len(q))})["q"] <= COM_TOL


def ik_check(world, q, world_from_ee, arms, movables, tol):
    """Return ``(ok, safe, hand_err)``, where ``safe`` is balanced, planted and collision-free and ``ok`` adds the hand
    on ``world_from_ee`` within ``tol``."""
    from curobo.types import Pose

    from cutamp.optimization.objective.balance import fk_state
    from cutamp.utils.common import curobo_pose_error
    from cutamp.optimization.ik.projection import _row_layout, _row_tool_pose, collision_penetration

    arms = (arms,) if isinstance(arms, str) else tuple(arms)
    _, is_left = _row_layout(world.model, arms, q.shape[0], q.shape[1], q.device, q.dtype)
    state = fk_state(world, q, heading=0.0)
    pos, quat = _row_tool_pose(state, world.tool_frame_for_arm("left"), world.tool_frame_for_arm("right"), is_left)
    pos_err, rot_err = curobo_pose_error(
        Pose(position=pos.contiguous(), quaternion=quat.contiguous()).get_matrix(), world_from_ee,
    )
    safe = (balanced(world, q)
            & soles_on_stance(world, state)
            & (collision_penetration(world, state.robot_spheres, movables) <= 0))
    return safe & tol.met(pos_err, rot_err), safe, pos_err + rot_err


def soles_on_stance(world, state) -> torch.Tensor:
    """Return whether both soles of the FK ``state`` lie on the world's stance within the checker's tolerances."""
    from cutamp.optimization.objective.balance import soles_planted
    from cutamp.utils.common import curobo_pose_error, sole_matrices

    sole_pos, sole_rot = curobo_pose_error(sole_matrices(state.tool_poses, world.model.sole_frames, -1),
                                           world.stance_soles)
    return soles_planted(sole_pos, sole_rot).all(-1)


def physical_support_margin(com_xy, soles_xyyaw, sole_box):
    """Return the signed clearance in metres of ``com_xy`` from the hull of two soles of size ``sole_box``."""
    from cutamp.optimization.objective.balance import margin_from_support_planes, physical_support_planes
    return margin_from_support_planes(com_xy, *physical_support_planes(soles_xyyaw, sole_box))


def home_stance(model) -> torch.Tensor:
    """Return ``model``'s ``[2, 3]`` float64 home stance."""
    x, y = model.home_mid_x, model.home_sole_y
    return torch.tensor([[x, y, 0.0], [x, -y, 0.0]], dtype=torch.float64)


def stand_on_the_stance(world, seed: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """Return ``seed`` with each row's base re-solved onto the stance, or home's base and body past a limit."""
    import roma

    model = world.model
    # the floating base's joints in ``model.base`` order, x, y, z then YXZ Euler
    base = ("base_j_x", "base_j_y", "base_j_z", "base_j_pitch", "base_j_roll", "base_j_yaw")
    assert tuple(model.joint_names[model.base]) == base, model.joint_names[model.base]
    sole = poses(world, seed, model.sole_frames[0])
    stance = world.stance_soles[0]
    q_base = seed[:, model.base]
    rot = stance[:3, :3] @ sole[:, :3, :3].transpose(-1, -2)
    new_rot = rot @ roma.euler_to_rotmat("YXZ", q_base[:, 3:])
    new_pos = (rot @ (q_base[:, :3] - sole[:, :3, 3]).unsqueeze(-1)).squeeze(-1) + stance[:3, 3]
    new_base = torch.cat([new_pos, roma.rotmat_to_euler("YXZ", new_rot)], dim=-1)
    inside = ((lower[model.base] <= new_base) & (new_base <= upper[model.base])).all(-1, keepdim=True)
    home = torch.tensor(model.home, device=seed.device, dtype=seed.dtype)
    out = seed.clone()
    out[:, model.base] = torch.where(inside, new_base, home[model.base])
    out[:, model.body] = torch.where(inside, seed[:, model.body], home[model.body])
    return out


#: The leg joints :func:`noisy_start` draws once for both legs.
MIRRORED_LEG_JOINTS = ("knee_pitch", "ankle_pitch")
#: The leg joints :func:`noisy_start` holds at home.
HELD_LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "ankle_roll")


def noisy_start(world, batch_size: int, arm, noise_std: float) -> torch.Tensor:
    """Return ``world.q_init`` plus Gaussian noise on the body and ``arm`` (None for both), stood back on the stance."""
    model = world.model
    seed = world.q_init.unsqueeze(0).expand(batch_size, -1).clone()
    noise = torch.randn(batch_size, seed.shape[-1], device=seed.device) * noise_std
    noise[:, model.base] = 0.0  # re-solved from the stance below
    if arm == "left":
        noise[:, model.right_arm] = 0.0
    elif arm == "right":
        noise[:, model.left_arm] = 0.0
    col = list(model.joint_names).index
    for joint in MIRRORED_LEG_JOINTS:
        noise[:, col(f"right_{joint}_joint")] = noise[:, col(f"left_{joint}_joint")]
    for joint in HELD_LEG_JOINTS:
        for side in ("left", "right"):
            noise[:, col(f"{side}_{joint}_joint")] = 0.0
    lower, upper = world.joint_limits.to(seed.device, seed.dtype)  # equal pitch limits keep the pairs mirrored
    return stand_on_the_stance(world, torch.clamp(seed + noise, min=lower, max=upper), lower, upper)


def hips_crossed(world) -> torch.Tensor:
    """Return home with both hip rolls at their inward limits, a self-colliding posture."""
    names, (lo, hi) = list(world.model.joint_names), world.joint_limits
    q = world.q_init.clone()
    q[names.index("left_hip_roll_joint")] = lo[names.index("left_hip_roll_joint")]  # +x roll swings a foot to +y
    q[names.index("right_hip_roll_joint")] = hi[names.index("right_hip_roll_joint")]
    return q


#: The 3 cm move of every hand target in the GN tests.
MOVE = (0.03, 0.0, 0.0)
#: A hand move 60 cm forward and 20 cm down that no balanced posture on the stance can follow.
FAR = (0.60, 0.0, -0.20)


def _ik_inputs(world, skeleton, particles, conf):
    """Return the arm, hand target and movable spheres of the pick or place whose posture is ``conf``."""
    from cutamp.optimization.loop.rollout import movable_spheres_fn
    from cutamp.utils.common import action_4dof_to_mat4x4, grasp_7dof_to_mat4x4
    idx, op = next((idx, op) for idx, op in enumerate(skeleton)
                   if op.operator.metadata.action_type in ("pick", "place") and op.values[-1] == conf)
    arm, obj, grasp = op.operator.metadata.arm, *op.values[:2]
    pick = op.operator.metadata.action_type == "pick"
    world_from_obj = world.get_object_pose(obj) if pick else action_4dof_to_mat4x4(particles[op.values[2]])
    target = world_from_obj @ grasp_7dof_to_mat4x4(particles[grasp]) @ world.tool_from_ee[world.tool_frame_for_arm(arm)]
    return arm, target, movable_spheres_fn(world, skeleton, idx)(particles)


def accepted(world, plan, conf):
    """Return which rows of ``plan``'s posture ``conf`` :func:`ik_check` accepts at the default tolerances."""
    from cutamp.optimization.objective.judging import IKTol
    skeleton, particles = plan
    arm, target, movables = _ik_inputs(world, skeleton, particles, conf)
    return ik_check(world, particles[conf], target, arm, movables, IKTol.from_checker(default_checker()))[0]


def first_pick(world, plan):
    """Return the arm, posture name and :func:`accepted` rows of ``plan``'s first pick."""
    skeleton, particles = plan
    op = next(op for op in skeleton if op.operator.metadata.action_type == "pick")
    conf = op.values[-1]
    return op.operator.metadata.arm, conf, particles[conf][accepted(world, plan, conf)]


def hand_error(world, q, targets, arm):
    """Return the position error in metres of ``arm``'s hand at ``q`` against ``targets``."""
    from cutamp.utils.common import curobo_pose_error
    return curobo_pose_error(poses(world, q, world.tool_frame_for_arm(arm)), targets)[0]


def moved_targets(world, q, arm, move=MOVE):
    """Return each row's hand pose at ``q`` moved by ``move`` and the hand error against it."""
    targets = poses(world, q, world.tool_frame_for_arm(arm))
    targets[:, :3, 3] += torch.tensor(move, device=q.device)
    return targets, hand_error(world, q, targets, arm)


def actuated(world) -> list:
    """Return the columns of every joint but the base's six virtual ones."""
    base = set(range(len(world.model.joint_names))[world.model.base])
    return [j for j in range(len(world.model.joint_names)) if j not in base]


def transitions(planner):
    """Return every trajopt transition model of ``planner``."""
    ts = planner.trajopt_solver
    rollouts = list(ts.get_all_rollout_instances()) + list(ts.additional_metrics_rollouts.values())
    return [tm for r in rollouts for tm in (r.transition_model, r.metrics_transition_model)]


def criteria_rows(planner) -> list:
    """Return a copy of every tool-pose cost's stacked criteria in the planner's trajopt and IK rollouts."""
    rows = []
    for solver in (planner.trajopt_solver, planner.ik_solver):
        core = solver.core
        for rollout in [*core.get_all_rollout_instances(), *core.additional_metrics_rollouts.values()]:
            for cost in rollout.get_cost_component_by_name("tool_pose"):
                stack = cost._stacked_tool_pose_criteria
                rows.append((list(stack.tool_frames),
                             {name: getattr(stack, name).clone() for name in stack.tensor_field_names()}))
    return rows


def row_is(rows, frame, criteria) -> bool:
    """Whether ``frame``'s row equals ``criteria`` in every stack of ``rows``, tensor by tensor."""
    return all(torch.equal(stack[name][frames.index(frame)], getattr(criteria, name))
               for frames, stack in rows for name in stack)


def home_soles(model, device_cfg) -> torch.Tensor:
    """Return ``model``'s ``[2, 3]`` soles at home as x, y, yaw."""
    from curobo.types import JointState

    from cutamp.robots.curobo import get_kinematics
    from cutamp.utils.common import sole_matrices

    kin = get_kinematics(model, device_cfg)
    home = torch.tensor(model.home, device=device_cfg.device)[None]
    ks = kin.compute_kinematics(JointState.from_position(home, joint_names=list(kin.joint_names)))
    return planar(sole_matrices(ks.tool_poses, model.sole_frames))


def scene_planner(use_cuda_graph):
    """Return the T2's model, home soles and motion planner on :func:`blocks_env`, without a world."""
    from curobo.types import DeviceCfg

    from cutamp.robots import load_t2
    from cutamp.robots.curobo import get_motion_planner
    from cutamp.utils.common import get_world_cfg

    model, dc = load_t2(), DeviceCfg()
    soles = home_soles(model, dc)
    planner = get_motion_planner(model, get_world_cfg(blocks_env(), include_movables=True),
                                 use_cuda_graph=use_cuda_graph, device_cfg=dc, initial_soles=soles, heading=0.0)
    return model, soles, planner


def _unbalanceable(model, soles, planner):
    """Return home, home with both arms raised forward, and a stance on which only home is balanced."""
    from types import SimpleNamespace

    from curobo.types import DeviceCfg, JointState

    from cutamp.optimization.objective.balance import ComOverAchievedStanceCost, ComOverStanceCostCfg

    names = list(planner.trajopt_solver.joint_names)
    home = torch.tensor(model.home, device=soles.device)[None]
    forward = home.clone()
    forward[0, [names.index(j) for j in names if "shoulder_pitch" in j.lower()]] -= 1.5

    def outside(q, stance):  # the mass centre's distance past the region, at rest
        cost = ComOverAchievedStanceCost(ComOverStanceCostCfg(weight=[1.0], device_cfg=DeviceCfg()), stance, model, heading=0.0)
        ks = planner.kinematics.compute_kinematics(JointState.from_position(q, joint_names=names))
        return float(cost.outside(SimpleNamespace(cuda_robot_model_state=SimpleNamespace(robot_com=ks.robot_com[None]),
                                                  joint_state=SimpleNamespace(position=q[None]))))

    back = soles.clone()
    back[:, 0] -= 0.2  # far enough back that the region's front side binds
    stance = soles.clone()
    stance[:, 0] += 0.005 + outside(home, back) - 0.2
    assert outside(home, stance) < 0 < outside(forward, stance)
    return home, forward, stance


def straight_path(start, goal):
    """Return the two-posture path from ``start`` to ``goal`` as a planning call's ``around``."""
    from curobo.types import JointState

    position = torch.cat((start.position.reshape(1, -1), goal.reshape(1, -1).to(start.position)))
    return JointState.from_position(position, joint_names=list(start.joint_names))


def plan_unbalanceable(planner, model, soles, max_attempts):
    """Return plan_cspace's result for :func:`_unbalanceable`'s segment on its stance."""
    from curobo.types import JointState

    home, forward, stance = _unbalanceable(model, soles, planner)
    names = list(planner.trajopt_solver.joint_names)
    planner.set_support_stance(stance)
    start = JointState.from_position(home, joint_names=names)
    try:
        with torch.enable_grad():
            return planner.plan_cspace(JointState.from_position(forward, joint_names=names), start,
                                       max_attempts=max_attempts, around=straight_path(start, forward))
    finally:
        planner.set_support_stance(soles)


#: A stand-in stance, each sole as (x, y, yaw), 0.1 m to each side of the origin.
HOME_SOLES = ((0.0, 0.10, 0.0), (0.0, -0.10, 0.0))
#: Where :func:`make_step_task`'s hands reach, in the stance frame.
STEP_TASK_CELLS = ((0.3, 0.005, 0.555), (0.3, 0.005, 0.655))


def atlas(points=((0.005, 0.005, 0.505),), arms=("left",)):
    """A hand reach map in which each of ``arms`` reaches the cells of ``points`` from :data:`HOME_SOLES`."""
    from cutamp.task_planning.reachability import ReachMap

    m = ReachMap(0.01, {"home_soles": HOME_SOLES})
    m.add_stance(HOME_SOLES, [{"arm": arm, "posture": "stand", "points": points} for arm in arms])
    return m


def arm_alone(shoulders, radius, turn=0.0):
    """Return a comfort region of ``shoulders``, sphere ``radius`` and waist ``turn`` with no low part."""
    from cutamp.robots.model import ComfortReach

    return ComfortReach(shoulders, radius, ankle_x=-0.04, low_top=0.0,
                        spots=((0.10, 0.40, 0.12, 0.10), (0.60, 0.46, 0.09, 0.08)), turn=turn)


def comfort_level(radius):
    """A comfort region ``radius`` wide at 0.55-0.65 m, from shoulders 0.60 m over the stance's middle."""
    return arm_alone({"left": (0.0, 0.0, 0.60), "right": (0.0, 0.0, 0.60)}, (radius ** 2 + 0.05 ** 2) ** 0.5)


def make_step_task(*, block=(0.3, 0.0, 0.55), table=None, arms=("left", "right"), dims=(0.1, 0.1, 0.1), junk=None,
                   seed=0, comfort=None, cells=STEP_TASK_CELLS):
    """Return a plan search task to put ``block`` on ``table`` in a stand-in T2 world without kinematics."""
    from types import SimpleNamespace

    from cutamp.domain import domain
    from cutamp.robots import load_t2
    from cutamp.task_planning.reachability_tests import ReachabilityTests
    from cutamp.task_planning.step_task import StepTask

    line = comfort_level(comfort) if isinstance(comfort, float) else comfort
    placed = {"block": block, "table": block if table is None else table, "junk": junk}
    things = {name: SimpleNamespace(name=name, pose=(*pose, 1, 0, 0, 0), dims=dims)
              for name, pose in placed.items() if pose}

    def pose_of(obj):
        matrix = torch.eye(4, dtype=torch.float64)
        matrix[:3, 3] = torch.tensor(obj.pose[:3], dtype=torch.float64)
        return matrix

    soles = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)  # float64 so the sampler's start equals HOME_SOLES
    soles[:, 1, 3] = torch.tensor([0.10, -0.10], dtype=torch.float64)
    world = SimpleNamespace(
        initial_state=domain.get_initial_state(["block"] + (["junk"] if junk else []), ["table"]),
        goal_state=frozenset([domain.On.ground("block", "table")]),
        get_object=lambda name: things[name],
        arm_home_ee_world={"left": torch.tensor([0.0, 0.2, 0.5]), "right": torch.tensor([0.0, -0.2, 0.5])},
        movables=[things[name] for name in ("block", "junk") if name in things], statics=[things["table"]],
        get_object_pose=pose_of, model=load_t2() if line is None else dataclasses.replace(load_t2(), comfort=line),
        stance_soles=soles,
    )
    return StepTask(ReachabilityTests(atlas(cells, arms)), world, domain.ARM_OPERATORS, HOME_SOLES, seed=seed)


def _rerun_poses(translation, mat3x3):
    """Return ``[n, 4, 4]`` poses from Rerun's Transform3D translations and column-major 3x3 matrices."""
    import numpy as np
    pose = np.tile(np.eye(4), (len(translation), 1, 1))
    pose[:, :3, 3] = np.asarray(translation, dtype=np.float64).reshape(-1, 3)
    pose[:, :3, :3] = np.asarray(mat3x3, dtype=np.float64).reshape(-1, 3, 3).transpose(0, 2, 1)
    return pose


def logged_poses(path, entity: str):
    """Return the ``[n, 4, 4]`` Transform3D poses logged at ``entity`` in the Rerun recording at ``path``, in order."""
    import rerun as rr
    table = rr.dataframe.load_recording(str(path)).view(index="log_tick", contents=f"/{entity}").select().read_all()
    return _rerun_poses(table[f"/{entity}:Transform3D:translation"].to_pylist(),
                        table[f"/{entity}:Transform3D:mat3x3"].to_pylist())


def column_poses(columns):
    """Return the ``[n, 4, 4]`` poses in ``get_rr_columns``'s Transform3D columns."""
    values = {str(c.component_descriptor()): c.as_arrow_array().to_pylist() for c in columns}
    return _rerun_poses(values["Transform3D:translation"], values["Transform3D:mat3x3"])


def record(path, make_robot, *calls):
    """Run ``make_robot()`` and each ``call(robot)`` into a Rerun recording saved at ``path`` and return the robot."""
    import rerun as rr
    rec = rr.RecordingStream("cutamp_test_viewer")
    memory = rec.memory_recording()
    with rec:
        robot = make_robot()
        for call in calls:
            call(robot)
    rec.flush()
    path.write_bytes(memory.drain_as_bytes())
    return robot


#: Ignores numpy's deprecation warning from yourdfpy's float() on 1-element arrays.
yourdfpy_float = pytest.mark.filterwarnings("ignore:Conversion of an array with ndim > 0:DeprecationWarning")


def default_checker():
    """The ``ConstraintChecker`` on the default tolerances, as ``run_cutamp.py`` builds it."""
    from cutamp.optimization.objective.judging import ConstraintChecker
    from cutamp.scripts.utils import default_constraint_to_tol
    return ConstraintChecker(default_constraint_to_tol.copy())


def default_reducer():
    """The ``CostReducer`` on the default multipliers, as ``run_cutamp.py`` builds it."""
    from cutamp.optimization.objective.judging import CostReducer
    from cutamp.scripts.utils import default_constraint_to_mult
    return CostReducer(default_constraint_to_mult.copy())


def run_optimizer(plan, config, optimizer=None, visualizer=None, timer=None) -> tuple:
    """Return ``(opt_metrics, timer)`` of one run of ``optimizer`` on ``plan``, by default the default Adam loop."""
    from cutamp.optimization.loop.adam_loop import run_adam_loop
    from cutamp.utils.timer import TorchTimer
    from cutamp.utils.visualizer import Visualizer
    timer, visualizer = timer or TorchTimer(), visualizer or Visualizer(None)
    if optimizer is None:
        opt_metrics, _ = run_adam_loop(plan, config, default_reducer(), default_checker(), timer, visualizer)
    else:
        opt_metrics, _ = optimizer(plan, timer, visualizer)
    return opt_metrics, timer


class SpyVis:
    """Duck-typed visualizer that records each ``opt_*`` time step and each logged loss."""

    def __init__(self, config):
        self.config = config
        self.opt_steps, self.losses = [], []

    def set_time_sequence(self, timeline: str, val: int) -> None:
        if timeline.startswith("opt_"):
            self.opt_steps.append(val)

    def log_scalar(self, name: str, value: float) -> None:
        if name == "loss":
            self.losses.append(value)

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: None


def twin_body(body):
    """Return ``body`` on fresh clones of its particles sharing its FK sites, to run before ``body``'s own step."""
    clones = clone_particles(body.particles)
    clone_of = {id(body.particles[name]): clone for name, clone in clones.items()}
    return dataclasses.replace(
        body, particles=clones, params=[clone_of[id(p)] for p in body.params],
        grad_masks={id(clone_of[i]): m for i, m in body.grad_masks.items()},
    )


def step_outputs(packed, vis, params) -> dict:
    """Return clones of one step's ``packed``, vis outputs and params' ``.grad``."""
    def clone(t):
        return None if t is None else t.detach().clone()

    out = {"packed": clone(packed), "grads": [clone(p.grad) for p in params]}
    if vis is not None:
        _, cost_dict, costs, mask = vis
        out["costs"], out["mask"] = clone(costs), clone(mask)
        out["values"] = {
            (cost, name): clone(v) for cost, entry in cost_dict.items() for name, v in entry["values"].items()
        }
    return out


#: torch.testing.assert_close's float32 tolerances, which the graph and lockstep tests compare at.
F32_RTOL, F32_ATOL = 1.3e-6, 1e-5


def close_diffs(a, b, path: str = "") -> list:
    """Return every ``(path, detail)`` difference between ``a`` and ``b``, floats compared at ``F32_RTOL`` and
    ``F32_ATOL``."""
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        # compare dtype, shape and device first, since != promotes and broadcasts
        if (a.dtype, a.shape, a.device) != (b.dtype, b.shape, b.device):
            return [(path, f"{a.dtype} {tuple(a.shape)} {a.device} vs {b.dtype} {tuple(b.shape)} {b.device}")]
        if a.is_floating_point():
            ne = ~torch.isclose(a.detach(), b.detach(), rtol=F32_RTOL, atol=F32_ATOL, equal_nan=True)
        else:
            ne = a.detach() != b.detach()
        if not ne.any():
            return []
        d = (a.double() - b.double()).abs()[ne].nan_to_num(float("inf")).max().item()
        return [(path, f"{int(ne.sum())} of {a.numel()} elements differ, max abs diff {d}")]
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            return [(path, f"keys {list(a)} vs {list(b)}")]
        return [d for k in a for d in close_diffs(a[k], b[k], f"{path}[{k!r}]")]
    if isinstance(a, (list, tuple)) and type(a) is type(b) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in close_diffs(x, y, f"{path}[{i}]")]
    if isinstance(a, float) and isinstance(b, float):
        same = math.isclose(a, b, rel_tol=F32_RTOL, abs_tol=F32_ATOL) or (math.isnan(a) and math.isnan(b))
        return [] if same else [(path, f"{a!r} vs {b!r}")]
    nodes = (torch.Tensor, dict, list, tuple)
    if type(a) is type(b) and not isinstance(a, nodes) and a == b:
        return []
    return [(path, f"{a!r:.80} vs {b!r:.80}")]


def assert_close_tree(got, want, where: str) -> None:
    """Assert that ``got`` has no :func:`close_diffs` from ``want``, naming ``where`` in the message."""
    diffs = close_diffs(got, want)
    assert not diffs, f"{where}: {len(diffs)} differences, the first {diffs[:5]}"


def install_step_replay_spy(monkeypatch) -> list:
    """Check every G_step replay against its eager twin and return the compared replay indices of each graph."""
    from cutamp.optimization.loop.adam_loop import _StepBody
    from cutamp.optimization.loop.cuda_graphs import CapturedGraph

    orig, replays, of_graph = CapturedGraph.replay, [], weakref.WeakKeyDictionary()

    def spy(self):
        if self.name != "G_step":
            return orig(self)
        if self not in of_graph:  # the graph's first replay opens its list
            of_graph[self] = []
            replays.append(of_graph[self])
        mine = of_graph[self]
        k = len(mine)
        twin = twin_body(self.body)
        want = step_outputs(*_StepBody.__call__(twin), twin.params)
        orig(self)
        assert_close_tree(step_outputs(*self.outputs, self.body.params), want, f"G_step replay {k}")
        mine.append(k)

    monkeypatch.setattr(CapturedGraph, "replay", spy)
    return replays


def as_commanded(orders, incoming, commands):
    """Return :meth:`LocalLandingModel.stances`'s output for landings exactly where commanded."""
    from cutamp.stepping.landing_predictor import intended_pair

    after, final, before = [], [], incoming
    for order, u in zip(orders, commands):
        if not order:
            after.append(None)
        else:
            pairs = []
            for k, foot in enumerate(order):
                before = intended_pair(before, "LR".index(foot), u[:, k])
                pairs.append(before)
            after.append(torch.stack(pairs, 1))
        final.append(before)
    return after, final


#: The T2's planner model folder.
T2 = Path(__file__).resolve().parents[2] / "cutamp" / "robots" / "assets" / "t2_31dof"
#: The robot model builders' folder.
ROBOT_MODEL = Path(__file__).resolve().parents[2] / "builders" / "robot_model"
#: A booster_assets checkout, which holds the T2's meshes.
BOOSTER = Path(os.environ.get("BOOSTER_ASSETS", "~/booster_assets")).expanduser()
#: Skips unless booster_assets holds the T2's meshes.
needs_meshes = pytest.mark.skipif(not (BOOSTER / "robots/T2/T2_31dof_Revo2Hand/meshes").is_dir(),
                                  reason="needs booster_assets' T2 meshes")
#: GraspGenX's grasp counts per hand for a 50 mm block, as given, kept by the spheres and kept by the thumb.
BLOCK_GRASPS = {
    "left": {"given": 128, "spheres": 20, "thumb": 17},
    "right": {"given": 128, "spheres": 20, "thumb": 16},
}


def _robot_model_module(name: str):
    """Return a fresh import of ``builders/robot_model/{name}.py``."""
    spec = importlib.util.spec_from_file_location(name, ROBOT_MODEL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_module():
    """Return a fresh import of ``build_t2.py``, the T2 model's generator."""
    return _robot_model_module("build_t2")


def tools_module():
    """Return a fresh import of ``sphere_tools.py``."""
    return _robot_model_module("sphere_tools")


def robot_yaml() -> dict:
    """Return the T2's cuRobo robot file, ``t2_31dof.yml``."""
    import yaml

    return yaml.safe_load((T2 / "t2_31dof.yml").read_text())


def hand_spheres_cpu(side: str) -> torch.Tensor:
    """Return ``side``'s ``[n, 4]`` hand spheres in its tool frame at the open clamp, on the CPU."""
    import numpy as np
    import yaml

    build, tools, robot = build_module(), tools_module(), robot_yaml()
    spheres = yaml.safe_load((T2 / robot["robot_cfg"]["kinematics"]["collision_spheres"]).read_text())
    tool = np.linalg.inv(tools.link_pose(robot["cutamp"]["tool_frames"][side], build.LOCK_JOINTS))
    rows = []
    for name in build.HAND:
        link = f"{side}_{name}"
        pose = tool @ tools.link_pose(link, build.LOCK_JOINTS)
        rows += [[*(pose[:3, :3] @ s["center"] + pose[:3, 3]), s["radius"]]
                 for s in spheres["collision_spheres"][link]]
    return torch.tensor(rows, dtype=torch.float32)
