"""Shared pytest fixtures for cuTAMP tests (cuRobo single-MotionPlanner)."""

import dataclasses
import functools
import gc
import importlib.util
import math
import os
import struct
import sys
import weakref
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from cutamp.config import TAMPConfiguration
from cutamp.robots.t1 import REAL_LEGS

_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
#: Skips unless a GPU is visible; reads no CUDA state, so collection initializes none.
needs_cuda = pytest.mark.skipif(
    _cvd in ("", "-1") or (_cvd is None and not os.path.exists("/dev/nvidia0")),
    reason="Requires a CUDA device.",
)
#: Whether GraspGenX is installed: it installs on x86_64 only (pyproject.toml), and every picked object's grasps come
#: from it (``grasps.grasp_sets``). find_spec only finds the package, so its first-import hook never runs here.
HAS_GRASPGENX = importlib.util.find_spec("graspgenx") is not None
_NO_GRASPGENX = "Requires GraspGenX, which installs on x86_64 only: every picked object's grasps come from it."
#: Skips unless GraspGenX is installed. ``make_blocks_t1_world`` skips by itself: a mark can't skip a fixture.
needs_graspgenx = pytest.mark.skipif(not HAS_GRASPGENX, reason=_NO_GRASPGENX)


def link_kinematics(world):
    """A Kinematics of ``world``'s model whose tool frames are its support frame, then every massive link, for FK of
    links the planner does not track (cuRobo's FK returns tool frames only). cuRobo orders the joints by walking the
    tool frames; in its own link order they keep the model's. Built on a copy of the robot config, whose tool frames
    every later solver reads."""
    import copy
    from curobo.kinematics import Kinematics, KinematicsCfg
    from cutamp.robots.t1 import _check_joint_order, t1_curobo_cfg
    kp, support = world.kinematics.kinematics_config, world.model.support.link
    tools = [support] + [n for n, i in kp.link_name_to_idx_map.items() if kp.link_masses_com[i, 3] > 0 and n != support]
    cached = t1_curobo_cfg(world.model)["robot_cfg"]["kinematics"]
    before = list(cached["tool_frames"])
    cfg = copy.deepcopy(t1_curobo_cfg(world.model))  # from_robot_yaml_file writes tool_frames into the dict it is given
    kin = Kinematics(KinematicsCfg.from_robot_yaml_file(cfg, tool_frames=tools, device_cfg=world.kinematics.device_cfg),
                     compute_spheres=False)
    _check_joint_order(world.model, kin.joint_names)
    assert cached["tool_frames"] == before  # rewritten, later IK solvers and planners in the process find no solution
    return kin


#: blocks_t1's task plan: block3 in the left hand, block2 in the right, both picked before either is placed (the
#: plan the tests' hash-seed notes were measured on, PYTHONHASHSEED 0).
BLOCKS_T1_ACTIONS = (("LeftPick", "block3"), ("RightPick", "block2"), ("LeftPlace", "block3"), ("RightPlace", "block2"))


def skeleton_through(initial, goal, *actions):
    """The T1 task plan from ``initial`` to ``goal`` whose picks and places are ``actions`` in order, each an
    ``(operator name, object)`` pair, with the arm motions grounded before, between and after them. No steps, and no
    reach test: a test names the plan it wants."""
    from collections import deque

    from cutamp.domain.t1_domain import all_t1_operators
    from cutamp.task_planning.grounding import _Node, get_valid_ground_operators
    from cutamp.task_planning.step_task import _search_key

    def through_motions(node):
        """The nodes reached from ``node`` by arm motions alone that end in a pick, a place or the goal."""
        found, frontier, seen = [], deque([node]), {_search_key(node.state)}
        while frontier:
            at = frontier.popleft()
            for op in sorted(get_valid_ground_operators(at, all_t1_operators), key=lambda op: op.name):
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


def with_steps(skeleton, gaps, initial, goal):
    """``skeleton`` re-grounded with the steps of ``gaps`` (pick or place index -> the feet that step, in order, as ``LRL``) ahead of
    the approaches to those picks and places: how a test builds a plan with chosen foot orders."""
    from cutamp.domain.t1_domain import all_t1_operators, all_t1_step_operators
    from cutamp.task_planning.grounding import _Node, get_valid_ground_operators

    actions = [i for i, op in enumerate(skeleton) if op.operator.metadata.action_type in ("pick", "place")]
    prefixes = {}
    for gap, order in gaps.items():
        if not 0 <= gap < len(actions) or not order or set(order) - set(STEP_OF):
            raise ValueError(f"Invalid step gap {gap}: {order!r}; expected a manipulation index and feet L, R")
        approach = actions[gap] - 1
        meta = skeleton[approach].operator.metadata if approach >= 0 else None
        if meta is None or not meta.is_motion or meta.action_type is not None:
            raise ValueError(f"Manipulation {gap} must follow an approach")
        prefixes[approach] = tuple(STEP_OF[foot] for foot in order)

    operators = {op.name: op for op in (*all_t1_operators, *all_t1_step_operators)}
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


def make_blocks_t1_world():
    """Build the standard blocks_t1 TAMPWorld used by GPU integration tests, on ``REAL_LEGS``, starting at its home,
    with the GraspGenX grasps the planner would request at the default particle count (the first build in a process
    loads the model, which then stays). Without GraspGenX it skips the calling test, or every test of the calling
    fixture."""
    if not HAS_GRASPGENX:
        pytest.skip(_NO_GRASPGENX)
    from curobo.types import DeviceCfg

    from cutamp.config import TAMPConfiguration
    from cutamp.problem.tamp_world import TAMPWorld
    from cutamp.problem.utils import get_env_dir, load_env
    from cutamp.robots import load_container
    from cutamp.robots.model import load_sweep_volume
    from cutamp.sampling.grasps import grasp_sets
    dc = DeviceCfg()
    env = load_env(os.path.join(get_env_dir(), "blocks_t1.yml"))
    robot = load_container(REAL_LEGS, dc)
    q_init = torch.as_tensor(REAL_LEGS.home, dtype=torch.float32, device=dc.device)
    sets = grasp_sets(env.movables, dc.device, max_grasps=TAMPConfiguration().num_particles,
                      sweep_volume=load_sweep_volume(REAL_LEGS.sweep_volume["left"]))
    grasps = {(name, arm): s for name, s in sets.items() for arm in ("left", "right")}  # the hands share one gripper
    return TAMPWorld(env=env, device_cfg=dc, robot=robot, q_init=q_init, grasps=grasps)


@pytest.fixture(autouse=True)
def _free_cuda_between_tests():
    """Release GPU memory after heavy tests. Integration tests build full
    TAMPWorld stacks (several GiB each); without reclaiming between tests,
    two heavy tests in one process OOM a 24 GiB card. Gated on reserved
    memory, and on the test having grown it, so the light tests skip the
    gc.collect() tax, also while a module's world is alive (376 teardowns
    took 133 s when only the level was read, 2026-12-01). A
    failed test's exception, which pytest keeps in ``sys.last_*``, is
    dropped first: its traceback holds the test's locals."""
    cuda = torch.cuda.is_available()
    before = torch.cuda.memory_reserved() if cuda else 0
    yield
    # A worker keeps its cuRobo fallback planner between plans (step_preview.run_planners). A test's is not carried
    # into the next test: kept, its memory would hold every later test over the gate below, and each would pay the
    # collection (733 teardowns took 247 s, 2026-12-01).
    preview = sys.modules.get("cutamp.motion.step_preview")
    if preview is not None:
        getattr(preview._PLANNERS, "cache", {}).clear()
    if cuda and torch.cuda.memory_reserved() > max(before, 1 << 30):
        sys.last_type = sys.last_value = sys.last_traceback = None
        gc.collect()
        torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def _real_world_slot():
    """Holds ``real_world``'s world, so teardown can free it: ``real_world`` is torn down first, and with it pytest's
    own reference to the world."""
    slot = [make_blocks_t1_world()]
    yield slot
    slot.clear()
    sys.last_type = sys.last_value = sys.last_traceback = None  # a failed test's traceback holds its locals
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def real_world(_real_world_slot):
    """The blocks_t1 world on the real-leg model. A module using it must not build a second world (two OOM a 24 GiB
    card)."""
    return _real_world_slot[0]


def landing_predictor(bundle=REAL_LEGS.step.bundle):
    """The trained landing predictor of the step model ``bundle``, the one the planner loads (a model's
    ``step.bundle``; by default the T1's, ``REAL_LEGS.step.bundle``), loaded once per process and bundle."""
    return _loaded_predictor(Path(bundle))


@functools.cache
def _loaded_predictor(bundle: Path):
    from cutamp.stepping.landing_predictor import LandingPredictor
    return LandingPredictor(bundle)


def zero_step_plan(world, num_particles: int = 64, actions=BLOCKS_T1_ACTIONS, seed: int = 0, **config):
    """The planner's plan without steps on ``world``, as ``optimize_plan`` builds it: a ``PlanOptimization`` on the
    task plan through ``actions`` (:func:`skeleton_through`), standing where the robot stands, its starting particles
    drawn after ``torch.manual_seed(seed)``, on a ``TAMPConfiguration`` of ``num_particles`` and ``config``, with the
    world's robot's own landing predictor."""
    from cutamp.optimization.objective.judging import CostReducer
    from cutamp.scripts.utils import default_constraint_to_mult
    from cutamp.optimization.loop.plan_optimization import start_optimization
    from cutamp.task_planning.plan_search import RankedPlan

    initial, goal = world.initial_state, world.goal_state
    skeleton = with_steps(skeleton_through(initial, goal, *actions), {}, initial, goal)
    proposal = RankedPlan(skeleton, ("none",) * len(actions), 0.0)
    cfg = TAMPConfiguration(num_particles=num_particles, **config)
    torch.manual_seed(seed)
    return start_optimization(proposal, world, cfg, landing_predictor(world.model.step.bundle), None,
                      default_checker(), reducer=CostReducer(default_constraint_to_mult.copy()))


@pytest.fixture(scope="module")
def real_plan(real_world):
    """``[skeleton, particles]``: blocks_t1's task plan (``BLOCKS_T1_ACTIONS``) without steps and the starting
    particles of its 64-particle plan on ``real_world`` (:func:`zero_step_plan`), without the grasp indices. Read-only:
    tests run on ``clone_particles(particles)``. A list, so teardown can free the particles while pytest still holds
    the yielded object; ``real_world``'s slot then empties the cache."""
    plan = zero_step_plan(real_world)
    held = [plan.arm_skeleton, {k: v for k, v in plan.particles.items() if not k.endswith("_idx")}]
    del plan  # the list holds the only references
    yield held
    held.clear()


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


def standing_skeleton(monkeypatch, *actions):
    """In place of the plan search's plans, propose one plan that takes no step: the world's task plan whose picks and
    places are ``actions`` (:func:`skeleton_through`), with no chosen landings. Filtering the plan search for such a
    plan walks every stepped schedule its reach evidence ranks ahead first: on blocks_t1's floor it was still in
    ``LandingOptions.edges`` after 11 minutes (2026-11-21)."""
    from cutamp.task_planning import plan_search as search_module

    def propose(options, world, operators, incoming, **kwargs):
        initial, goal = world.initial_state, world.goal_state
        skeleton = with_steps(skeleton_through(initial, goal, *actions), {}, initial, goal)
        yield search_module.RankedPlan(skeleton, ("none",) * len(actions), 0.0)

    monkeypatch.setattr(search_module, "plan_search", propose)


def first_schedules(monkeypatch, count):
    """Pass on only the first ``count`` plans of the plan search (after any earlier :func:`only_schedule`)."""
    from itertools import islice

    from cutamp.task_planning import plan_search as search_module

    skeletons = search_module.plan_search
    monkeypatch.setattr(search_module, "plan_search", lambda *a, **kw: islice(skeletons(*a, **kw), count))


def clone_particles(particles: dict) -> dict:
    """Fresh leaf copies of ``particles``, each keeping its ``requires_grad``."""
    return {k: v.detach().clone().requires_grad_(v.requires_grad) for k, v in particles.items()}


def world_stances(world, n: int) -> torch.Tensor:
    """``[n, 2, 3]``: the stance the world's robot stands on (left then right sole as x, y, yaw), once per row."""
    s = world.stance_soles
    return torch.cat((s[:, :2, 3], torch.atan2(s[:, 1, 0], s[:, 0, 0]).unsqueeze(-1)), -1).expand(n, -1, -1)


def balanced(world, q) -> torch.Tensor:
    """``[N]`` bool: each posture of ``q`` ``[N, dof]`` has its CoM inside the functional stability region of the
    world's stance, by the planner's own balance constraint and its tolerance."""
    from cutamp.optimization.objective.balance import COM_TOL, compute_com_polygon_penalties
    return compute_com_polygon_penalties(world, {"q": q}, {"q": world_stances(world, len(q))})["q"] <= COM_TOL


def ik_check(world, q, world_from_ee, arms, movables, tol):
    """``(ok, safe, hand_err)``, each ``[N]``, from one FK of ``q`` ``[N, dof]``, with rows in ``arms``' dep-major
    blocks (``gn_project_balanced``'s layout). ``safe``: the conf stands balanced (:func:`balanced`, both soles on the stance within ``tol``), clear of the scene, of ``movables`` ``[N, M, 4]`` and of
    itself. ``ok``: safe, with the hand on ``world_from_ee`` within ``tol``. The GN tests' IK oracle."""
    from curobo.types import Pose

    from cutamp.optimization.objective.balance import _fk_state
    from cutamp.utils.common import curobo_pose_error
    from cutamp.optimization.ik.projection import _row_layout, _row_tool_pose, collision_penetration

    arms = (arms,) if isinstance(arms, str) else tuple(arms)
    _, is_left = _row_layout(world.model, arms, q.shape[0], q.shape[1], q.device, q.dtype)
    state = _fk_state(world, q)
    pos, quat = _row_tool_pose(state, world.tool_frame_for_arm("left"), world.tool_frame_for_arm("right"), is_left)
    pos_err, rot_err = curobo_pose_error(
        Pose(position=pos.contiguous(), quaternion=quat.contiguous()).get_matrix(), world_from_ee,
    )
    safe = (balanced(world, q)
            & soles_on_stance(world, state, tol.sole_pos, tol.sole_rot)
            & (collision_penetration(world, state.robot_spheres, movables) <= 0))
    return safe & (pos_err <= tol.pos) & (rot_err <= tol.rot), safe, pos_err + rot_err


def fixed_stances(world, particles: dict) -> dict:
    """``CostFunction``'s ``achieved_stances`` for feet that never move: the world's stance, both soles' (x, y, yaw)
    ``[N, 2, 3]``, under every key of ``particles``."""
    import torch

    soles = world.stance_soles
    yaw = torch.atan2(soles[..., 1, 0], soles[..., 0, 0])
    xyyaw = torch.cat((soles[..., :2, 3], yaw.unsqueeze(-1)), -1).reshape(2, 3)
    return {k: xyyaw.expand(v.shape[0], 2, 3) for k, v in particles.items()}


def default_checker():
    """The ``ConstraintChecker`` on the default tolerances, as ``run_cutamp.py`` builds it."""
    from cutamp.optimization.objective.judging import ConstraintChecker
    from cutamp.scripts.utils import default_constraint_to_tol
    return ConstraintChecker(default_constraint_to_tol.copy())


def make_optimizer(config):
    """The Adam loop on the default multipliers and tolerances, as ``run_cutamp.py`` sets them: call it with
    ``(plan, timer, visualizer)``."""
    from cutamp.optimization.loop.adam_loop import run_adam_loop
    from cutamp.optimization.objective.judging import CostReducer
    from cutamp.scripts.utils import default_constraint_to_mult
    reducer, checker = CostReducer(default_constraint_to_mult.copy()), default_checker()
    return lambda plan, timer, visualizer: run_adam_loop(plan, config, reducer, checker, timer, visualizer)


def run_optimizer(plan, config, optimizer=None, visualizer=None, timer=None) -> tuple:
    """``(opt_metrics, timer)`` of one Adam loop on ``plan`` (a ``PlanOptimization``)."""
    from cutamp.utils.timer import TorchTimer
    from cutamp.utils.visualizer import Visualizer
    timer = timer or TorchTimer()
    opt_metrics, _ = (optimizer or make_optimizer(config))(plan, timer, visualizer or Visualizer(None))
    return opt_metrics, timer


class SpyVis:
    """Duck-typed visualizer, so the Adam loop runs its vis block: records each ``opt_*`` time step and each
    logged loss. Not a ``Visualizer`` subclass: visualizer.py imports rerun and cuRobo at module level, and
    collection must not."""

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
    """``body`` on fresh clones of its particles, sharing its FK sites. A site's backward overwrites its
    ``grad_out``, which a ``.grad`` may hold: run the twin before ``body``'s own step, and clone its outputs
    (:func:`step_outputs`) before the next FK call."""
    clones = clone_particles(body.particles)
    clone_of = {id(body.particles[name]): clone for name, clone in clones.items()}
    return dataclasses.replace(
        body, particles=clones, params=[clone_of[id(p)] for p in body.params],
        grad_masks={id(clone_of[i]): m for i, m in body.grad_masks.items()},
    )


def step_outputs(packed, vis, params) -> dict:
    """Clones of one step's ``packed``, vis outputs and params' ``.grad``, which the next FK call or graph
    replay overwrites."""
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


_INT_VIEW = {torch.float32: torch.int32, torch.float64: torch.int64, torch.float16: torch.int16,
             torch.bfloat16: torch.int16, torch.bool: torch.uint8}


#: torch.testing.assert_close's float32 tolerances: what ``close`` comparisons allow. The plan's Adam step is not bit
#: for bit repeatable even eagerly: cuRobo's kinematics backward sums with shared-memory atomicAdd
#: (kinematics_backward_kernel.cuh:180-215), one posture gradient element off by 7.5e-9 on 2026-11-25. The graph and
#: lockstep tests compare at these (the user's ruling, 2026-11-25).
F32_RTOL, F32_ATOL = 1.3e-6, 1e-5


def bitwise_diffs(a, b, raw: bool = True, path: str = "", close: bool = False) -> list:
    """Every difference between ``a`` and ``b`` through dicts, lists and tuples, as ``(path, detail)`` pairs.
    ``raw`` compares tensor bits and float bytes (NaN equals the same NaN, -0.0 differs); else ``torch.equal``.
    ``close`` compares floating values at ``F32_RTOL`` and ``F32_ATOL`` instead (NaN equals NaN); the rest stay exact."""
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        # First: != promotes dtypes and broadcasts shapes, so f32 could pass against f64 and [1] against [N].
        if (a.dtype, a.shape, a.device) != (b.dtype, b.shape, b.device):
            return [(path, f"{a.dtype} {tuple(a.shape)} {a.device} vs {b.dtype} {tuple(b.shape)} {b.device}")]
        if close and a.is_floating_point():
            ne = ~torch.isclose(a.detach(), b.detach(), rtol=F32_RTOL, atol=F32_ATOL, equal_nan=True)
        elif raw:
            dt = _INT_VIEW.get(a.dtype, a.dtype)
            ne = a.detach().contiguous().view(dt) != b.detach().contiguous().view(dt)
        else:
            ne = a.detach() != b.detach()
        if not ne.any():
            return []
        d = (a.double() - b.double()).abs()[ne].nan_to_num(float("inf")).max().item()
        return [(path, f"{int(ne.sum())} of {a.numel()} elements differ, max abs diff {d}")]
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            return [(path, f"keys {list(a)} vs {list(b)}")]
        return [d for k in a for d in bitwise_diffs(a[k], b[k], raw, f"{path}[{k!r}]", close)]
    if isinstance(a, (list, tuple)) and type(a) is type(b) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in bitwise_diffs(x, y, raw, f"{path}[{i}]", close)]
    if close and isinstance(a, float) and isinstance(b, float):
        same = math.isclose(a, b, rel_tol=F32_RTOL, abs_tol=F32_ATOL) or (math.isnan(a) and math.isnan(b))
        return [] if same else [(path, f"{a!r} vs {b!r}")]
    if raw and isinstance(a, float) and isinstance(b, float):
        return [] if struct.pack("<d", a) == struct.pack("<d", b) else [(path, f"{a!r} vs {b!r}")]
    nodes = (torch.Tensor, dict, list, tuple)
    if type(a) is type(b) and not isinstance(a, nodes) and a == b:
        return []
    return [(path, f"{a!r:.80} vs {b!r:.80}")]


def assert_bitwise(got, want, where: str, raw: bool = False, close: bool = False) -> None:
    """``got`` has no :func:`bitwise_diffs` from ``want``; the message names ``where`` and the first differences."""
    diffs = bitwise_diffs(got, want, raw, close=close)
    assert not diffs, f"{where}: {len(diffs)} differences, the first {diffs[:5]}"


@contextmanager
def sync_debug_error():
    """Raise on every synchronizing CUDA call in the block; it misses driver-API waits (:func:`cupti_sync_events`)."""
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(0)


def install_step_replay_spy(monkeypatch) -> list:
    """Check every G_step replay against its eager twin, at float32 tolerance (``F32_RTOL``, ``F32_ATOL``) (:func:`twin_body`), run first. Returns one
    list of compared replay indices per G_step graph, in capture order. Holds graphs weakly, so a release
    still frees them."""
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
        assert_bitwise(step_outputs(*self.outputs, self.body.params), want, f"G_step replay {k}", close=True)
        mine.append(k)

    monkeypatch.setattr(CapturedGraph, "replay", spy)
    return replays


def cupti_sync_events() -> dict:
    """``profile`` kwargs enabling CUPTI sync events, which also catch driver-API waits (cuRobo launches FK
    through cuda.core); ``{}`` where this torch lacks the private config."""
    try:
        return {"experimental_config": torch._C._profiler._ExperimentalConfig(enable_cuda_sync_events=True)}
    except (AttributeError, TypeError):
        return {}


def soles_on_stance(world, state, pos_tol: float, rot_tol: float) -> torch.Tensor:
    """:func:`ik_check`'s sole test. ``[N]`` bool: both soles' pose errors against the stance
    (``world.stance_soles``, the checker's metric) within ``pos_tol`` and ``rot_tol`` as the checker accepts them
    (:func:`~cutamp.optimization.objective.balance.soles_planted`), on an FK ``state`` of ``world.kinematics`` or one
    of its sites. A conf whose soles left the stance passes a
    CoM check on a support polygon it no longer stands on."""
    from cutamp.optimization.objective.balance import soles_planted
    from cutamp.utils.common import curobo_pose_error

    soles = torch.stack([state.tool_poses.get_link_pose(frame, make_contiguous=True).get_matrix()
                         for frame in world.model.sole_frames], dim=1)  # [N, 2, 4, 4]
    sole_pos, sole_rot = curobo_pose_error(soles, world.stance_soles)
    return soles_planted(sole_pos, sole_rot, pos_tol, rot_tol).all(-1)


def as_commanded(orders, incoming, commands):
    """:meth:`StandIn.stances`'s return shape for landings exactly where commanded: each step's pair is the intended
    pair of its command on the pair before it, through the steps and the gaps."""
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
