"""Each pick and place as an approach, a straight insert and a leave along the grasp's axis: the pre and
post hand targets, the FK line check, the active hand's criteria row and the held block's gap to the floor the lift
starts from. blocks_t1's segments end to end are test_motion_anchor's plan audit."""

import math

import pytest
import torch

from cutamp.tests.conftest import needs_cuda


def _hand(x_axis, y_axis, position) -> torch.Tensor:
    """``[4, 4]``: a hand pose whose +x (the approach) is ``x_axis`` and +y is ``y_axis``, at ``position``."""
    x, y = torch.tensor(x_axis, dtype=torch.float32), torch.tensor(y_axis, dtype=torch.float32)
    pose = torch.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2] = x, y, torch.linalg.cross(x, y)
    pose[:3, 3] = torch.tensor(position, dtype=torch.float32)
    return pose


def _moved(pose: torch.Tensor, offset) -> torch.Tensor:
    """``pose`` translated by the world-frame ``offset``, its rotation kept."""
    out = pose.clone()
    out[:3, 3] += torch.tensor(offset, dtype=torch.float32)
    return out


def test_approach_targets():
    from cutamp.motion.approach import VERTICAL_CONE, approach_targets, is_vertical

    # Top-down, the hand's +x straight down: the pick comes in from 5 cm straight above and leaves the same way.
    top = _hand((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (0.40, 0.10, 0.55))
    assert is_vertical(top)
    pre, post = approach_targets(top, "pick")
    torch.testing.assert_close(pre, _moved(top, (0.0, 0.0, 0.05)))
    assert torch.equal(post, pre)
    # Horizontal, the hand's +x forward: the pick inserts from 5 cm back along x and lifts 5 cm.
    side = _hand((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.40, 0.10, 0.55))
    assert not is_vertical(side)
    pre, post = approach_targets(side, "pick")
    torch.testing.assert_close(pre, _moved(side, (-0.05, 0.0, 0.0)))
    torch.testing.assert_close(post, _moved(side, (0.0, 0.0, 0.05)))
    # The place comes in from 5 cm above and backs out 5 cm along the hand's x.
    pre, post = approach_targets(side, "place")
    torch.testing.assert_close(pre, _moved(side, (0.0, 0.0, 0.05)))
    torch.testing.assert_close(post, _moved(side, (-0.05, 0.0, 0.0)))
    # The cone: within VERTICAL_CONE of straight down is vertical.
    for tilt, vertical in ((VERTICAL_CONE - 0.02, True), (VERTICAL_CONE + 0.02, False)):
        x = (math.sin(tilt), 0.0, -math.cos(tilt))
        assert is_vertical(_hand(x, (0.0, 1.0, 0.0), (0.4, 0.1, 0.55))) is vertical, tilt


def test_line_directions():
    # The straight segments of the default targets: None is the goal hand's own +x. A top-down pick and place run
    # along the hand both ways; a side pick lifts straight up and a side place comes straight down.
    from cutamp.motion.approach import line_directions

    top = _hand((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (0.40, 0.10, 0.55))
    side = _hand((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.40, 0.10, 0.55))
    assert line_directions(top, "pick") == (None, None) and line_directions(top, "place") == (None, None)
    insert, leave = line_directions(side, "pick")
    assert insert is None and torch.equal(leave, torch.tensor([0.0, 0.0, 1.0]))
    insert, leave = line_directions(side, "place")
    assert leave is None and torch.equal(insert, torch.tensor([0.0, 0.0, -1.0]))
    with pytest.raises(ValueError):
        line_directions(side, "push")


def _ceiling(z):
    """A made-up scene: everything above ``z`` is solid, and a sphere's depth is how far its top is above ``z``."""
    return lambda s: torch.relu(s[..., 2] + s[..., 3] - z).sum(-1)


def test_clear_shift():
    from cutamp.motion.approach import SHIFT_STEPS, clear_shift

    balls = torch.tensor([[0.0, 0.0, 0.50, 0.02], [0.1, 0.0, 0.47, 0.02]])
    # Clear with the margin to spare: no move.
    assert torch.equal(clear_shift(_ceiling(0.60), balls, 0.005), torch.zeros(3))
    # The first ball's top is 20 mm inside: both move straight down together until it is 5 mm clear.
    shift = clear_shift(_ceiling(0.50), balls, 0.005)
    torch.testing.assert_close(shift, torch.tensor([0.0, 0.0, -0.025]), atol=1e-6, rtol=0)
    # In contact everywhere with no gradient: None.
    assert clear_shift(lambda s: s[..., 3].sum(-1) * 0 + 1.0, balls, 0.005) is None
    # A gradient that never gets clear: None after SHIFT_STEPS shifts, SHIFT_STEPS + 1 queries.
    calls = []

    def never(s):
        calls.append(1)
        return (s[..., 2] * 0 + 1.0).sum(-1) + 1e-3 * s[..., 0].sum(-1)

    assert clear_shift(never, balls, 0.005) is None and len(calls) == SHIFT_STEPS + 1


@needs_cuda
def test_clear_shift_does_not_stall_on_float32_rounding():
    """On cuRobo's own distance, a shift can leave the deepest sphere one float32 rounding step inside (about a
    nanometre), and a further shift that small does not move a coordinate a metre from the origin. Clusters of small
    spheres pushed up into the underside of shelf_t1's upper board (z = 0.98 m), with straight down free: every one
    is cleared, to the margin less the tolerance. No sphere's centre is pushed past the underside: one past the
    middle of the 20 mm board is nearer its top face, and the scene's gradient sends it up (a pose more than half
    through a thin obstacle is not this test's case)."""
    from pathlib import Path

    from curobo.types import DeviceCfg

    from cutamp.motion.approach import SHIFT_TOL, clear_shift
    from cutamp.problem.utils import get_env_dir, load_env
    from cutamp.utils.collision import WorldCollisionCost
    from cutamp.utils.common import get_world_cfg

    dc = DeviceCfg()
    env = load_env(str(Path(get_env_dir()) / "shelf_t1.yml"))
    scene = WorldCollisionCost(get_world_cfg(env, include_movables=False), dc)
    torch.manual_seed(0)
    tried = 0
    for _ in range(400):
        centre = torch.tensor([0.42, -0.2, 0.0]) + torch.rand(3) * torch.tensor([0.18, 0.4, 0.0])
        points = centre + 0.07 * (torch.rand(30, 3) - 0.5)
        radii = 0.005 + 0.005 * torch.rand(30, 1)
        top = (points[:, 2:] + radii).argmax()
        points[:, 2] += 0.98 - points[top, 2] - radii[top, 0] * torch.rand(1).item()  # the top sphere up to its radius in
        balls = dc.to_device(torch.cat([points, radii], 1))
        grown = balls.clone()
        grown[:, 3] += 0.005
        if not (scene(grown[:, None, None].contiguous()) > 0).any():
            continue
        tried += 1
        shift = clear_shift(scene, balls, 0.005)
        assert shift is not None, f"gave up on cluster {tried}"
        grown[:, :3] += shift
        assert float(scene(grown[:, None, None].contiguous()).max()) <= SHIFT_TOL
    assert tried > 300


def test_hand_meets_object():
    from cutamp.motion.approach import hand_meets_object

    hand = torch.tensor([[0.0, 0.0, 0.0, 0.01]])
    start = _hand((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0))
    end = _hand((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.1, 0.0, 0.0))
    assert hand_meets_object(hand, start, end, torch.tensor([[0.05, 0.015, 0.0, 0.01]]))      # 5 mm overlap mid-line
    assert not hand_meets_object(hand, start, end, torch.tensor([[0.05, 0.025, 0.0, 0.01]]))  # 5 mm clear


def test_check_line():
    # A straight 5 cm insert: a straight path passes; a 6 mm sideways bulge, a 2 mm backtrack and a stop 6 mm short
    # each raise, naming the frame; 4 mm, 0.5 mm and 4 mm pass.
    from cutamp.motion.motion_solver import check_line

    start, end = torch.tensor([0.40, 0.10, 0.60]), torch.tensor([0.40, 0.10, 0.55])
    line = end - start
    t = torch.linspace(0.0, 1.0, 41).unsqueeze(-1)
    straight = start + t * line
    check_line(straight, start, end)

    sideways = torch.tensor([1.0, 0.0, 0.0])
    check_line(straight + 0.004 * torch.sin(math.pi * t) * sideways, start, end)
    with pytest.raises(RuntimeError, match="6.0 mm .* frame 20 of 41"):
        check_line(straight + 0.006 * torch.sin(math.pi * t) * sideways, start, end)

    def back_by(metres):
        s = torch.cat([torch.linspace(0.0, 0.5, 21), torch.linspace(0.5 - metres / 0.05, 1.0, 20)]).unsqueeze(-1)
        return start + s * line

    check_line(back_by(0.0005), start, end)
    with pytest.raises(RuntimeError, match="2.0 mm .* frame 21 of 41"):
        check_line(back_by(0.002), start, end)

    check_line(start + t * line * (1 - 0.004 / 0.05), start, end)
    with pytest.raises(RuntimeError, match="6.0 mm .* frame 40 of 41"):
        check_line(start + t * line * (1 - 0.006 / 0.05), start, end)


@pytest.fixture(scope="module")
def planner(real_world):
    """``real_world``'s motion planner as solve_curobo builds it, built once."""
    from cutamp.motion.motion_solver import build_motion_planner
    from cutamp.tests.conftest import world_stances
    with build_motion_planner(real_world, initial_soles=world_stances(real_world, 1)[0]) as mp:
        yield mp


def _criteria_rows(planner) -> list:
    """``[(tool_frames, {field: [links, ...] tensor})]``: a copy of every tool-pose cost's stacked criteria in the
    planner's trajopt and IK rollouts, which ``planner.update_tool_pose_criteria`` writes."""
    rows = []
    for solver in (planner.trajopt_solver, planner.ik_solver):
        core = solver.core
        for rollout in [*core.get_all_rollout_instances(), *core.additional_metrics_rollouts.values()]:
            for cost in rollout.get_cost_component_by_name("tool_pose"):
                stack = cost._stacked_tool_pose_criteria
                rows.append((list(stack.tool_frames),
                             {name: getattr(stack, name).clone() for name in stack.tensor_field_names()}))
    return rows


def _row_is(rows, frame, criteria) -> bool:
    """Whether ``frame``'s row equals ``criteria`` in every stack of ``rows``, tensor by tensor."""
    return all(torch.equal(stack[name][frames.index(frame)], getattr(criteria, name))
               for frames, stack in rows for name in stack)


@needs_cuda
def test_line_motion_restores_the_row(planner):
    # Inside _line_motion the active hand's row is the line; the other hand's and the soles' rows never change. After
    # a normal exit, and after an exception inside the block, the hand's row is t1's terminal-only hand tracking again.
    from curobo.types import ToolPoseCriteria
    from cutamp.motion.motion_solver import _line_motion

    default = ToolPoseCriteria.track_position_and_orientation(non_terminal_scale=0.0, device_cfg=planner.device_cfg)
    hand = "left_base_link"
    before = _criteria_rows(planner)
    assert before and _row_is(before, hand, default)

    def others_unchanged(rows):
        return all(torch.equal(stack[name][i], old[name][i])
                   for (frames, stack), (_, old) in zip(rows, before)
                   for i, frame in enumerate(frames) if frame != hand for name in stack)

    with _line_motion(planner, "left", frame=hand):
        inside = _criteria_rows(planner)
        assert not _row_is(inside, hand, default) and others_unchanged(inside)
        assert _row_is(inside, hand, ToolPoseCriteria.linear_motion(axis="x", device_cfg=planner.device_cfg))
    assert _row_is(_criteria_rows(planner), hand, default)

    with pytest.raises(ValueError, match="inside the block"):
        with _line_motion(planner, "left", torch.tensor([0.0, 0.0, 1.0]), frame=hand):
            inside = _criteria_rows(planner)
            assert not _row_is(inside, hand, default) and others_unchanged(inside)
            raise ValueError("inside the block")
    after = _criteria_rows(planner)
    assert _row_is(after, hand, default) and others_unchanged(after)


@needs_cuda
def test_attached_block_clears_the_floor(real_world, real_plan, planner):
    # blocks_t1 on the floor (h 0.0): with the first pick's block attached at its grasp conf, where the lift starts,
    # the RRT's feasibility check (on the planner's spheres) passes. The same spheres moved just into the floor fail
    # it, so the RRT that seeds the graph-seeded attempts sees the held block and the floor.
    import cutamp.motion.motion_solver as ms
    from curobo.types import JointState
    from cutamp.tests.test_real_legs_gn import _first_pick

    skeleton, _ = real_plan
    obj = next(op for op in skeleton if op.operator.metadata.action_type == "pick").values[0]
    arm, _, q = _first_pick(real_world, real_plan)
    q = q[:1].clone()
    js = JointState.from_position(q, joint_names=list(planner.kinematics.joint_names))
    kp = planner.attachment_manager.kinematics_params
    idx = kp.get_sphere_index_from_link_name(ms._ATTACH_LINK_FOR_ARM[arm])

    def empty_hands():  # the module shares the planner: no stale attachment, the block back in the scene
        for link in ms._ATTACH_LINK_FOR_ARM.values():
            planner.attachment_manager.detach(link_name=link)
        planner.scene_collision_checker.enable_obstacle(name=obj, enable=True)

    empty_hands()
    try:
        ms._attach_object(planner, obj, js, arm, frame=real_world.tool_frame_for_arm(arm))
        idx = idx[kp.link_spheres[0, idx, 3] > 0]
        spheres = planner.kinematics.compute_kinematics(js).robot_spheres.view(-1, 4)[idx]
        lowest = float((spheres[:, 2] - spheres[:, 3]).min())  # the floor's top is z = 0
        feasible = planner.graph_planner.resources.check_samples_feasibility
        assert bool(feasible(q)), f"held block's lowest sphere at {lowest} m"
        # Into the floor by 1 mm: the attach link is the tool frame's identity child, so the shift is link-local.
        world_from_link = planner.kinematics.compute_kinematics(js).tool_poses.get_link_pose(real_world.tool_frame_for_arm(arm))
        down = world_from_link.get_matrix()[0, :3, :3].T @ torch.tensor([0.0, 0.0, -(lowest + 0.001)],
                                                                         device=q.device)
        kp.link_spheres[0, idx, :3] += down
        assert not bool(feasible(q))
    finally:
        empty_hands()


def _sole_rows(world, planner) -> list:
    """``planner``'s sole rows: ``_criteria_rows`` cut to ``world``'s sole frames, in their order."""
    return [{name: x[[frames.index(f) for f in world.model.sole_frames]] for name, x in stack.items()}
            for frames, stack in _criteria_rows(planner)]


@needs_cuda
def test_the_fallback_holds_the_soles_before_a_step_as_after_one(real_world):
    # The motion stage's cuRobo fallback holds both soles on the stance by a pose cost at every waypoint. On the stance
    # a plan starts on, before any step, it holds them as firmly as on a stance a step reaches holding nothing (a
    # step's last segment configures it, step_segments -> configure_stance): the two fallbacks' sole rows are equal,
    # tensor by tensor. Before a step they were the planner factory's scale 1, after it 8.
    from types import SimpleNamespace

    from cutamp.motion.step_preview import PredictedSteppedMotion
    from cutamp.tests.conftest import landing_predictor
    motion = PredictedSteppedMotion([], {}, {}, SimpleNamespace(predictor=landing_predictor()), real_world, None, {})
    motion.get_planner()
    before = _sole_rows(real_world, motion.fallback_planner({}, {}))
    head = torch.zeros(1, len(motion.adapter.names), device=real_world.device)  # the controller's state: head at 0
    motion.last_state = SimpleNamespace(tensors=(None,) * 4 + (head,))
    motion.configure_stance({})
    after = _sole_rows(real_world, motion.fallback_planner({}, {}))
    assert before and len(before) == len(after)
    for old, new in zip(before, after):
        assert old.keys() == new.keys() and all(torch.equal(old[name], new[name]) for name in old), (old, new)


def _preview(world, planners):
    """A stepped motion attempt on ``world``'s start with its own collision kinematics (``get_planner``), sharing the
    fallback cache ``planners`` as check_arm_motion's tries do."""
    from types import SimpleNamespace

    from cutamp.motion.step_preview import PredictedSteppedMotion
    from cutamp.tests.conftest import landing_predictor
    motion = PredictedSteppedMotion([], {}, {}, SimpleNamespace(predictor=landing_predictor()), world, None,
                                    planners=planners)
    motion.get_planner()
    return motion


def _reach_goals(world, plan):
    """``(obj, arm, start, goals)``: the first pick's block and arm, home, and two plan_cspace calls toward two of its
    accepted confs, one by trajopt alone and one seeded by the RRT, one attempt each."""
    from curobo.types import JointState
    from cutamp.tests.test_real_legs_gn import _first_pick
    skeleton, _ = plan
    obj = next(op for op in skeleton if op.operator.metadata.action_type == "pick").values[0]
    arm, _, q = _first_pick(world, plan)
    home = torch.tensor(world.model.home, device=world.device)
    start = JointState.from_position(home[None], joint_names=list(world.model.joint_names))
    return obj, arm, start, [(q[0], dict(max_attempts=1)), (q[1], dict(max_attempts=1, enable_graph_attempt=0))]


def _plans(planner, obj, start, goals):
    """What ``planner`` plans for each goal in turn from ``start``, ``obj`` out of its scene as for a pick
    (_plan_arm_to_conf): plan_cspace's success, its optimized trajectory and its interpolated plan, copied."""
    from curobo.types import JointState
    from cutamp.motion.motion_solver import _disabled_world_obstacle
    out = []
    with _disabled_world_obstacle(planner, obj), torch.enable_grad():
        for q, kwargs in goals:
            r = planner.plan_cspace(JointState.from_position(q.reshape(1, -1), joint_names=list(start.joint_names)),
                                    start, **kwargs)
            out.append([None if x is None else x.clone() for x in
                        (r.success, r.solution, getattr(r.interpolated_trajectory, "position", None))])
    return out


def _assert_same_plans(got, expected):
    for i, (a, b) in enumerate(zip(got, expected, strict=True)):
        for x, y in zip(a, b, strict=True):
            assert (x is None) == (y is None), f"solve {i}"
            if x is not None:
                torch.testing.assert_close(x, y, rtol=0, atol=0, msg=lambda m: f"solve {i}: {m}")


def _scene(world):
    return {o.name: world.get_object_pose(o) for o in world.movables}


@needs_cuda
def test_a_reused_fallback_sees_the_next_tries_scene_and_held_object(real_world, real_plan):
    # The first try holds the block it picks; the second holds nothing and has that block where the hand is at home.
    # The reused planner collides with the block where it now is, and its hand carries no block.
    from curobo.types import JointState
    from cutamp.motion import motion_solver as ms
    from cutamp.optimization.objective.balance import hand_poses
    from cutamp.tests.test_real_legs_gn import _first_pick

    obj, arm, start, _ = _reach_goals(real_world, real_plan)
    _, _, q = _first_pick(real_world, real_plan)
    home = start.position
    planners = {}
    first = _preview(real_world, planners)
    ms._attach_object(first, obj, JointState.from_position(q[:1].clone(), joint_names=list(start.joint_names)), arm,
                      frame=real_world.tool_frame_for_arm(arm))
    used = first.fallback_planner(_scene(real_world), {arm: (obj, None)})
    kp = used.attachment_manager.kinematics_params
    slots = kp.get_sphere_index_from_link_name(ms._ATTACH_LINK_FOR_ARM[arm])
    feasible = used.graph_planner.resources.check_samples_feasibility
    assert bool((kp.link_spheres[0, slots, 3] > 0).any())  # the hand carries the block

    second = _preview(real_world, planners)
    scene = _scene(real_world)
    scene[obj] = scene[obj].clone()
    scene[obj][..., :3, 3] = hand_poses(real_world, home, arm)[0, :3, 3]
    again = second.fallback_planner(scene, {})
    assert again is used
    torch.testing.assert_close(kp.link_spheres, second.attachment_manager.kinematics_params.link_spheres,
                               rtol=0, atol=0)
    assert not bool((kp.link_spheres[0, slots, 3] > 0).any())
    assert not bool(feasible(home))
    second.fallback_planner(_scene(real_world), {})  # the block back where it started: home is free again
    assert bool(feasible(home))


@needs_cuda
def test_a_fallback_that_failed_inside_curobo_is_built_again(real_world, real_plan, monkeypatch):
    # A try that dies inside cuRobo's plan_cspace (a capture error, an out-of-memory warm-up, a launch error) may leave
    # its graphs and buffers half made, so the next try builds a fresh planner, and a preview that already holds the
    # old one lets go of it too. cuRobo's planner sits in reference cycles, so the old one is collected, and its GPU
    # memory released, before the new one is built: after an out-of-memory error both would not fit. cuTAMP's own
    # rejections, raised after plan_cspace returns (here the balance gate's), keep the shared one.
    import weakref

    from cutamp.motion import motion_solver as ms

    obj, _, start, goals = _reach_goals(real_world, real_plan)
    planners = {}
    holder = _preview(real_world, planners)
    used = holder.fallback_planner(_scene(real_world), {})
    with pytest.raises(RuntimeError, match="the gate rejects"):
        _plans(used, obj, start, goals[:1])
        raise ms._gate_error("zmp", "the gate rejects the first try")
    assert _preview(real_world, planners).fallback_planner(_scene(real_world), {}) is used

    def launch_error(*args, **kwargs):
        raise RuntimeError("CUDA error: unspecified launch failure")

    used.trajopt_solver.solve_cspace = launch_error  # on the planner's own solver: nothing else keeps it
    with pytest.raises(RuntimeError, match="launch failure"):
        _plans(used, obj, start, goals[:1])
    dropped, build, alive = weakref.ref(used), ms.build_motion_planner, []
    del used

    def building(*args, **kwargs):
        alive.append(dropped() is not None)
        return build(*args, **kwargs)

    monkeypatch.setattr(ms, "build_motion_planner", building)
    again = holder.fallback_planner(_scene(real_world), {})
    assert alive == [False]  # gone when the new one is built
    assert planners["start"] is again


def _next_plans_world(world, change):
    """A world as the next plan's is: ``world`` with a scene of its own, ``change``d."""
    import copy

    other = copy.copy(world)
    other.env = copy.deepcopy(world.env)
    change(other.env)
    return other


def test_a_worker_keeps_its_fallback_cache_between_plans(monkeypatch):
    # check_arm_motion's cache is the worker thread's own, the same for every plan it checks, and each plan starts
    # with the scene marked not loaded, so its first try loads its own; another thread has its own cache.
    from threading import Thread, local

    from cutamp.motion import step_preview

    monkeypatch.setattr(step_preview, "_PLANNERS", local())
    cache = step_preview.run_planners()
    cache.update(start="planner", env="the last plan's scene")
    assert step_preview.run_planners() is cache and cache == {"start": "planner"}
    others = []
    thread = Thread(target=lambda: others.append(step_preview.run_planners()))
    thread.start()
    thread.join()
    assert others[0] is not cache and others[0] == {}


@needs_cuda
def test_a_fallback_kept_from_the_last_plan_is_loaded_with_this_plans_scene(real_world, real_plan):
    # The next plan's scene has a static where the last one's left the hand free at home: the kept planner is the
    # same one, and it collides there (cuRobo's own update_world loaded the scene into it).
    from cutamp.optimization.objective.balance import hand_poses

    _, arm, start, _ = _reach_goals(real_world, real_plan)
    home = start.position
    planners = {}
    used = _preview(real_world, planners).fallback_planner(_scene(real_world), {})
    feasible = used.graph_planner.resources.check_samples_feasibility
    assert bool(feasible(home))

    def block_the_hand(env):
        env.statics[0].pose[:3] = hand_poses(real_world, home, arm)[0, :3, 3].tolist()

    other = _next_plans_world(real_world, block_the_hand)
    again = _preview(other, planners).fallback_planner(_scene(other), {})
    assert again is used and not bool(feasible(home))
    back = _preview(real_world, planners).fallback_planner(_scene(real_world), {})
    assert back is used and bool(feasible(home))


@needs_cuda
@pytest.mark.slow
def test_a_kept_fallback_plans_what_a_fresh_one_plans(real_world, real_plan):
    # The planner is kept from the last plan, whose scene had its statics 3 cm lower and whose one try failed while
    # holding a block, with another block moved, the balance cost on another stance and a line motion open. Reset and
    # loaded with this plan's scene, it plans what a planner built for this plan plans, bit for bit, by trajopt alone
    # and seeded by the RRT. (Reused without the reset, its first solve skips the warm-up of the first CUDA-graph
    # capture of trajopt's iterations, three runs that move the optimizer's state, and the RRT goes on from its last
    # samples.)
    from curobo.types import JointState
    from cutamp.motion import motion_solver as ms
    from cutamp.tests.test_real_legs_gn import _first_pick

    obj, arm, start, goals = _reach_goals(real_world, real_plan)
    _, _, q = _first_pick(real_world, real_plan)

    def lower(env):
        for static in env.statics:
            static.pose[2] -= 0.03

    last = _next_plans_world(real_world, lower)
    planners = {}
    first = _preview(last, planners)
    ms._attach_object(first, obj, JointState.from_position(q[:1].clone(), joint_names=list(start.joint_names)), arm,
                      frame=last.tool_frame_for_arm(arm))
    scene = _scene(last)
    other = next(name for name in scene if name != obj)
    scene[other] = scene[other].clone()
    scene[other][..., 0, 3] += 0.3
    used = first.fallback_planner(scene, {arm: (obj, None)})
    used.set_support_stance(first.stance + torch.tensor([0.05, 0.0, 0.0], device=real_world.device))
    with pytest.raises(RuntimeError, match="the gate rejects"):
        with ms._line_motion(used, arm, None, frame=last.tool_frame_for_arm(arm)):
            _plans(used, obj, start, goals)
            raise RuntimeError("the gate rejects the first try")

    again = _preview(real_world, planners).fallback_planner(_scene(real_world), {})
    assert again is used
    got = _plans(again, obj, start, goals)
    fresh = _preview(real_world, {}).fallback_planner(_scene(real_world), {})
    assert fresh is not used
    _assert_same_plans(got, _plans(fresh, obj, start, goals))


@needs_cuda
def test_a_kept_fallback_too_small_for_the_scene_or_of_another_robot_is_built_again(real_world, monkeypatch):
    # cuRobo sizes a planner's obstacle storage for the scene it is built with (as many of each kind), so a scene
    # with one more cuboid does not fit the kept planner: a new one is built, after the old one is collected. So is
    # one for another robot model.
    import copy
    import weakref
    from dataclasses import replace

    from cutamp.motion import motion_solver as ms

    planners = {}
    used = _preview(real_world, planners).fallback_planner(_scene(real_world), {})

    def one_more(env):
        extra = copy.deepcopy(env.statics[0])
        extra.name = "one_more"
        extra.pose[0] += 5.0
        env.statics.append(extra)

    bigger = _next_plans_world(real_world, one_more)
    dropped, build, alive = weakref.ref(used), ms.build_motion_planner, []
    del used

    def building(*args, **kwargs):
        alive.append(dropped() is not None)
        return build(*args, **kwargs)

    monkeypatch.setattr(ms, "build_motion_planner", building)
    again = _preview(bigger, planners).fallback_planner(_scene(bigger), {})
    assert alive == [False] and planners["start"] is again
    # The bigger planner holds the smaller scene too.
    assert _preview(real_world, planners).fallback_planner(_scene(real_world), {}) is again
    twin = copy.copy(real_world)
    twin.robot_container = replace(real_world.robot_container, model=replace(real_world.model))
    assert _preview(twin, planners).fallback_planner(_scene(twin), {}) is not again
    assert len(alive) == 2
