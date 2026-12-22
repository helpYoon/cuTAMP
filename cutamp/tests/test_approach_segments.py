"""Tests of each pick and place's approach, straight insert and leave along the grasp's axis."""

import math

import pytest
import torch

from cutamp.tests.conftest import criteria_rows, first_pick, landing_predictor, needs_cuda, row_is, straight_path


def _hand(x_axis, y_axis, position) -> torch.Tensor:
    """Return a hand pose at ``position`` whose +x (the approach) is ``x_axis`` and +y is ``y_axis``."""
    x, y = torch.tensor(x_axis, dtype=torch.float32), torch.tensor(y_axis, dtype=torch.float32)
    pose = torch.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2] = x, y, torch.linalg.cross(x, y)
    pose[:3, 3] = torch.tensor(position, dtype=torch.float32)
    return pose


def _moved(pose: torch.Tensor, offset) -> torch.Tensor:
    """Return ``pose`` translated by the world-frame ``offset``."""
    out = pose.clone()
    out[:3, 3] += torch.tensor(offset, dtype=torch.float32)
    return out


def test_approach_targets():
    from cutamp.motion.approach import VERTICAL_CONE, approach_targets, is_vertical

    # a top-down pick comes in from 5 cm straight above and leaves the same way
    top = _hand((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (0.40, 0.10, 0.55))
    assert is_vertical(top)
    pre, post = approach_targets(top, "pick")
    torch.testing.assert_close(pre, _moved(top, (0.0, 0.0, 0.05)))
    assert torch.equal(post, pre)
    # a side pick inserts from 5 cm back along x and lifts 5 cm
    side = _hand((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.40, 0.10, 0.55))
    assert not is_vertical(side)
    pre, post = approach_targets(side, "pick")
    torch.testing.assert_close(pre, _moved(side, (-0.05, 0.0, 0.0)))
    torch.testing.assert_close(post, _moved(side, (0.0, 0.0, 0.05)))
    # a side place comes in from 5 cm above and backs out 5 cm along the hand's x
    pre, post = approach_targets(side, "place")
    torch.testing.assert_close(pre, _moved(side, (0.0, 0.0, 0.05)))
    torch.testing.assert_close(post, _moved(side, (-0.05, 0.0, 0.0)))
    # a hand within VERTICAL_CONE of straight down is vertical
    for tilt, vertical in ((VERTICAL_CONE - 0.02, True), (VERTICAL_CONE + 0.02, False)):
        x = (math.sin(tilt), 0.0, -math.cos(tilt))
        assert is_vertical(_hand(x, (0.0, 1.0, 0.0), (0.4, 0.1, 0.55))) is vertical, tilt


def test_line_directions():
    """Top-down actions run along the hand's +x (None), a side pick lifts straight up and a side place comes down."""
    from cutamp.motion.approach import line_directions

    top = _hand((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (0.40, 0.10, 0.55))
    side = _hand((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.40, 0.10, 0.55))
    assert line_directions(top, "pick") == (None, None) and line_directions(top, "place") == (None, None)
    insert, leave = line_directions(side, "pick")
    assert insert is None and torch.equal(leave, torch.tensor([0.0, 0.0, 1.0]))
    insert, leave = line_directions(side, "place")
    assert leave is None and torch.equal(insert, torch.tensor([0.0, 0.0, -1.0]))


def _ceiling(z):
    """Return a made-up scene, solid above ``z``, whose depth is how far each sphere's top rises above ``z``."""
    return lambda s: torch.relu(s[..., 2] + s[..., 3] - z).sum(-1)


def test_clear_shift():
    from cutamp.motion.approach import SHIFT_STEPS, clear_shift

    balls = torch.tensor([[0.0, 0.0, 0.50, 0.02], [0.1, 0.0, 0.47, 0.02]])
    # clear with margin to spare, so no move
    assert torch.equal(clear_shift(_ceiling(0.60), balls, 0.005), torch.zeros(3))
    # the first ball's top is 20 mm inside, so both move down until it is 5 mm clear
    shift = clear_shift(_ceiling(0.50), balls, 0.005)
    torch.testing.assert_close(shift, torch.tensor([0.0, 0.0, -0.025]), atol=1e-6, rtol=0)
    # in contact everywhere with no gradient
    assert clear_shift(lambda s: s[..., 3].sum(-1) * 0 + 1.0, balls, 0.005) is None
    # a gradient that never clears gives up after SHIFT_STEPS + 1 queries
    calls = []

    def never(s):
        calls.append(1)
        return (s[..., 2] * 0 + 1.0).sum(-1) + 1e-3 * s[..., 0].sum(-1)

    assert clear_shift(never, balls, 0.005) is None and len(calls) == SHIFT_STEPS + 1


@needs_cuda
def test_clear_shift_does_not_stall_on_float32_rounding():
    """Sphere clusters pushed into the underside of the shelf's upper board are all cleared despite float32 rounding."""
    from pathlib import Path

    from curobo.types import DeviceCfg

    from cutamp.motion.approach import SHIFT_TOL, clear_shift
    from cutamp.problem.utils import get_env_dir, load_env
    from cutamp.utils.collision import WorldCollisionCost
    from cutamp.utils.common import get_world_cfg

    dc = DeviceCfg()
    env = load_env(str(Path(get_env_dir()) / "shelf.yml"))
    scene = WorldCollisionCost(get_world_cfg(env, include_movables=False), dc)
    torch.manual_seed(0)
    tried = 0
    for _ in range(400):
        centre = torch.tensor([0.42, -0.2, 0.0]) + torch.rand(3) * torch.tensor([0.18, 0.4, 0.0])
        points = centre + 0.07 * (torch.rand(30, 3) - 0.5)
        radii = 0.005 + 0.005 * torch.rand(30, 1)
        top = (points[:, 2:] + radii).argmax()
        points[:, 2] += 0.98 - points[top, 2] - radii[top, 0] * torch.rand(1).item()  # the top sphere partly inside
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
    """A straight insert passes small deviations and raises on a 6 mm bulge, a 2 mm backtrack or a 6 mm short stop."""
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


@needs_cuda
def test_line_motion_restores_the_row(world, planner):
    """Inside _line_motion only the active hand's row is the line, and it is restored after a normal or failed exit."""
    from curobo.types import ToolPoseCriteria
    from cutamp.motion.motion_solver import _line_motion

    default = ToolPoseCriteria.track_position_and_orientation(non_terminal_scale=0.0, device_cfg=planner.device_cfg)
    hand = world.tool_frame_for_arm("left")
    before = criteria_rows(planner)
    assert before and row_is(before, hand, default)

    def others_unchanged(rows):
        return all(torch.equal(stack[name][i], old[name][i])
                   for (frames, stack), (_, old) in zip(rows, before)
                   for i, frame in enumerate(frames) if frame != hand for name in stack)

    with _line_motion(planner, frame=hand):
        inside = criteria_rows(planner)
        assert not row_is(inside, hand, default) and others_unchanged(inside)
        assert row_is(inside, hand, ToolPoseCriteria.linear_motion(axis="x", device_cfg=planner.device_cfg))
    assert row_is(criteria_rows(planner), hand, default)

    with pytest.raises(ValueError, match="inside the block"):
        with _line_motion(planner, torch.tensor([0.0, 0.0, 1.0]), frame=hand):
            inside = criteria_rows(planner)
            assert not row_is(inside, hand, default) and others_unchanged(inside)
            raise ValueError("inside the block")
    after = criteria_rows(planner)
    assert row_is(after, hand, default) and others_unchanged(after)


@needs_cuda
def test_attached_block_clears_its_support(world, zero_plan, planner):
    """The RRT's feasibility check passes the held block at its grasp conf and fails it moved 1 mm into the table."""
    import cutamp.motion.motion_solver as ms
    from curobo.types import JointState

    skeleton, _ = zero_plan
    obj = next(op for op in skeleton if op.operator.metadata.action_type == "pick").values[0]
    arm, _, q = first_pick(world, zero_plan)
    table = next(o for o in world.statics if o.name == "table")
    top = table.pose[2] + table.dims[2] / 2
    q = q[:1].clone()
    js = JointState.from_position(q, joint_names=list(planner.kinematics.joint_names))
    kp = planner.attachment_manager.kinematics_params
    idx = kp.get_sphere_index_from_link_name(ms._ATTACH_LINK_FOR_ARM[arm])

    def empty_hands():  # clear attachments and put the block back in the shared planner's scene
        for link in ms._ATTACH_LINK_FOR_ARM.values():
            planner.attachment_manager.detach(link_name=link)
        planner.scene_collision_checker.enable_obstacle(name=obj, enable=True)

    empty_hands()
    try:
        ms._attach_object(planner, world, obj, world.get_object_pose(obj), js, arm)
        idx = idx[kp.link_spheres[0, idx, 3] > 0]
        spheres = planner.kinematics.compute_kinematics(js).robot_spheres.view(-1, 4)[idx]
        lowest = float((spheres[:, 2] - spheres[:, 3]).min()) - top  # above the table top
        feasible = planner.graph_planner.resources.check_samples_feasibility
        assert bool(feasible(q)), f"held block's lowest sphere {lowest} m above the table"
        # move the spheres 1 mm into the table in the attach link's frame
        tool = world.tool_frame_for_arm(arm)
        world_from_link = planner.kinematics.compute_kinematics(js).tool_poses.get_link_pose(tool)
        down = world_from_link.get_matrix()[0, :3, :3].T @ torch.tensor([0.0, 0.0, -(lowest + 0.001)],
                                                                         device=q.device)
        kp.link_spheres[0, idx, :3] += down
        assert not bool(feasible(q))
    finally:
        empty_hands()


def _preview(world, planners):
    """Return a stepped motion attempt on ``world``'s start that shares the fallback cache ``planners``."""
    from types import SimpleNamespace

    from cutamp.motion.step_preview import PredictedSteppedMotion
    motion = PredictedSteppedMotion([], {}, {}, SimpleNamespace(predictor=landing_predictor()), world, None,
                                    planners=planners)
    motion.build_collision_checker()
    return motion


def _reach_goals(world, plan):
    """Return the first pick's block and arm, home, and two plan_cspace goals toward its accepted confs."""
    from curobo.types import JointState
    skeleton, _ = plan
    obj = next(op for op in skeleton if op.operator.metadata.action_type == "pick").values[0]
    arm, _, q = first_pick(world, plan)
    home = torch.tensor(world.model.home, device=world.device)
    start = JointState.from_position(home[None], joint_names=list(world.model.joint_names))
    return obj, arm, start, [(q[0], dict(max_attempts=1)), (q[1], dict(max_attempts=1, enable_graph_attempt=0))]


def _plans(planner, obj, start, goals):
    """Return plan_cspace's success, solution and interpolated plan per goal from ``start`` with ``obj`` removed."""
    from curobo.types import JointState
    from cutamp.motion.motion_solver import _disabled_world_obstacle
    out = []
    with _disabled_world_obstacle(planner, obj), torch.enable_grad():
        for q, kwargs in goals:
            r = planner.plan_cspace(JointState.from_position(q.reshape(1, -1), joint_names=list(start.joint_names)),
                                    start, around=straight_path(start, q), **kwargs)
            out.append([None if x is None else x.clone() for x in
                        (r.success, r.solution, getattr(r.interpolated_trajectory, "position", None))])
    return out


def _scene(world):
    return {o.name: world.get_object_pose(o) for o in world.movables}


@needs_cuda
def test_a_reused_fallback_sees_the_next_tries_scene_and_held_object(world, zero_plan):
    """A reused fallback collides with the block where the next try's scene has it, its hand no longer carrying it."""
    from curobo.types import JointState
    from cutamp.motion import motion_solver as ms
    from cutamp.optimization.objective.balance import hand_poses
    from cutamp.robots.curobo import CARRY_MARGIN, COLLISION_MARGIN

    obj, arm, start, _ = _reach_goals(world, zero_plan)
    _, _, q = first_pick(world, zero_plan)
    home = start.position
    planners = {}
    first = _preview(world, planners)
    ms._attach_object(first, world, obj, world.get_object_pose(obj),
                      JointState.from_position(q[:1].clone(), joint_names=list(start.joint_names)), arm)
    used = first.fallback_planner(_scene(world), {arm: (obj, None)})
    kp = used.attachment_manager.kinematics_params
    slots = kp.get_sphere_index_from_link_name(ms._ATTACH_LINK_FOR_ARM[arm])
    feasible = used.graph_planner.resources.check_samples_feasibility
    assert bool((kp.link_spheres[0, slots, 3] > 0).any())  # the hand carries the block
    costs = [r.constraint_manager.get_cost("scene_collision") for r in used.trajopt_solver.optimizer_rollouts]
    assert costs and all(float(c.config.activation_distance) == pytest.approx(CARRY_MARGIN) for c in costs)

    second = _preview(world, planners)
    scene = _scene(world)
    scene[obj] = scene[obj].clone()
    scene[obj][..., :3, 3] = hand_poses(world, home, arm, heading=0.0)[0, :3, 3]
    again = second.fallback_planner(scene, {})
    assert all(float(c.config.activation_distance) == pytest.approx(COLLISION_MARGIN) for c in costs)
    assert again is used
    torch.testing.assert_close(kp.link_spheres, second.attachment_manager.kinematics_params.link_spheres,
                               rtol=0, atol=0)
    assert not bool((kp.link_spheres[0, slots, 3] > 0).any())
    assert not bool(feasible(home))
    second.fallback_planner(_scene(world), {})  # with the block back where it started, home is free
    assert bool(feasible(home))


@needs_cuda
def test_a_fallback_that_failed_inside_curobo_is_built_again(world, zero_plan, monkeypatch):
    """A fallback that failed inside cuRobo is collected and rebuilt, while one the balance gate rejected is kept."""
    import weakref

    from cutamp.motion import motion_solver as ms

    obj, _, start, goals = _reach_goals(world, zero_plan)
    planners = {}
    holder = _preview(world, planners)
    used = holder.fallback_planner(_scene(world), {})
    with pytest.raises(RuntimeError, match="the gate rejects"):
        _plans(used, obj, start, goals[:1])
        raise ms.GateError("zmp", "the gate rejects the first try")
    assert _preview(world, planners).fallback_planner(_scene(world), {}) is used

    def launch_error(*args, **kwargs):
        raise RuntimeError("CUDA error: unspecified launch failure")

    used.trajopt_solver.solve_cspace = launch_error  # on the planner's own solver so nothing else keeps it
    with pytest.raises(RuntimeError, match="launch failure"):
        _plans(used, obj, start, goals[:1])
    dropped, build, alive = weakref.ref(used), ms.build_motion_planner, []
    del used

    def building(*args, **kwargs):
        alive.append(dropped() is not None)
        return build(*args, **kwargs)

    monkeypatch.setattr(ms, "build_motion_planner", building)
    again = holder.fallback_planner(_scene(world), {})
    assert alive == [False]  # gone when the new one is built
    assert planners["start"] is again


def _next_plans_world(world, change):
    """Return a copy of ``world`` with its own scene changed by ``change``."""
    import copy

    other = copy.copy(world)
    other.env = copy.deepcopy(world.env)
    change(other.env)
    return other


def test_a_worker_keeps_its_fallback_cache_between_plans(monkeypatch):
    """Each worker thread keeps one fallback cache across plans, its scene marked not loaded at each plan's start."""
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
def test_a_fallback_kept_from_the_last_plan_is_loaded_with_this_plans_scene(world, zero_plan):
    """A kept fallback planner is loaded with the next plan's scene, whose new static blocks the hand at home."""
    from cutamp.optimization.objective.balance import hand_poses

    _, arm, start, _ = _reach_goals(world, zero_plan)
    home = start.position
    planners = {}
    used = _preview(world, planners).fallback_planner(_scene(world), {})
    feasible = used.graph_planner.resources.check_samples_feasibility
    assert bool(feasible(home))

    def block_the_hand(env):
        env.statics[0].pose[:3] = hand_poses(world, home, arm, heading=0.0)[0, :3, 3].tolist()

    other = _next_plans_world(world, block_the_hand)
    again = _preview(other, planners).fallback_planner(_scene(other), {})
    assert again is used and not bool(feasible(home))
    back = _preview(world, planners).fallback_planner(_scene(world), {})
    assert back is used and bool(feasible(home))


@needs_cuda
def test_a_kept_fallback_too_small_for_the_scene_is_built_again(world, monkeypatch):
    """A scene with one more cuboid than the kept planner holds gets a new planner after the old one is collected."""
    import copy
    import weakref

    from cutamp.motion import motion_solver as ms

    planners = {}
    used = _preview(world, planners).fallback_planner(_scene(world), {})

    def one_more(env):
        extra = copy.deepcopy(env.statics[0])
        extra.name = "one_more"
        extra.pose[0] += 5.0
        env.statics.append(extra)

    bigger = _next_plans_world(world, one_more)
    dropped, build, alive = weakref.ref(used), ms.build_motion_planner, []
    del used

    def building(*args, **kwargs):
        alive.append(dropped() is not None)
        return build(*args, **kwargs)

    monkeypatch.setattr(ms, "build_motion_planner", building)
    again = _preview(bigger, planners).fallback_planner(_scene(bigger), {})
    assert alive == [False] and planners["start"] is again
    # the bigger planner holds the smaller scene too
    assert _preview(world, planners).fallback_planner(_scene(world), {}) is again
