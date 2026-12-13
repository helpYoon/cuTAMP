"""The planner's answers do not depend on which way the robot faces, and its loop keeps each posture in the chart of
the stance it stands on (the T2's heading joint, ``cutamp/stepping/chart.py``)."""

import math
import os
import tempfile

import pytest
import torch
from curobo.types import JointState

import cutamp.algorithm as alg
from cutamp.config import TAMPConfiguration
from cutamp.optimization.loop.plan_optimization import _finite_rows, start_optimization
from cutamp.optimization.loop.plan_result import PlanResult
from cutamp.optimization.objective.balance import fk_state
from cutamp.optimization.objective.judging import ConstraintChecker, CostReducer
from cutamp.robots import load_model
from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol
from cutamp.stepping.chart import chart_heading, chart_key, into_chart
from cutamp.stepping.stance import planar
from cutamp.tests.conftest import needs_cuda, needs_graspgenx


class _Captured(Exception):
    pass


@pytest.fixture(scope="module")
def stepped_t2():
    """What the planner hands the loop on the T2's benchmark scene ``blocks``: its first proposed plan, a right step
    before the first pick and a left step before the second, onto stances turned 7 to 18 degrees."""
    from cutamp.problem.utils import get_env_dir, load_env

    got = {}

    def capture(proposal, world, config, reducer, checker, **kw):
        if not any(proposal.orders):
            return PlanResult([], None, "unresolved", "captured")
        got.update(proposal=proposal, world=world, config=config, reducer=reducer, checker=checker, **kw)
        raise _Captured

    with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as out:
        mp.setattr(alg, "_refine_step_schedule", capture)
        torch.manual_seed(0)
        cfg = TAMPConfiguration(robot="t2", enable_visualizer=False, curobo_plan=False, experiment_root=out,
                                num_particles=16)
        with pytest.raises(_Captured):
            alg.run_cutamp(load_env(os.path.join(get_env_dir(), "benchmark", "blocks.yml")), cfg,
                           CostReducer(default_constraint_to_mult.copy()),
                           ConstraintChecker(default_constraint_to_tol.copy()), experiment_id="capture")
    return got


def make_plan(c):
    torch.manual_seed(0)
    return start_optimization(c["proposal"], c["world"], c["config"], c["predictor"], c["initial_state"], c["checker"],
                              reducer=c["reducer"])


def _where(world, particles, name):
    """``(tool positions [n, T, 3], mass centre [n, 3])`` of posture ``name``, read in its own chart."""
    state = fk_state(world, particles[name].detach(), heading=particles[chart_key(name)])
    return state.tool_poses.position.reshape(len(particles[name]), -1, 3).clone(), state.robot_com[..., :3].clone()


def _same_place(world, particles, name, seen, atol):
    for got, want in zip(_where(world, particles, name), seen):
        torch.testing.assert_close(got, want, atol=atol, rtol=0)


def _in_its_stances_chart(plan, particles, names):
    table = plan.stance_table(particles)
    for name in names:
        want = chart_heading(plan.world.model, table[name]).to(particles[name])
        torch.testing.assert_close(particles[chart_key(name)], want, atol=1e-6, rtol=0)


@needs_cuda
@needs_graspgenx
def test_every_posture_is_stored_in_the_heading_of_its_stance(stepped_t2):
    # After the start, and again after a refresh on moved commands: the start posture and every pick, place and
    # retract posture carry the heading of the stance they stand on, and a landing posture is the step model's own
    # trunk whatever chart it is written in.
    plan = make_plan(stepped_t2)
    p = plan.particles
    _in_its_stances_chart(plan, p, plan.block_of)
    standing = chart_heading(plan.world.model, planar(plan.world.stance_soles))
    for name in ("left_q0", "right_q0"):  # the start: the world's posture, on the soles the world stands on
        torch.testing.assert_close(p[chart_key(name)], standing.to(p[name]).expand(len(p[name])), atol=1e-6, rtol=0)
    assert torch.stack([p[chart_key(name)] for name in plan.block_of]).abs().max() > math.radians(5)
    for j, (steps, _) in enumerate(plan.groups):
        for k, step in enumerate(steps):
            name, landed = step.arg("q_land"), plan.last[j][2].steps[k].terminal.tensors[:6]
            own = _finite_rows(landed)
            got = plan.adapter.physical(p[name], heading=p[chart_key(name)])
            assert p[chart_key(name)][own].abs().max() > math.radians(1)
            for a, b in zip(got[:2], landed[:2]):  # the trunk's position and rotation in the world
                torch.testing.assert_close(a[own], b[own].to(a), atol=1e-5, rtol=0)
    with torch.no_grad():
        p["step_commands_0"][..., 2] += 0.05
    plan.refresh(p)
    _in_its_stances_chart(plan, p, plan.block_of)


@needs_cuda
@needs_graspgenx
def test_a_block_after_an_arm_motion_starts_its_step_at_the_planned_posture(stepped_t2):
    # The T2's step model takes a command on its first tick, so the left step before the second pick is issued from
    # the posture the plan stands in there (the retract after the first place), with no predicted stand before it and
    # so no preparation; the plan's first block, where the robot simply stands, keeps its 50-tick stand.
    plan = make_plan(stepped_t2)
    p = plan.particles
    assert plan.last[0][3] is not None and plan.last[0][3].steps[0].valid_ticks[0].sum().item() == 51
    later = [j for j, (steps, _) in enumerate(plan.groups) if steps and j > 0]
    assert later
    for j in later:
        state, _, prediction, preparation = plan.last[j]
        assert preparation is None and state.history_source == "fresh_after_motion"
        assert not state.tensors[8].any()  # a fresh clock: the step is taken on the first tick
        name = plan._start_of[j]
        got = plan.adapter.planner(state.tensors[:6], heading=p[chart_key(name)])[0]
        torch.testing.assert_close(got, p[name].detach().to(got), atol=1e-5, rtol=0)
        lo, hi = plan.predictor.clock_range
        own = _finite_rows(prediction.steps[0].terminal.tensors[:6])
        assert own.any() and ((prediction.steps[0].clock[own] >= lo) & (prediction.steps[0].clock[own] <= hi)).all()


@needs_cuda
@needs_graspgenx
def test_a_rechart_does_not_move_the_robot(stepped_t2):
    # The first block's stance turns (its step's commanded yaw moves 0.1 rad): its postures take the new heading and
    # stay where they were, hands, soles and mass centre.
    plan = make_plan(stepped_t2)
    p, world = plan.particles, plan.world
    names = [name for name, j in plan.block_of.items() if j == 0]
    seen = {name: _where(world, p, name) for name in names}
    old = {name: p[chart_key(name)].clone() for name in names}
    kept = {name: p[name] for name in names}
    with torch.no_grad():
        p["step_commands_0"][..., 2] += 0.1
    plan._rechart(p, 0)
    _in_its_stances_chart(plan, p, names)
    for name in names:
        assert p[name] is kept[name]  # in place: the recorded step reads these addresses
        assert (p[chart_key(name)] - old[name]).abs().min() > 0.02
        _same_place(world, p, name, seen[name], 1e-5)


@needs_cuda
@needs_graspgenx
def test_the_archive_restores_a_posture_with_its_heading(stepped_t2):
    # A state on record, then a refresh that re-charts the live postures: the restored postures are the recorded
    # ones, each read in the heading it was recorded with.
    from cutamp.optimization.loop.adam_loop import _FeasibleArchive, archived

    plan = make_plan(stepped_t2)
    p, world = plan.particles, plan.world
    for name, _ in plan.variables(p):
        p[name].requires_grad_(True)
    n = len(p["left_q0"])
    keys = torch.zeros(2, n, device=world.device)  # a human posture cost and a score
    archive = _FeasibleArchive(archived(p), *keys)
    archive.observe(p, torch.ones(n, dtype=torch.bool, device=world.device), *keys)
    seen = {name: _where(world, p, name) for name in plan.block_of}
    with torch.no_grad():
        p["step_commands_0"][..., 2] += 0.1
    plan.refresh(p, slopes=False)
    moved = max(float((a - b).abs().max()) for name in plan.block_of
                for a, b in zip(_where(world, p, name), seen[name]))
    assert moved > 1e-3  # the refresh moved the live postures
    assert archive.restore(p)
    for name in plan.block_of:
        _same_place(world, p, name, seen[name], 1e-6)


def _turn(planar, h):
    """The floor poses ``planar`` ``[..., 3]`` (x, y, yaw) turned by ``h`` about the world's origin."""
    return into_chart(planar, -h)


@needs_cuda
def test_reaches_are_solved_the_same_at_0_and_90_degrees():
    # Eight reaches of the left hand from home over a bare floor, from just above the floor to above the shoulder,
    # each solved on the home stance and with the stance, the start and the target turned 90 degrees about the
    # world's origin: the same reaches are reached, and where they are, the posture is the same in its own chart.
    # (Before the chart, 7 of the fit's 8 floor reaches were reached at 0 degrees and 1 of 8 at 90.)
    from builders.reach_map.sampler import floor_world
    from cutamp.optimization.ik.projection import settled_posture
    from cutamp.optimization.objective.balance import hand_poses
    from cutamp.utils.common import curobo_pose_error

    world = floor_world(load_model("t2"))
    arms, quarter = ("left",), math.pi / 2
    heights = torch.tensor([0.06, 0.12, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3], device=world.device)
    n = len(heights)
    q0 = world.q_init[None].repeat(n, 1)
    stance = planar(world.stance_soles)[None].repeat(n, 1, 1)
    target = hand_poses(world, q0, arms, heading=0.0)
    target[:, 0, 3] += 0.15
    target[:, 2, 3] = heights
    c, s = math.cos(quarter), math.sin(quarter)
    turn = target.new_tensor([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    solved = {}
    for h, goal, soles in ((0.0, target, stance), (quarter, turn @ target, _turn(stance, quarter))):
        heading = chart_heading(world.model, soles).to(q0)
        torch.testing.assert_close(heading, torch.full_like(heading, h), atol=1e-6, rtol=0)
        q = settled_posture(world, q0.clone(), goal, arms, soles, position_only=True, heading=heading)
        pos, _ = curobo_pose_error(hand_poses(world, q, arms, heading=heading), goal)
        solved[h] = q, pos.reshape(n) <= 0.005
    (q_a, reached_a), (q_b, reached_b) = solved[0.0], solved[quarter]
    assert reached_a.tolist() == reached_b.tolist() and int(reached_a.sum()) >= 6, (reached_a, reached_b)
    assert bool(reached_a[:2].all())  # the two reaches at the floor
    torch.testing.assert_close(q_b[reached_a, 6:], q_a[reached_a, 6:], atol=0.01, rtol=0)
    torch.testing.assert_close(q_b[reached_a, :6], q_a[reached_a, :6], atol=1e-3, rtol=0)


@pytest.fixture(scope="module")
def stepped_t2_motion():
    """The T2's benchmark scene ``blocks`` planned whole, with the arm-motion check: the chosen plan's joined
    trajectory, and the motion stage of the last try that passed, left on the last stance its steps reached."""
    import cutamp.motion.motion_solver as ms
    from cutamp.problem.utils import get_env_dir, load_env

    got, solve = {}, ms.solve_curobo

    def spy(skeleton, particle, world, timer, **kw):
        out = solve(skeleton, particle, world, timer, **kw)
        got["motion"] = kw["step_motion"]
        return out

    with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as out:
        mp.setattr(ms, "solve_curobo", spy)
        env = load_env(os.path.join(get_env_dir(), "benchmark", "blocks.yml"))
        torch.manual_seed(env.demo_seed if env.demo_seed is not None else 0)
        cfg = TAMPConfiguration(robot="t2", enable_visualizer=False, curobo_plan=True, experiment_root=out)
        plan, _, metrics = alg.run_cutamp(env, cfg, CostReducer(default_constraint_to_mult.copy()),
                                          ConstraintChecker(default_constraint_to_tol.copy()), experiment_id="motion")
    assert plan is not None and metrics["total_steps"] > 0, metrics.get("motion_plan_failures")
    return dict(got, plan=plan)


def test_the_kept_planner_is_dropped_on_another_heading():
    # The worker's planner on the start stance has its heading joint locked where it was built: a plan that starts on
    # a stance of another heading cannot use it.
    from types import SimpleNamespace

    from cutamp.motion.step_preview import _holds

    model, device = object(), torch.device("cpu")
    kept = {"start": "planner", "model": model, "device": device, "holds": {}, "heading": 0.0}

    def world(heading):
        return SimpleNamespace(model=model, device_cfg=SimpleNamespace(device=device), locked_heading=heading)

    assert _holds(kept, world(0.0), None)
    assert not _holds(kept, world(0.3), None)


@needs_cuda
@needs_graspgenx
@pytest.mark.slow
def test_a_stepped_stances_arm_motions_are_planned_in_its_heading(stepped_t2_motion):
    # On the stance its last step reached, the motion stage's kinematics have the heading joint locked at that
    # stance's heading, and the base's x, y limits are the stance's, along that heading.
    from cutamp.robots.model import HEADING_JOINT
    from cutamp.stepping.stance import stance_joint_limits

    motion = stepped_t2_motion["motion"]
    world, free = motion.world, motion.neutral_world
    heading = float(chart_heading(world.model, motion.stance[None])[0])
    assert abs(heading) > math.radians(1)
    assert motion.heading == pytest.approx(heading, abs=1e-6) and world.locked_heading == motion.heading
    assert HEADING_JOINT not in world.kinematics.joint_names
    q = free.q_init[None]  # any numbers, read as a posture in the stance's heading
    locked = world.kinematics.compute_kinematics(JointState.from_position(q.clone())).tool_poses.position.clone()
    torch.testing.assert_close(locked, fk_state(free, q, heading=heading).tool_poses.position, atol=1e-5, rtol=0)
    none = torch.zeros(2, dtype=torch.float64)
    lower, upper = stance_joint_limits(motion.stance.double().cpu(), none, none, model=world.model, heading=heading)
    limits = world.kinematics.get_joint_limits().position[:, :2].double().cpu()
    torch.testing.assert_close(limits, torch.stack((lower, upper)), atol=1e-6, rtol=0)


@needs_cuda
@needs_graspgenx
@pytest.mark.slow
def test_each_arm_segment_leaves_in_its_stances_heading_and_joins_as_a_pose(stepped_t2_motion):
    # The joined trajectory keeps every arm segment as it was planned, in the heading of the stance it stands on
    # (entry["heading"]); a step's segments are the step model's, at heading 0. Two segments of one heading join to
    # the bit; across a change of heading the two frames are one pose (converted, equal to 1e-6); a step's first
    # segment after an arm motion the step model wrote from its own state (one float32 rounding off). Read at its
    # heading, every arm segment keeps both soles where the step before it put them.
    import cutamp.motion.motion_solver as ms
    from cutamp.stepping.chart import ROOM, rechart
    from cutamp.utils.common import sole_matrices

    world, plan = stepped_t2_motion["motion"].neutral_world, stepped_t2_motion["plan"]
    frames = [ms._model_frames(world, entry["plan"]).position for entry in plan]
    assert all(entry["heading"] == ROOM for entry in plan if "step" in entry)
    for k, (a, b) in enumerate(zip(frames, frames[1:])):
        ha, hb = plan[k]["heading"], plan[k + 1]["heading"]
        if ha == hb and "step" not in plan[k + 1]:
            assert torch.equal(a[-1], b[0]), k
        else:
            gap = float((rechart(a[-1:].double(), ha, hb) - b[:1].double()).abs().max())
            assert gap <= 1e-6, (k, gap)

    def soles(q, heading):
        return sole_matrices(fk_state(world, q, heading=heading).tool_poses, world.model.sole_frames, len(q))

    planted, turned = soles(frames[0][:1], plan[0]["heading"])[0], 0.0
    for k, (entry, q) in enumerate(zip(plan, frames)):
        at = soles(q, entry["heading"])
        if "step" in entry:
            planted = at[-1]
            continue
        off = (at[:, :, :3, 3] - planted[:, :3, 3]).norm(dim=-1).max()
        assert off < 0.005, (k, entry["phase"], float(off))
        yaw = torch.atan2(planted[:, 1, 0], planted[:, 0, 0])
        assert abs(entry["heading"] - float(yaw.mean())) < 1e-3, (k, entry["heading"], float(yaw.mean()))
        turned = max(turned, abs(entry["heading"]))
    assert turned > math.radians(5)


def test_a_saved_deep_bow_on_a_sideways_stance_has_no_jump():
    # A bow from 75 to 105 degrees on a stance that faces along the world's y: in the world frame's pitch, roll and
    # yaw the roll passes 90 degrees and the pitch and yaw jump by about half a turn between two frames. The saved
    # plan keeps the frames in the stance's heading, where the bow is the pitch alone: the heading in the first
    # column, the numbers as planned after it, no jump.
    import numpy as np

    from cutamp.robots.model import HEADING_JOINT
    from cutamp.stepping.chart import to_room
    from cutamp.utils.plan_processor import raw_motion_plan

    model = load_model("t2")
    names = list(model.joint_names)
    q = torch.zeros(1, 31, len(names))
    q[0, :, 3] = torch.linspace(math.radians(75), math.radians(105), 31)
    entry = {"dt": 0.02, "arm": "left", "op_idx": 0, "phase": "insert", "gripper": "close", "heading": math.pi / 2,
             "plan": JointState(position=q, velocity=torch.zeros_like(q), acceleration=torch.zeros_like(q),
                                joint_names=names), "held_objs": {}, "head": torch.zeros(31, 2)}
    assert float(to_room(q[0].double(), math.pi / 2)[:, 3:6].diff(dim=0).abs().max()) > 1.0  # the blind spot
    raw = raw_motion_plan([entry], model)
    saved = raw["segments"][0]["position"]
    assert raw["joint_names"] == [HEADING_JOINT, *names] and saved.shape == (31, len(names) + 1)
    np.testing.assert_array_equal(saved[:, 0], np.float32(math.pi / 2))
    np.testing.assert_array_equal(saved[:, 1:], q[0].numpy())
    assert float(np.abs(np.diff(saved, axis=0)).max()) < math.radians(1.1)


@needs_cuda
@needs_graspgenx
@pytest.mark.slow
def test_a_step_after_an_arm_motion_has_no_stand_segment(stepped_t2_motion):
    # Through the motion stage: the T2 steps at once from the posture an arm motion ended in, so the left step before
    # the second pick is the step model's swing alone, straight after the retract's segment, and the only stand in the
    # plan (model_preparation) is the one before the plan's first step. That each segment starts where the one before
    # it ended is test_each_arm_segment_leaves_in_its_stances_heading_and_joins_as_a_pose's.
    phases = [entry["phase"] for entry in stepped_t2_motion["plan"]]
    assert [k for k, phase in enumerate(phases) if phase == "model_preparation"] == [0], phases
    after_arm = [k for k, phase in enumerate(phases)
                 if k and phase.startswith("model_step_") and not phases[k - 1].startswith("model_")]
    assert after_arm and all(phases[k - 1] == "retract" for k in after_arm), phases


@needs_cuda
@needs_graspgenx
@pytest.mark.slow
def test_the_head_comes_to_rest_in_the_arm_segment_after_a_step(stepped_t2_motion):
    # Through the motion stage: the head still moves as a step ends, and the arm segment after it brings the head to
    # rest at the angle the step left it at, where the arm motions were planned and checked.
    plan = stepped_t2_motion["plan"]
    after = [k for k in range(1, len(plan)) if "step" in plan[k - 1] and "step" not in plan[k]]
    assert after
    for k in after:
        left, head = plan[k - 1]["head"][-1], plan[k]["head"]
        assert torch.equal(head[0], left) and torch.equal(head[-1], left)
    assert any((plan[k]["head"] != plan[k]["head"][0]).any() for k in after)
