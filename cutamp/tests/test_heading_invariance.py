"""The planner's answers do not depend on which way the robot faces, and its loop keeps each posture in the chart of
the stance it stands on (the T2's heading joint, ``cutamp/stepping/chart.py``)."""

import math
import os
import tempfile

import pytest
import torch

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
    archive = _FeasibleArchive(archived(p), torch.zeros(n, device=world.device))
    archive.observe(p, torch.ones(n, dtype=torch.bool, device=world.device), torch.zeros(n, device=world.device))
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
