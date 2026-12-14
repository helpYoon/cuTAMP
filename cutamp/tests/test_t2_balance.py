"""Tests of balance: the lean measured from home's trunk angle and the hip height carried through the waist."""

import dataclasses
import math

import numpy as np
import pytest
import roma
import torch
import yourdfpy

from builders.robot_model import build_t2 as build
from cutamp.optimization.ik.projection import _side_lean_row
from cutamp.optimization.objective.plan_costs import forward_lean, plan_score, side_lean
from cutamp.robots import load_t2
from cutamp.robots.model import hip_height, hip_height_percent, trunk_pose_from_q
from cutamp.stepping.stance import stance_heading
from cutamp.tests.conftest import home_stance, needs_cuda, needs_graspgenx, world_stances


def _col(m, name: str) -> int:
    return m.joint_names.index(name)


def test_the_t2s_home_scores_no_lean():
    m = load_t2()
    home, stance = torch.tensor(m.home, dtype=torch.float64)[None], home_stance(m)[None]
    assert side_lean(home, stance, m, heading=0.0).abs().max() < 1e-12 and forward_lean(home, stance, m, heading=0.0).abs().max() < 1e-12
    bowed = home.clone()
    bowed[0, _col(m, "base_j_pitch")] += 0.05
    assert forward_lean(bowed, stance, m, heading=0.0).item() == pytest.approx(0.05, abs=1e-9)  # one unit, counted from home
    assert plan_score(torch.zeros(1), torch.zeros(1), forward_lean(home, stance, m, heading=0.0).abs()).item() == 0.0


def test_lean_rows_measure_from_home():
    # The IK's side lean row is the plan's side lean linearized in the base's pitch and roll.
    m, n = load_t2(), 64
    home = list(m.home)
    home[_col(m, "base_j_pitch")], home[_col(m, "base_j_roll")] = -0.05, 0.02
    leaning = dataclasses.replace(m, home=tuple(home))
    g = torch.Generator().manual_seed(0)
    q = (torch.rand(n, len(m.joint_names), generator=g, dtype=torch.float64) * 2 - 1) * math.pi / 2
    free = (torch.rand(q.shape, generator=g) > 0.2).double()
    stance = torch.zeros(n, 2, 3, dtype=torch.float64)
    stance[..., 2] = ((torch.rand(n, generator=g, dtype=torch.float64) * 2 - 1) * math.pi)[:, None]
    rows, target = _side_lean_row(q, free, stance_heading(stance[..., 2]), leaning)
    x = q.clone().requires_grad_()
    lean = side_lean(x, stance, leaning, heading=0.0)
    (slope,) = torch.autograd.grad(lean.sum(), x)
    torch.testing.assert_close(target[:, 0], -lean.detach(), atol=1e-12, rtol=0)
    torch.testing.assert_close(rows[:, 0], slope * free, atol=1e-12, rtol=0)


#: The headings, in radians, the home stance is turned to.
HEADINGS = (0.0, 0.5, -1.2)


@needs_cuda
def test_home_turned_to_any_heading_has_no_lean():
    # Home turned to each heading about the stance's centre stands on the turned stance with zero lean.
    from curobo.types import JointState

    from cutamp.robots import get_kinematics
    from cutamp.utils.common import sole_matrices

    m = load_t2()
    kin = get_kinematics(m)
    names = list(kin.joint_names)

    def soles(q):
        """Returns the ``[B, 2, 4, 4]`` world-from-sole poses of confs ``q`` by cuRobo FK."""
        state = kin.compute_kinematics(JointState.from_position(q.float().to(kin.device_cfg.device), joint_names=names))
        return sole_matrices(state.tool_poses, m.sole_frames, len(q)).double().cpu()

    home = torch.tensor(m.home, dtype=torch.float64)
    at_home = soles(home[None])[0]
    centre = at_home[:, :2, 3].mean(0)
    base = [_col(m, f"base_j_{a}") for a in ("x", "y", "z", "pitch", "roll", "yaw")]
    confs, want = [], []
    for h in HEADINGS:
        turn = torch.eye(4, dtype=torch.float64)
        turn[:3, :3] = roma.rotvec_to_rotmat(torch.tensor([0.0, 0.0, h], dtype=torch.float64))
        turn[:2, 3] = centre - turn[:2, :2] @ centre
        pose = turn @ trunk_pose_from_q(m, home)
        q = home.clone()
        q[base[:3]], q[base[3:]] = pose[:3, 3], roma.rotmat_to_euler("YXZ", pose[:3, :3])
        confs.append(q)
        want.append(turn @ at_home)
    q, want = torch.stack(confs), torch.stack(want)
    torch.testing.assert_close(soles(q), want, atol=1e-5, rtol=0)  # float32 FK
    assert (want[..., 2, 3].abs().max() < 1e-5 and (want[..., :3, 2] - want.new_tensor([0, 0, 1])).abs().max() < 1e-5)
    assert q[1, base[4]].abs() > 0.01  # turned 0.5 rad, home's back lean is partly a roll
    stance = torch.cat((want[..., :2, 3], torch.atan2(want[..., 1, 0], want[..., 0, 0]).unsqueeze(-1)), -1)
    heading = stance_heading(stance[..., 2])
    torch.testing.assert_close(heading, torch.tensor(HEADINGS, dtype=torch.float64), atol=1e-6, rtol=0)
    assert side_lean(q, stance, m, heading=0.0).abs().max() < 1e-6 and forward_lean(q, stance, m, heading=0.0).abs().max() < 1e-6
    _, target = _side_lean_row(q, torch.ones_like(q), heading, m)
    assert target.abs().max() < 1e-6


def test_the_t2s_hip_height_goes_through_the_waist():
    m, n = load_t2(), 64
    u = yourdfpy.URDF.load(str(m.asset_root / "t2_planner.urdf"), load_meshes=False, build_scene_graph=True)
    waist = [joint for joint, _, _ in m.hip_chain]
    g = torch.Generator().manual_seed(0)
    q = torch.tensor(m.home, dtype=torch.float64).repeat(n, 1)
    for name, low, high in (("base_j_x", -1.0, 1.0), ("base_j_y", -1.0, 1.0), ("base_j_z", 0.3, 1.1),
                            ("base_j_pitch", -0.8, 0.8), ("base_j_roll", -0.5, 0.5), ("base_j_yaw", -math.pi, math.pi),
                            *((j, u.joint_map[j].limit.lower, u.joint_map[j].limit.upper) for j in waist)):
        q[:, _col(m, name)] = low + (high - low) * torch.rand(n, generator=g, dtype=torch.float64)

    def urdf_hip_height(row) -> float:
        """Returns the height of the midpoint of the two hip pitch links' origins, by yourdfpy."""
        u.update_cfg({j: float(row[_col(m, j)]) if j in waist else 0.0 for j in u.actuated_joint_names})
        hip = sum(u.get_transform(f"{s}_hip_pitch_link", "trunk")[:, 3] for s in build.SIDES) / 2
        return float((trunk_pose_from_q(m, row).numpy() @ hip)[2])

    want = torch.tensor([urdf_hip_height(row) for row in q], dtype=torch.float64)
    torch.testing.assert_close(hip_height(m, q), want, atol=1e-9, rtol=0)
    # hip_height is differentiable through the waist and keeps q's dtype.
    assert torch.autograd.gradcheck(lambda x: hip_height(m, x), q[:4].clone().requires_grad_())
    assert hip_height(m, q.float()).dtype == torch.float32

    home = torch.tensor(m.home, dtype=torch.float64)
    assert hip_height_percent(m, home).item() == pytest.approx(100.0, abs=0.2)
    # The deepest squat's leg joints and the base that keeps the left sole on its home pose.
    pose = dict(zip(m.joint_names, m.home))
    squat = {**pose, **build.deepest_squat(build.build_urdf(), pose)}

    def sole_in_trunk(conf: dict) -> np.ndarray:
        """Returns the left sole's pose in the trunk at ``conf``."""
        u.update_cfg({j: conf.get(j, 0.0) for j in u.actuated_joint_names})
        sole = np.eye(4)
        sole[:3, 3] = build.SOLE_OFFSET
        return u.get_transform("left_ankle_roll_link", "trunk") @ sole

    world_from_sole = trunk_pose_from_q(m, home).numpy() @ sole_in_trunk(pose)
    world_from_trunk = torch.from_numpy(world_from_sole @ np.linalg.inv(sole_in_trunk(squat)))
    pitch, roll, yaw = roma.rotmat_to_euler("YXZ", world_from_trunk[:3, :3]).tolist()
    assert pitch == pytest.approx(build.SQUAT_TRUNK_PITCH, abs=1e-6) and abs(roll) < 1e-6 and abs(yaw) < 1e-6
    squat.update({"base_j_x": world_from_trunk[0, 3].item(), "base_j_y": world_from_trunk[1, 3].item(),
                  "base_j_z": world_from_trunk[2, 3].item(), "base_j_pitch": pitch, "base_j_roll": roll,
                  "base_j_yaw": yaw})
    deepest = torch.tensor([squat[j] for j in m.joint_names], dtype=torch.float64)
    assert hip_height_percent(m, deepest).item() == pytest.approx(0.0, abs=0.2)

    # The waist's pitch alone moves the hip point as the URDF has it.
    bent = home.clone()
    bent[_col(m, "waist_pitch_joint")] += 0.3
    change = hip_height(m, bent).item() - hip_height(m, home).item()
    assert change == pytest.approx(urdf_hip_height(bent) - urdf_hip_height(home), abs=1e-9)
    assert abs(change) > 1e3 * 1e-9


@needs_cuda
@needs_graspgenx
def test_the_t2_stands_balanced_at_home_and_the_centring_straightens_its_lean(world, monkeypatch):
    from cutamp.optimization.ik import projection
    from cutamp.optimization.ik.projection import gn_project_balanced
    from cutamp.optimization.objective.balance import (
        COM_TOL,
        fk_state,
        functional_stability_penalties,
        hand_poses,
        physical_support_centroid,
    )
    w, m = world, world.model
    q = w.q_init[None].clone()
    stances = world_stances(w, 1)
    penalty = functional_stability_penalties(w, {"q": q, "q@heading": q.new_zeros(len(q))}, {"q": stances})["q"]
    offset = fk_state(w, q, heading=0.0).robot_com[..., :2].reshape(2) - physical_support_centroid(stances, m.sole_box)[0]
    print(f"T2 home: CoM - support centroid = ({1e3 * offset[0].item():.1f}, {1e3 * offset[1].item():.1f}) mm; "
          f"balance penalty {penalty.item():.3g} (COM_TOL {COM_TOL:.3g})")
    assert penalty.item() <= COM_TOL
    # Reaching the left hand's own home pose, the centring straightens the trunk's lean toward upright.
    ip = _col(m, "base_j_pitch")
    out = gn_project_balanced(w, q, hand_poses(w, q, "left", heading=0.0), "left", stances=stances, heading=0.0)
    pitch = out[0, ip].item()
    print(f"T2 home to the left hand's home pose: base pitch {pitch:.6f} rad (home {m.home_lean[0]:.2f})")
    assert abs(pitch) < abs(pitch - m.home_lean[0])
    # With the centring patched out, the last level pulls the pitch to home's lean.
    monkeypatch.setattr(projection, "_centring_step",
                        lambda ja, jac, *_, **__: torch.zeros(jac.shape[0], jac.shape[-1], dtype=torch.float64,
                                                              device=jac.device))
    for start in (m.home_lean[0], 0.0):
        tilted = q.clone()
        tilted[0, ip] = start
        pitch = gn_project_balanced(w, tilted, hand_poses(w, q, "left", heading=0.0), "left", stances=stances, heading=0.0)[0, ip].item()
        print(f"no centring, from pitch {start:+.2f}: base pitch {pitch:.6f} rad")
        assert abs(pitch - m.home_lean[0]) <= 0.005


@needs_cuda
@needs_graspgenx
def test_a_posture_with_a_nan_joint_is_never_valid(world):
    # A NaN joint makes its row invalid and its path fail the gate's soles check, without raising.
    from curobo.types import JointState

    from cutamp.domain.constraints import FunctionalStability
    from cutamp.motion import motion_solver as ms
    from cutamp.optimization.loop.plan_result import final_rows
    from cutamp.stepping.stance import planar
    from cutamp.tests.conftest import clone_particles, default_checker, default_reducer, zero_step_plan

    w, names = world, list(world.model.joint_names)
    plan = zero_step_plan(w, seed=1, enable_visualizer=False)
    plan.refresh(plan.particles)
    reducer, checker = default_reducer(), default_checker()
    valid = [row.index for row in final_rows(plan, clone_particles(plan.particles), reducer, checker).rows]
    assert valid, "no row passes: the test needs one to spoil"
    row, key = valid[0], next(k for k in plan.block_of if plan._holds_hand(k))
    spoiled = clone_particles(plan.particles)
    with torch.no_grad():
        spoiled[key][row, names.index("left_knee_pitch_joint")] = math.nan
    after = [r.index for r in final_rows(plan, spoiled, reducer, checker).rows]
    assert after == [i for i in valid if i != row]
    with torch.no_grad():
        masks = checker.get_full_mask(plan(plan.rollout(spoiled), spoiled))
    assert not bool(masks[FunctionalStability.type][key][row])

    home = torch.tensor(world.model.home, device=w.device)
    frames = home.repeat(5, 1)
    frames[2, names.index("left_knee_pitch_joint")] = math.nan
    path = JointState(position=frames, velocity=torch.zeros_like(frames), acceleration=torch.zeros_like(frames),
                      joint_names=names)
    with pytest.raises(RuntimeError) as rejected:
        ms._supported_segment_gate(w, path, planar(w.stance_soles))
    assert rejected.value.check == "soles"


@needs_cuda
@needs_graspgenx
def test_the_ik_with_its_balanced_step_replayed_gives_the_eager_postures(world, monkeypatch):
    from cutamp.optimization.ik import projection
    from cutamp.optimization.ik.projection import gn_project_balanced
    from cutamp.optimization.objective.balance import hand_poses

    w = world
    monkeypatch.setattr(projection, "_STEP_GRAPHS", type(projection._STEP_GRAPHS)())  # this test's recordings only

    def solve(rows, refresh=False, arm="left"):
        q = w.q_init.expand(rows, -1).contiguous()
        target = hand_poses(w, q, arm, heading=0.0).clone()
        target[:, :3, 3] += torch.linspace(-0.12, 0.12, rows * 3, device=q.device).reshape(rows, 3)  # near and far
        return gn_project_balanced(w, q, target, arm, stances=world_stances(w, rows), iters=4, upright_last=refresh, heading=0.0)

    eager, eager_refresh, eager_right = solve(8), solve(8, refresh=True), solve(8, arm="right")
    assert not projection._STEP_GRAPHS  # a world without the planner's graphs solves eagerly
    monkeypatch.setattr(w, "cuda_graphs", True)
    assert torch.equal(solve(8), eager)  # replayed bit for bit
    assert len(projection._STEP_GRAPHS) == 2  # the step with the preference levels, and the last iteration's without
    assert torch.equal(solve(8), eager) and len(projection._STEP_GRAPHS) == 2  # a second call records nothing
    assert torch.equal(solve(8, arm="right"), eager_right) and len(projection._STEP_GRAPHS) == 2  # nor another arm's
    assert torch.equal(solve(8, refresh=True), eager_refresh)  # a refresh's last level is its own recording
    assert len(projection._STEP_GRAPHS) == 3  # its last iteration reuses the one above
    solve(4)  # another batch size records two more
    assert len(projection._STEP_GRAPHS) == 5
    monkeypatch.setattr(projection, "STEP_GRAPHS", 3)
    solve(2)  # past the most recordings kept, the least recently used are dropped
    assert len(projection._STEP_GRAPHS) == 3


@needs_cuda
@needs_graspgenx
def test_default_cost_checks_the_same_particle_at_each_fixed_stance_wrist(world):
    from cutamp.domain.domain import LeftPick, LeftPlace, RightPick
    from cutamp.optimization.loop.rollout import RolloutFunction
    from cutamp.optimization.objective.cost_function import CostFunction
    from cutamp.stepping.chart import chart_key
    from cutamp.tests.conftest import default_checker, default_reducer, fixed_stances

    dc, x = world.device_cfg, world.model.joint_names.index("base_j_x")
    home = world.q_init
    stance = {"sole_l": "sole0", "sole_r": "sole1", "q_stand": "left_q0"}  # the initial stance
    skeleton = [
        LeftPick.ground({"obj": "block3", "grasp": "g1", "q": "left_q1"} | stance),
        LeftPlace.ground({"obj": "block3", "grasp": "g1", "placement": "p1", "surface": "goal", "q": "left_q2"}
                         | stance),
        RightPick.ground({"obj": "block2", "grasp": "g2", "q": "right_q1"} | stance),
    ]
    particles = {"left_q0": home.repeat(4, 1), "right_q0": home.repeat(4, 1),
                 "p1": dc.to_device([.55, 0, .035, 0]).repeat(4, 1)}
    for name in ("g1", "g2"):
        particles[name] = dc.to_device([0, 0, 0, 1, 0, 0, 0]).repeat(4, 1)
    wrist_confs = ("left_q1", "left_q2", "right_q1")
    for i, name in enumerate(wrist_confs, start=1):
        q = home.repeat(4, 1)
        q[i, x] += .16  # the whole robot 16 cm ahead of its stance
        particles[name] = q.requires_grad_()
    for name in ("left_q0", "right_q0", *wrist_confs):
        particles[chart_key(name)] = home.new_zeros(4)

    rollout = RolloutFunction(skeleton, world)(particles)
    costs = CostFunction(skeleton, world)(rollout, particles, achieved_stances=fixed_stances(world, particles))
    comfort = {"FunctionalStability": costs["FunctionalStability"]}
    checker = default_checker()
    masks = checker.get_full_mask(comfort)["FunctionalStability"]
    mask = torch.stack([masks[name] for name in wrist_confs], 1)
    assert mask.tolist() == [[True, True, True], [False, True, True],
                             [True, False, True], [True, True, False]]
    assert checker.get_mask(comfort).tolist() == [True, False, False, False]
    reduced = default_reducer()(comfort)
    for i, grad in enumerate(torch.autograd.grad(reduced.sum(), [particles[n] for n in wrist_confs]), start=1):
        assert grad[i, x] > 0
        assert torch.count_nonzero(grad[mask[:, i - 1]]) == 0
