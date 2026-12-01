"""Balance on the T2: the lean is measured from home's trunk angle, not from vertical (the T2's home stands with the
trunk pitched 0.05 rad back), and the hip height is the pelvis's hip point carried through the waist's three joints
(``RobotModel.hip_chain``). On the T1, home's lean is zero and the chain is empty, so its numbers are what they were,
bit for bit."""

import math

import numpy as np
import pytest
import roma
import torch
import yourdfpy

from cutamp.optimization.ik.projection import _side_lean_row
from cutamp.optimization.objective.step_costs import forward_lean, plan_score, side_lean
from cutamp.robots import load_model
from cutamp.robots.model import hip_height, hip_height_percent, trunk_pose_from_q
from cutamp.robots.t1 import HIP_POINT_IN_TRUNK, REAL_LEGS
from cutamp.stepping.stance import stance_heading
from cutamp.tests import t2_scene
from cutamp.tests.conftest import needs_cuda, needs_graspgenx, world_stances
from cutamp.tests.test_t2_31dof_assets import T2, _build_module

# t2_scene's world fixtures: pytest finds a fixture by its name in the module.
_t2_world_slot, t2_world = t2_scene._t2_world_slot, t2_scene.t2_world


def _home_stance(m) -> torch.Tensor:
    """``[1, 2, 3]`` float64: the home stance from the model's own data, its home mid-sole and its soles
    ``cutamp.sole_y`` to each side, both facing +x."""
    from curobo.config_io import load_yaml
    block = load_yaml(str(m.cfg_path))["cutamp"]
    x, y = block["home_mid_sole"][0], block["sole_y"]
    return torch.tensor([[[x, y, 0.0], [x, -y, 0.0]]], dtype=torch.float64)


def _col(m, name: str) -> int:
    return m.joint_names.index(name)


# The base's side and forward lean, the IK's side lean row and the T1's hip height as e9a73c8 computes them
# (step_costs.side_lean and forward_lean, projection._side_lean_row, robots.t1.hip_height on HIP_POINT_IN_TRUNK):
# today's formulas frozen as the oracle that T1's numbers must still equal.
def _side_lean_row_then(q, cols, free, heading):
    f64 = torch.float64
    pitch, roll = cols
    p, r, h = q[:, pitch].to(f64), q[:, roll].to(f64), heading.to(f64)
    rows = torch.zeros(free.shape[0], 1, free.shape[1], device=free.device, dtype=f64)
    rows[:, 0, pitch] = -h.sin() * r.cos() * p.cos() * free[:, pitch].to(f64)
    rows[:, 0, roll] = (h.sin() * r.sin() * p.sin() - h.cos() * r.cos()) * free[:, roll].to(f64)
    return rows, (h.sin() * r.cos() * p.sin() + h.cos() * r.sin()).unsqueeze(-1)


def _side_lean_then(q, stance, model):
    p, r = q[..., model.joint_names.index("base_j_pitch")], q[..., model.joint_names.index("base_j_roll")]
    h = stance_heading(stance[..., 2].to(q))
    return -h.sin() * r.cos() * p.sin() + h.cos() * -r.sin()


def _forward_lean_then(q, stance, model):
    p, r = q[..., model.joint_names.index("base_j_pitch")], q[..., model.joint_names.index("base_j_roll")]
    h = stance_heading(stance[..., 2].to(q))
    return torch.atan2(h.cos() * r.cos() * p.sin() - h.sin() * r.sin(), r.cos() * p.cos())


def _hip_height_then(model, q):
    z, pitch, roll, yaw = (q[..., model.joint_names.index(f"base_j_{a}")] for a in ("z", "pitch", "roll", "yaw"))
    px, py, pz = HIP_POINT_IN_TRUNK
    sp, cp, sr, cr, sy, cy = pitch.sin(), pitch.cos(), roll.sin(), roll.cos(), yaw.sin(), yaw.cos()
    return z + px * (cp * sr * sy - sp * cy) + py * (sp * sy + cp * sr * cy) + pz * cp * cr


def test_the_t2s_home_scores_no_lean():
    m = load_model("t2")
    home, stance = torch.tensor(m.home, dtype=torch.float64)[None], _home_stance(m)
    assert side_lean(home, stance, m).abs().max() < 1e-12 and forward_lean(home, stance, m).abs().max() < 1e-12
    bowed = home.clone()
    bowed[0, _col(m, "base_j_pitch")] += 0.05
    assert forward_lean(bowed, stance, m).item() == pytest.approx(0.05, abs=1e-9)  # one unit, counted from home
    assert plan_score(torch.zeros(1), torch.zeros(1), forward_lean(home, stance, m).abs()).item() == 0.0


def test_t1s_lean_and_hip_height_are_bit_for_bit_what_they_were():
    m, n, dof = REAL_LEGS, 256, len(REAL_LEGS.joint_names)
    g = torch.Generator().manual_seed(0)
    cols = (_col(m, "base_j_pitch"), _col(m, "base_j_roll"))
    for dtype in (torch.float32, torch.float64):  # the planner's confs, and the IK rows' own precision
        q = ((torch.rand(n, dof, generator=g, dtype=torch.float64) * 2 - 1) * math.pi).to(dtype)
        stance = ((torch.rand(n, 2, 3, generator=g, dtype=torch.float64) * 2 - 1) * math.pi).to(dtype)
        assert torch.equal(side_lean(q, stance, m), _side_lean_then(q, stance, m))
        assert torch.equal(forward_lean(q, stance, m), _forward_lean_then(q, stance, m))
        assert torch.equal(hip_height(m, q), _hip_height_then(m, q))
        free = (torch.rand(n, dof, generator=g) > 0.2).to(dtype)
        heading = stance_heading(stance[..., 2])
        # With no home, and with T1's own (+0.0, +0.0), the form gn_project_balanced passes on the planning path.
        want = _side_lean_row_then(q, cols, free, heading)
        for got in (_side_lean_row(q, cols, free, heading), _side_lean_row(q, cols, free, heading, home=m.home_lean)):
            assert all(torch.equal(x, y) for x, y in zip(got, want))


def test_lean_rows_measure_from_home():
    m, n, home = REAL_LEGS, 64, (-0.05, 0.02)
    g = torch.Generator().manual_seed(0)
    cols = (_col(m, "base_j_pitch"), _col(m, "base_j_roll"))
    q = (torch.rand(n, len(m.joint_names), generator=g, dtype=torch.float64) * 2 - 1) * math.pi / 2
    free = (torch.rand(q.shape, generator=g) > 0.2).double()
    heading = (torch.rand(n, generator=g, dtype=torch.float64) * 2 - 1) * math.pi
    moved = q.clone()
    moved[:, cols[0]] -= home[0]
    moved[:, cols[1]] -= home[1]
    for got, want in zip(_side_lean_row(q, cols, free, heading, home=home), _side_lean_row(moved, cols, free, heading)):
        torch.testing.assert_close(got, want, atol=1e-12, rtol=0)


def test_the_t2s_hip_height_goes_through_the_waist():
    m, n = load_model("t2"), 64
    u = yourdfpy.URDF.load(str(T2 / "t2_planner.urdf"), load_meshes=False, build_scene_graph=True)
    build, waist = _build_module(), [joint for joint, _, _ in m.hip_chain]
    g = torch.Generator().manual_seed(0)
    q = torch.tensor(m.home, dtype=torch.float64).repeat(n, 1)
    for k, (name, low, high) in enumerate((("base_j_x", -1.0, 1.0), ("base_j_y", -1.0, 1.0), ("base_j_z", 0.3, 1.1),
                                           ("base_j_pitch", -0.8, 0.8), ("base_j_roll", -0.5, 0.5),
                                           ("base_j_yaw", -math.pi, math.pi),
                                           *((j, u.joint_map[j].limit.lower, u.joint_map[j].limit.upper) for j in waist))):
        q[:, _col(m, name)] = low + (high - low) * torch.rand(n, generator=g, dtype=torch.float64)

    def urdf_hip_height(row) -> float:
        """The midpoint of the two hip pitch links' origins, by yourdfpy, under the trunk's pose."""
        u.update_cfg({j: float(row[_col(m, j)]) if j in waist else 0.0 for j in u.actuated_joint_names})
        hip = sum(u.get_transform(f"{s}_hip_pitch_link", "trunk")[:, 3] for s in build.SIDES) / 2
        return float((trunk_pose_from_q(m, row).numpy() @ hip)[2])

    want = torch.tensor([urdf_hip_height(row) for row in q], dtype=torch.float64)
    torch.testing.assert_close(hip_height(m, q), want, atol=1e-9, rtol=0)
    # Differentiable through the waist, in q's own dtype: the IK and the balance cost scale the CoM's region by it.
    assert torch.autograd.gradcheck(lambda x: hip_height(m, x), q[:4].clone().requires_grad_())
    assert hip_height(m, q.float()).dtype == torch.float32

    home = torch.tensor(m.home, dtype=torch.float64)
    assert hip_height_percent(m, home).item() == pytest.approx(100.0, abs=0.2)
    # The deepest squat's leg joints, and the base that puts both soles on their home poses (test_t2_31dof_assets'
    # test_hip_point_and_heights): from the left sole's pose in the trunk at home and in the squat.
    pose = dict(zip(m.joint_names, m.home))
    squat = {**pose, **build.deepest_squat(build.build_urdf(), pose)}

    def sole_in_trunk(conf: dict) -> np.ndarray:
        """The left sole's pose in the trunk at ``conf`` (the sole frame: SOLE_OFFSET in the ankle roll link)."""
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

    # The waist's pitch alone moves the hip point (the trunk held), as the URDF has it; a point fixed in the trunk
    # would not move at all. 0.3 rad raises it 4.6 mm, far beyond the 1e-9 the two agree to.
    bent = home.clone()
    bent[_col(m, "waist_pitch_joint")] += 0.3
    change = hip_height(m, bent).item() - hip_height(m, home).item()
    assert change == pytest.approx(urdf_hip_height(bent) - urdf_hip_height(home), abs=1e-9)
    assert abs(change) > 1e3 * 1e-9


def test_trajopts_balance_cost_pushes_where_the_t2s_transfers_rocked_back():
    """cuRobo's hand transfers on the T2 carried the mass centre 61 to 67 mm behind the stance's centre, where the
    cost on the old keyframe region (the soles' outline less 25 mm, then its 20 mm band: 62.9 mm) had only begun. On
    the functional stability region at home's hip height the region ends 0.610 x 0.10791 = 0.0658251 m behind the
    centre, so the barrier starts at 45.8 mm: 40 mm behind is free, 55 mm behind costs (0.02 - 0.0108251)^2."""
    from types import SimpleNamespace

    from curobo.types import DeviceCfg

    from cutamp.optimization.objective.balance import ComOverAchievedStanceCost, ComOverStanceCostCfg

    m = load_model("t2")
    stance = _home_stance(m)[0].float()
    cfg = ComOverStanceCostCfg(weight=[1.0], device_cfg=DeviceCfg(device=torch.device("cpu")))
    cost = ComOverAchievedStanceCost(cfg, stance, m)
    com = torch.zeros(1, 2, 4)
    com[0, :, :2] = stance[:, :2].mean(0)
    com[0, 0, 0] -= 0.040
    com[0, 1, 0] -= 0.055
    home = torch.tensor(m.home, dtype=torch.float32)
    state = SimpleNamespace(cuda_robot_model_state=SimpleNamespace(robot_com=com),
                            joint_state=SimpleNamespace(position=home.expand(1, 2, -1)))
    expected = torch.tensor([0.0, (0.02 - 0.0108251) ** 2])
    torch.testing.assert_close(cost.forward(state)[0, :, 0], expected, rtol=1e-3, atol=1e-8)


@needs_cuda
@needs_graspgenx
def test_the_t2_stands_balanced_at_home_and_the_ik_leaves_its_lean(t2_world, monkeypatch):
    from cutamp.optimization.ik import projection
    from cutamp.optimization.ik.projection import gn_project_balanced
    from cutamp.optimization.objective.balance import (
        COM_TOL,
        _fk_state,
        compute_com_polygon_penalties,
        hand_poses,
        physical_support_centroid,
    )
    w, m = t2_world, t2_world.model
    q = w.q_init[None].clone()
    stances = world_stances(w, 1)
    penalty = compute_com_polygon_penalties(w, {"q": q}, {"q": stances})["q"]
    offset = _fk_state(w, q).robot_com[..., :2].reshape(2) - physical_support_centroid(stances, m.sole_box)[0]
    print(f"T2 home: CoM - support centroid = ({1e3 * offset[0].item():.1f}, {1e3 * offset[1].item():.1f}) mm; "
          f"balance penalty {penalty.item():.3g} (COM_TOL {COM_TOL:.3g})")
    assert penalty.item() <= COM_TOL
    # The left hand's own home pose: already reached, so every move the IK makes is a preference's. No level pulls the
    # trunk toward vertical, where the 0.05 rad back would be pulled out: the side lean is measured from home's lean and
    # the last level pulls every joint toward home. Home's CoM sits 14.5 mm behind the support's centre; the centring
    # takes it there, sharing the move among the joints by their weights, 6 mrad of it in the trunk's bend
    # (2026-11-30). So the pitch stays nearer home's lean than upright.
    ip = _col(m, "base_j_pitch")
    out = gn_project_balanced(w, q, hand_poses(w, q, "left"), "left", stances=stances)
    pitch = out[0, ip].item()
    print(f"T2 home to the left hand's home pose: base pitch {pitch:.6f} rad (home {m.home_lean[0]:.2f})")
    assert abs(pitch - m.home_lean[0]) < abs(pitch)
    # The last level pulls the pitch to home's lean: with the centring (the only move it shares) patched out, from
    # home's lean and from upright the pitch ends on home's lean within 0.005 rad (-0.0500 and -0.0486; -0.0036 from
    # upright with the last level zeroed, 2026-11-30).
    monkeypatch.setattr(projection, "_centring_step",
                        lambda ja, jac, *_, **__: torch.zeros(jac.shape[0], jac.shape[-1], dtype=torch.float64,
                                                              device=jac.device))
    for start in (m.home_lean[0], 0.0):
        tilted = q.clone()
        tilted[0, ip] = start
        pitch = gn_project_balanced(w, tilted, hand_poses(w, q, "left"), "left", stances=stances)[0, ip].item()
        print(f"no centring, from pitch {start:+.2f}: base pitch {pitch:.6f} rad")
        assert abs(pitch - m.home_lean[0]) <= 0.005


@needs_cuda
@needs_graspgenx
def test_position_only_ignores_the_hand_turn(t2_world):
    # Two targets 10 cm ahead of home's right hand, one turned 90 degrees about z: with the hand's turn free, the
    # settled postures are the same, and the hand is on the position within the checker's tolerance.
    from cutamp.optimization.ik.projection import settled_posture
    from cutamp.optimization.objective.balance import hand_poses
    from cutamp.optimization.objective.judging import IKTol
    from cutamp.tests.conftest import default_checker

    w = t2_world
    q, stances = w.q_init[None].clone(), world_stances(w, 1)
    ahead = hand_poses(w, q, "right")
    ahead[:, 0, 3] += 0.10
    turned = ahead.clone()
    turned[:, :3, :3] = roma.rotvec_to_rotmat(ahead.new_tensor([0.0, 0.0, math.pi / 2])) @ ahead[:, :3, :3]
    a, b = (settled_posture(w, q, target, "right", stances, position_only=True) for target in (ahead, turned))
    assert torch.equal(a, b)
    miss = (hand_poses(w, a, "right")[:, :3, 3] - ahead[:, :3, 3]).norm(dim=-1).item()
    print(f"position only: the hand {1e3 * miss:.2f} mm off")
    assert miss <= IKTol.from_checker(default_checker()).pos
    # Not vacuous: with the turn held, the two targets give two postures.
    assert not torch.equal(*(settled_posture(w, q, target, "right", stances) for target in (ahead, turned)))


#: A reach 25 cm ahead of home's right hand, in the world: one the T2 turns its trunk for (0.26 rad at its own weights,
#: 0.04 rad with the turn 100 times dearer, 2026-11-30), the hand on the target either way.
REACH = (0.25, 0.0, 0.0)


@needs_cuda
@needs_graspgenx
def test_a_replaced_models_weights_are_used(t2_world):
    # A copy of the world whose model weighs the trunk turn 100 times (swapped as t2_scene.no_step_world swaps the
    # model): the same reach turns the base less there, and the world's own model keeps its own weights after it.
    import copy
    import dataclasses
    import json

    from cutamp.optimization.ik.projection import settled_posture
    from cutamp.optimization.objective.balance import hand_poses

    w, m = t2_world, t2_world.model
    turn = json.loads((m.cfg_path.parent / "human_posture.json").read_text())["groups"]["base_yaw"]["joints"]
    weights = tuple(x * 100 if name in turn else x for name, x in zip(m.joint_names, m.posture_weights))
    heavy = copy.copy(w)
    heavy.robot_container = dataclasses.replace(w.robot_container,
                                                model=dataclasses.replace(m, posture_weights=weights))
    q, stances = w.q_init[None].clone(), world_stances(w, 1)
    target = hand_poses(w, q, "right")
    target[:, :3, 3] += target.new_tensor(REACH)
    first, second, third = (settled_posture(x, q, target, "right", stances, position_only=True) for x in (w, heavy, w))
    assert torch.equal(first, third)
    yaw = _col(m, "base_j_yaw")
    turned = [abs(p[0, yaw].item() - m.home[yaw]) for p in (first, second)]
    print(f"base yaw turned {turned[0]:.4f} rad, with the turn 100 times dearer {turned[1]:.4f} rad")
    assert turned[1] < turned[0]


@needs_cuda
@needs_graspgenx
def test_a_posture_with_a_nan_joint_is_never_valid(t2_world):
    # A NaN joint gives a NaN hip height, which balance.functional_limits reads as upright, its widest region (the
    # guard against a device-side assert). The row must still fail, and nothing may raise. The plan's starting
    # particles on the T2 (zero_step_plan) have a row that passes the planner's own check (final_rows: the constraint
    # checker on the plan's costs); with a NaN knee at its first pick or place it is no longer among the valid rows,
    # and its balance constraint (FunctionalStability) flags that posture. The motion's balance gate rejects a path
    # with a NaN frame by its own error (the soles' check, its first), not by a crash.
    from curobo.types import JointState

    from cutamp.domain.constraints import FunctionalStability
    from cutamp.motion import motion_solver as ms
    from cutamp.optimization.loop.plan_result import final_rows
    from cutamp.optimization.objective.judging import CostReducer
    from cutamp.robots.t1 import MOTION_INTERPOLATION_DT
    from cutamp.scripts.utils import default_constraint_to_mult
    from cutamp.stepping.stance import planar
    from cutamp.tests.conftest import clone_particles, default_checker, zero_step_plan

    w, names = t2_world, list(t2_world.model.joint_names)
    plan = zero_step_plan(w, enable_visualizer=False)
    reducer, checker = CostReducer(default_constraint_to_mult.copy()), default_checker()
    valid = [row.index for row in final_rows(plan, clone_particles(plan.particles), reducer, checker).rows]
    assert valid, "no starting row passes: the test needs one to spoil"
    row, key = valid[0], next(k for k in plan.gap_of if plan._holds_hand(k))
    spoiled = clone_particles(plan.particles)
    with torch.no_grad():
        spoiled[key][row, names.index("left_knee_pitch_joint")] = math.nan
    after = [r.index for r in final_rows(plan, spoiled, reducer, checker).rows]
    assert after == [i for i in valid if i != row]
    with torch.no_grad():
        masks = checker.get_full_mask(plan(plan.rollout(spoiled), spoiled))
    assert not bool(masks[FunctionalStability.type][key][row])

    home = torch.tensor(t2_world.model.home, device=w.device)
    frames = home.repeat(5, 1)
    frames[2, names.index("left_knee_pitch_joint")] = math.nan
    path = JointState(position=frames, velocity=torch.zeros_like(frames), acceleration=torch.zeros_like(frames),
                      joint_names=names)
    with pytest.raises(RuntimeError) as rejected:
        ms._supported_segment_gate(w, path, MOTION_INTERPOLATION_DT, planar(w.stance_soles))
    assert rejected.value.check == "soles"
