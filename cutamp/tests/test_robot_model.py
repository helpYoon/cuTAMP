"""The T2's model, its planning world, its motion planner and the motion stage's balance gate."""

import dataclasses
import functools
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from curobo.config_io import load_yaml
from curobo.types import DeviceCfg

from builders.robot_model import build_t2 as build
from cutamp.robots.curobo import model_frames
from cutamp.tests.conftest import (
    BLOCK_GRASPS,
    BOOSTER,
    T2,
    accepted,
    criteria_rows,
    hand_spheres_cpu,
    needs_cuda,
    needs_graspgenx,
    physical_support_margin,
    robot_yaml,
    row_is,
    stand_on_the_stance,
    straight_path,
    transitions,
)

#: The first and last joint positions of a floor-pick insert whose leg joints touch their limits.
FLOOR_INSERT_START = (
    0.05824710428714752, -0.07447327673435211, 0.5801569819450378, -2.0570414066314697, -0.09931093454360962,
    0.6974484324455261, 0.7028435468673706, -0.5443024635314941, 1.0427684783935547, -0.10515608638525009,
    0.32727664709091187, 0.6075491309165955, 0.2001943737268448, 0.20000000298023224, 1.2999999523162842, 0.0, 0.5,
    0.0, 0.0, 0.0, 0.493055522441864, 0.322013258934021, -0.5173340439796448, 1.8834255933761597, -0.2624014616012573,
    0.41839587688446045, 0.19490186870098114, -0.5854086875915527, 1.82747483253479, 0.4703662395477295,
    -0.06413242220878601, 0.12915436923503876, -0.5074636936187744, -0.09559600800275803, -0.15573346614837646)
FLOOR_INSERT_TARGET = (
    0.04359382390975952, -0.05196084454655647, 0.5696924924850464, -2.1551778316497803, -0.09934909641742706,
    0.7922354936599731, 0.8192098140716553, -0.44344595074653625, 1.0180472135543823, -0.10515608638525009,
    0.2873660922050476, 0.6075491309165955, 0.26564696431159973, 0.20000000298023224, 1.2999999523162842, 0.0, 0.5,
    0.0, 0.0, 0.0, 0.48945850133895874, 0.322013258934021, -0.5583662986755371, 1.922013521194458, -0.2826511859893799,
    0.46010762453079224, 0.264072448015213, -0.59690260887146, 1.8867466449737549, 0.4703662395477295,
    -0.016577258706092834, 0.13110794126987457, -0.46397921442985535, -0.06657664477825165, -0.12375742197036743)


def test_the_t2_carries_its_stepping_facts():
    from cutamp.robots import load_t2
    from cutamp.robots.model import StepFacts
    from cutamp.robots.t2 import T2_31DOF_DIR
    f, root = load_t2().step, Path(__file__).resolve().parents[2]
    assert isinstance(f, StepFacts)
    assert f.bundle == root / "models" / "t2_landing" / "landing-land-now-s1.pt"
    assert (f.step_set, f.reach_map) == (T2_31DOF_DIR / "step_set.npz", T2_31DOF_DIR / "t2-nominal-hand-map.npz")
    assert (f.x_max, f.y_range, f.travel, f.sole_gap, f.lag) == (0.43, (0.12, 0.58), (0.05, 0.80), 0.02, 2)
    assert f.yaw_range == (math.radians(-20.0), math.radians(100.0))
    assert all(p.is_file() for p in (f.bundle, f.step_set, f.reach_map))


def test_t2_model_is_the_generators_block():
    from cutamp.robots import load_t2
    m, block = load_t2(), robot_yaml()["cutamp"]
    assert m.name == "t2_31dof" and load_t2() is m
    assert (m.cfg_path, m.asset_root) == (T2 / "t2_31dof.yml", T2)
    assert m.joint_names == tuple(block["joint_order"]) and len(m.home) == 35 and m.home == tuple(block["home"])
    assert (m.base, m.left_arm, m.right_arm, m.body, m.legs) == (
        slice(0, 6), slice(6, 13), slice(13, 20), slice(20, 35), slice(23, 35))
    assert m.tool_frames == {"left": "left_grasp_link", "right": "right_grasp_link"}
    assert m.fingers_open == (1.57, 0.0, 0.35, 0.35, 0.35, 0.35)
    assert m.fingers_closed == (1.57, 0.72, 0.81, 0.81, 0.81, 0.81)
    assert m.finger_joints == {s: tuple(block["finger_joints"][s]) for s in ("left", "right")}
    assert m.home_lean == pytest.approx((-0.05, 0.0), abs=1e-12)
    assert m.support_link == "stance"
    assert m.sole_frames == tuple(block["sole_frames"]) == ("left_sole_link", "right_sole_link")
    assert m.sole_box == (0.21582, 0.081772) and m.foot_box == (0.21582, 0.081772, 0.075232)
    assert m.head_joints == ("aa_head_yaw_joint", "head_pitch_joint")
    assert len(m.hand_links["right"]) == 13
    assert m.hand_links["left"][:2] == ("left_wrist_roll_link", "left_base_link")
    assert np.shape(m.pad_sweeps["right"]) == (5, build.PAD_SWEEP_SAMPLES, 3)
    assert np.array_equal(m.pad_sweeps["left"], block["pad_sweeps"]["left"])
    assert m.hip_point == (0.0, 0.0, -0.090904) and [j[0] for j in m.hip_chain] == list(build.WAIST_JOINTS)
    assert m.hip_chain == tuple((name, tuple(xyz), tuple(axis)) for name, xyz, axis in block["hip_chain"])
    assert m.hip_heights == tuple(block["hip_heights"])
    assert m.sweep_volume == {s: T2 / f"sweep_volume_{s}.json" for s in ("left", "right")}  # one per hand
    assert m.mesh_root == BOOSTER / "robots" / "T2" / "T2_31dof_Revo2Hand"


def test_nominal_kinematics_reuses_parser_but_owns_spheres(monkeypatch, request):
    from dataclasses import replace

    from cutamp.robots import curobo, load_t2

    curobo._nominal_kinematics_cfg.cache_clear()
    request.addfinalizer(curobo._nominal_kinematics_cfg.cache_clear)
    model = replace(load_t2())
    parses = []

    def parse(cfg, *, device_cfg):
        parses.append(cfg)
        return SimpleNamespace(spheres=torch.ones(1, 4))

    monkeypatch.setattr(curobo.KinematicsCfg, "from_robot_yaml_file", parse)
    monkeypatch.setattr(curobo, "Kinematics",
                        lambda cfg, **kw: SimpleNamespace(config=cfg, joint_names=model.joint_names))
    device = DeviceCfg(device="cpu")
    first = curobo.get_kinematics(model, device)
    first.config.spheres.zero_()
    second = curobo.get_kinematics(model, device)
    assert len(parses) == 1 and torch.all(second.config.spheres == 1)
    curobo.get_kinematics(model, device, robot_cfg=curobo.curobo_cfg(model))
    assert len(parses) == 2


# ---- The T2's planning world ---------------------------------------------------------------------------------------


@needs_cuda
def test_a_t2_world_builds(world):
    from cutamp.problem.tamp_world import check_tamp_world_not_in_collision
    from cutamp.robots.curobo import curobo_cfg
    from cutamp.stepping.stance import planar, stance_joint_limits
    from cutamp.stepping.step_validation import foot_half_extents, payload_body_ids
    w, m = world, world.model
    assert w.tool_frame_for_arm("right") == "right_grasp_link"
    assert w.stance_soles[:, 2, 3].abs().max() < 1e-5                           # both soles on the floor, and flat
    assert (w.stance_soles[:, :3, :3] - torch.eye(3, device=w.device)).abs().max() < 1e-5
    for arm in ("left", "right"):
        assert w.hand_spheres(arm).shape == (26, 4)                             # the hand's 26 spheres
        torch.testing.assert_close(w.hand_spheres(arm).cpu(), hand_spheres_cpu(arm), atol=1e-5, rtol=0)
    kp = w.kinematics.kinematics_config
    assert len(payload_body_ids(w, kp, "left")) == kp.link_sphere_idx_map.numel() - 26
    assert foot_half_extents(m) == (0.10791, 0.040886, 0.037616)
    lower, upper = stance_joint_limits(planar(w.stance_soles), *w.joint_limits, model=m, heading=0.0)
    extra = load_yaml(str(m.cfg_path))["robot_cfg"]["kinematics"]["extra_links"]
    xy = lower.new_tensor([extra[f"base_link_{axis}"]["joint_limits"] for axis in "xy"])  # [axis, (lower, upper)]
    torch.testing.assert_close(lower[:2], xy[:, 0], atol=1e-6, rtol=0)
    torch.testing.assert_close(upper[:2], xy[:, 1], atol=1e-6, rtol=0)
    assert torch.equal(lower[2:], w.joint_limits[0, 2:]) and torch.equal(upper[2:], w.joint_limits[1, 2:])
    check_tamp_world_not_in_collision(w)
    # Each palm's home position lies on its own side of the robot.
    assert set(w.arm_home_ee_world) == {"left", "right"}
    assert all(isinstance(v, torch.Tensor) and v.shape == (3,) for v in w.arm_home_ee_world.values())
    assert w.arm_home_ee_world["left"][1] > 0 > w.arm_home_ee_world["right"][1]
    # Building the world leaves the robot's cached cuRobo config as the file has it.
    assert isinstance(curobo_cfg(m)["robot_cfg"]["kinematics"]["extra_links"]["base_link_pitch"], dict)


@needs_cuda
@needs_graspgenx
def test_t2_grasp_candidates_keep_the_thumb_rule(world):
    from cutamp.sampling.grasps import drop_grasps, pads_touch
    from cutamp.utils.common import grasp_7dof_to_mat4x4
    w, obj = world, "block3"
    mesh = w.get_object(obj).get_trimesh_mesh()  # the mesh in the object frame
    for arm in ("left", "right"):
        kept = w.grasp_candidates(obj, arm)
        given, gate, by_spheres, by_thumb = w.grasp_counts[(obj, arm)]
        assert given == 128 and gate <= given and by_spheres >= by_thumb == len(kept.grasps) > 0
        obj_from_G, G_from_tool = grasp_7dof_to_mat4x4(kept.grasps), w.tool_from_ee[w.tool_frame_for_arm(arm)]
        assert drop_grasps(obj_from_G, w.hand_spheres(arm), w.get_collision_spheres(obj), float(mesh.bounds[0, 2]),
                           G_from_tool=G_from_tool).all(), arm
        assert pads_touch(obj_from_G, torch.tensor(w.model.pad_sweeps[arm], dtype=torch.float64), mesh,
                          G_from_tool).all(), arm
        assert {"given": given, "spheres": by_spheres, "thumb": by_thumb} == BLOCK_GRASPS[arm], arm


@needs_cuda
def test_the_motion_planner_builds_and_plans_on_the_t2(world, planner):
    # From home, a 0.2 rad left elbow move plans and passes the balance gate.
    from curobo.types import JointState

    from cutamp.motion import motion_solver as ms
    from cutamp.stepping.stance import planar
    w, m = world, world.model
    names = list(m.joint_names)
    assert tuple(planner.kinematics.joint_names) == m.joint_names
    home = torch.tensor(m.home, device=w.device)
    goal = home.clone()
    goal[names.index("left_elbow_pitch_joint")] += 0.2
    start = JointState.from_position(home[None], joint_names=names)
    result = ms._plan_arm_to_conf(planner, goal, start, disable_obstacle=None, ground_op="left elbow pitch",
                                  around=straight_path(start, goal))
    path = result.get_interpolated_plan()
    stats = ms._supported_segment_gate(w, path, planar(w.stance_soles))  # or raises
    assert stats["com_min_margin"] >= 0 and stats["zmp_min_margin"] >= 0


@needs_cuda
def test_the_motion_solver_uses_the_t2s_tool_frames(world, planner):
    # A straight segment's hand row, a held object's spheres and its pose along a path use the arm's tool frame.
    from curobo.types import JointState, ToolPoseCriteria

    from cutamp.motion import motion_solver as ms
    w, dc = world, planner.device_cfg
    home = JointState.from_position(w.q_init.reshape(1, -1), joint_names=list(w.model.joint_names))
    for arm, obj in (("left", "block3"), ("right", "block2")):
        frame = w.tool_frame_for_arm(arm)
        with ms._line_motion(planner, frame=frame):
            assert row_is(criteria_rows(planner), frame, ToolPoseCriteria.linear_motion(axis="x", device_cfg=dc))
        tracked = ToolPoseCriteria.track_position_and_orientation(non_terminal_scale=0.0, device_cfg=dc)
        assert row_is(criteria_rows(planner), frame, tracked)
        world_from_obj = w.get_object_pose(obj)
        ms._attach_object(planner, w, obj, world_from_obj, home, arm)
        try:
            kp = planner.attachment_manager.kinematics_params
            idx = kp.get_sphere_index_from_link_name(ms._ATTACH_LINK_FOR_ARM[arm])
            idx = idx[kp.link_spheres[0, idx, 3] > 0]
            spheres = planner.kinematics.compute_kinematics(home).robot_spheres.view(-1, 4)[idx]
            assert float((spheres[:, :3].mean(0) - world_from_obj[:3, 3]).norm()) < 0.01, arm  # on the block
            world_from_tool = (planner.kinematics.compute_kinematics(home).tool_poses.get_link_pose(frame)
                               .get_matrix()[0])
            world_from_G = world_from_tool @ torch.linalg.inv(w.tool_from_ee[frame])
            held = {arm: (obj, torch.linalg.inv(world_from_G) @ world_from_obj)}
            # 1e-3 allows for TF32 matmul rounding
            torch.testing.assert_close(ms._held_obj_poses(w, held, home)[arm][1][0], world_from_obj,
                                       atol=1e-3, rtol=0)
        finally:
            ms._detach_object(planner, obj, arm)


@needs_cuda
def test_the_fallback_holds_the_t2s_soles_as_after_a_step(world):
    # The cuRobo fallback holds the soles on the start stance as firmly as on a stance a step reaches.
    from curobo.types import ToolPoseCriteria

    from cutamp.motion.step_preview import PredictedSteppedMotion, sole_tracking_scale
    from cutamp.stepping.step_validation import StepStateAdapter
    from cutamp.tests.conftest import landing_predictor
    adapter = StepStateAdapter(landing_predictor(world.model.step.bundle), world.model)
    motion = PredictedSteppedMotion([], {}, {}, adapter, world, None, {})
    motion.build_collision_checker()
    planner = motion.fallback_planner({}, {})
    held = ToolPoseCriteria.track_position_and_orientation(non_terminal_scale=sole_tracking_scale({}),
                                                            device_cfg=planner.device_cfg)
    rows = criteria_rows(planner)
    assert rows and all(row_is(rows, frame, held) for frame in world.model.sole_frames)


@needs_cuda
def test_the_direct_path_keeps_legs_on_their_limits_inside_them(world, monkeypatch):
    # The floor insert's direct path keeps its leg joints within their limits and fails only the gate's mass centre.
    from curobo.types import JointState

    from cutamp.motion import motion_solver as ms
    from cutamp.robots.curobo import MOTION_INTERPOLATION_DT, get_kinematics
    from cutamp.stepping.stance import planar
    w, m, dt = world, world.model, MOTION_INTERPOLATION_DT
    names = list(m.joint_names)
    lower, upper = w.strip_heading(w.kinematics.get_joint_limits().position)  # the motion stage's limits
    start, target = (torch.tensor(q, device=w.device) for q in (FLOOR_INSERT_START, FLOOR_INSERT_TARGET))
    hip, ankle = names.index("right_hip_roll_joint"), names.index("left_ankle_pitch_joint")
    assert float(start[hip]) == float(target[hip]) == float(upper[hip])
    assert float(target[ankle]) in (float(lower[ankle]), float(upper[ankle]))
    stance = planar(w.stance_soles)
    path = ms._direct_supported_path(JointState.from_position(start[None], joint_names=names), target,
                                     w.kinematics_jac, m, dt, world=w, stance=stance, heading=0.0)
    with pytest.raises(RuntimeError) as rejected:  # the soles' check runs first and passes
        ms._supported_segment_gate(w, path, stance)
    assert rejected.value.check == "com"
    ms._check_torques(w, path)  # or raises
    # stubs out collisions, since this world's scene is not the floor scene
    monkeypatch.setattr(ms, "_motion_collisions", lambda planner, world, self_collision, q, dt: (
        torch.zeros(len(q), dtype=torch.bool, device=q.device),) * 2)
    planner = SimpleNamespace(kinematics=get_kinematics(m, w.device_cfg))  # heading joint locked
    ms._check_supported_path_geometry(planner, w, None, path, dt)  # or raises
    ms._check_path_rates(planner, path)  # or raises


@needs_cuda
def test_a_direct_path_whose_mass_centre_leaves_the_region_is_not_stretched(world, monkeypatch):
    # The floor insert, whose mass centre starts outside the region, keeps its speed-limit timing and fails the gate.
    from curobo.types import JointState

    from cutamp.motion import motion_solver as ms
    from cutamp.optimization.objective import balance
    from cutamp.robots.curobo import MOTION_INTERPOLATION_DT
    from cutamp.stepping.stance import planar
    w, m, dt = world, world.model, MOTION_INTERPOLATION_DT
    stance = planar(w.stance_soles)
    start, target = (torch.tensor(q, device=w.device) for q in (FLOOR_INSERT_START, FLOOR_INSERT_TARGET))
    js = JointState.from_position(start[None], joint_names=list(m.joint_names))
    kept = ms._direct_supported_path(js, target, w.kinematics_jac, m, dt, world=w, stance=stance, heading=0.0)
    monkeypatch.setattr(balance, "least_balanced_time_scale", lambda *args, **kwargs: 1.0)  # the speed-limit path
    plain = ms._direct_supported_path(js, target, w.kinematics_jac, m, dt, world=w, stance=stance, heading=0.0)
    for field in ("position", "velocity", "acceleration", "jerk"):
        assert torch.equal(getattr(kept, field), getattr(plain, field)), field
    with pytest.raises(RuntimeError) as rejected:
        ms._supported_segment_gate(w, kept, stance)
    assert rejected.value.check == "com"


DIRECT_PATHS = Path(__file__).parent / "fixtures/t2_direct_paths.json"


def _direct_request(world, name):
    """Returns ``(start state, target, stance)`` of the captured direct-path request ``name`` on ``world``'s device."""
    from curobo.types import JointState

    case = json.loads(DIRECT_PATHS.read_text())[name]
    start, target, stance = (torch.tensor(case[k], device=world.device) for k in ("start", "target", "stance"))
    rest = [torch.tensor(case[k], device=world.device)[None] if k in case else torch.zeros_like(start)[None]
            for k in ("velocity", "acceleration")]
    return JointState(start[None], *rest, joint_names=list(world.model.joint_names)), target, stance.reshape(2, 3)


def _stepped_stance_kinematics(world, stance):
    """Returns a Jacobian kinematics with the joint limits the motion stage gives a stance a step reached."""
    import copy

    from curobo.kinematics import Kinematics

    from cutamp.motion.step_preview import set_stance_base_limits
    from cutamp.robots.curobo import get_kinematics, curobo_cfg

    cfg = copy.deepcopy(curobo_cfg(world.model))
    kin = cfg["robot_cfg"]["kinematics"]
    set_stance_base_limits(kin, stance.tolist(), model=world.model, heading=0.0)
    kin["cspace"]["position_limit_clip"] = [0.0] * len(kin["cspace"]["joint_names"])
    return Kinematics(get_kinematics(world.model, world.device_cfg, robot_cfg=cfg).config, compute_com=True,
                      compute_jacobian=True)


@needs_cuda
def test_a_floor_bow_the_legs_cannot_follow_bends_the_trunk_and_keeps_the_soles(world):
    # A deep floor bow's direct path, corrected with the trunk and the legs, keeps its soles and passes the gate.
    from cutamp.motion import motion_solver as ms
    from cutamp.robots.curobo import MOTION_INTERPOLATION_DT
    w, m, dt = world, world.model, MOTION_INTERPOLATION_DT
    js, target, stance = _direct_request(w, "floor_bow")
    kin = _stepped_stance_kinematics(w, stance)
    # The joint limits match the fixture's.
    ran = torch.tensor(json.loads(DIRECT_PATHS.read_text())["floor_bow"]["limits"], device=w.device)
    torch.testing.assert_close(kin.get_joint_limits().position, ran)
    path = ms._direct_supported_path(js, target, kin, m, dt, world=w, stance=stance, heading=0.0)
    stats = ms._supported_segment_gate(w, path, stance)  # or raises
    assert stats["com_min_margin"] >= 0 and stats["zmp_min_margin"] >= 0
    q = path.position
    legs = list(range(len(m.joint_names))[m.legs])
    lower, upper = kin.get_joint_limits().position[:, legs]
    assert not (((q[:, legs] - lower).abs() < 1e-4) | ((q[:, legs] - upper).abs() < 1e-4)).any()  # none on a limit
    torch.testing.assert_close(q[0], js.position[0])
    torch.testing.assert_close(path.velocity[0], js.velocity[0])
    torch.testing.assert_close(q[-1], target)
    torch.testing.assert_close(path.velocity[-1], torch.zeros_like(target))


@needs_cuda
def test_a_floor_bow_given_more_time_keeps_its_soles(world, monkeypatch):
    # A floor bow slowed for its ZMP is resampled on more frames and keeps its soles on the stance.
    from cutamp.motion import motion_solver as ms
    from cutamp.optimization.objective import balance
    from cutamp.robots.curobo import MOTION_INTERPOLATION_DT
    w, m, dt = world, world.model, MOTION_INTERPOLATION_DT
    js, target, stance = _direct_request(w, "floor_bow")
    kin = _stepped_stance_kinematics(w, stance)
    fast = ms._direct_supported_path(js, target, kin, m, dt, world=w, stance=stance, heading=0.0)
    monkeypatch.setattr(balance, "least_balanced_time_scale", lambda *args, **kwargs: 1.5)
    path = ms._direct_supported_path(js, target, kin, m, dt, world=w, stance=stance, heading=0.0)
    assert len(path.position) == 1 + math.ceil(1.5 * (len(fast.position) - 1))
    assert ms._soles_on_stance(w, model_frames(w.model, path), stance)


@needs_cuda
@pytest.mark.parametrize("name", ["floor_bow", "bow_off_balance", "raised_reach"])
def test_a_direct_path_keeps_its_mass_centre_on_the_line_between_its_ends(world, name):
    # The direct path holds the mass centre on the straight line between its ends at the minimum-jerk share of the way.
    from cutamp.motion import motion_solver as ms
    from cutamp.robots.curobo import MOTION_INTERPOLATION_DT
    w, m, dt = world, world.model, MOTION_INTERPOLATION_DT
    js, target, stance = _direct_request(w, name)
    kin = w.kinematics_jac if name == "raised_reach" else _stepped_stance_kinematics(w, stance)
    path = ms._direct_supported_path(js, target, kin, m, dt, world=w, stance=stance, heading=0.0)
    com = kin.compute_kinematics(w.joint_state(path.position.contiguous(), heading=0.0, kin=kin))
    com = com.robot_com[..., :2].reshape(len(path.position), 2)
    t = torch.linspace(0, 1, len(com), device=com.device, dtype=com.dtype)[:, None]
    line = torch.lerp(com[:1], com[-1:], t.pow(3) * (10 - 15 * t + 6 * t.square()))
    inner = ((t > 0.08) & (t < 0.92)).reshape(-1)  # the correction is tapered off over 8% of the path at each end
    assert float((com - line)[inner].abs().max()) < 1e-4  # metres, the correction's stopping tolerance
    assert float((com - line).norm(dim=-1).max()) < 2e-3
    assert ms._soles_on_stance(w, model_frames(w.model, path), stance)
    torch.testing.assert_close(path.position[0], js.position[0])
    torch.testing.assert_close(path.position[-1], target)


@needs_cuda
def test_a_bow_whose_mass_centre_left_the_region_on_the_way_passes_the_balance_check(world):
    # A bow whose joint curve leaves the region passes the gate once its mass centre follows the line between its ends.
    from cutamp.motion import motion_solver as ms
    from cutamp.robots.curobo import MOTION_INTERPOLATION_DT
    w, m, dt = world, world.model, MOTION_INTERPOLATION_DT
    js, target, stance = _direct_request(w, "bow_off_balance")
    kin = _stepped_stance_kinematics(w, stance)
    ran = torch.tensor(json.loads(DIRECT_PATHS.read_text())["bow_off_balance"]["limits"], device=w.device)
    torch.testing.assert_close(kin.get_joint_limits().position, ran)
    stats = ms._supported_segment_gate(w, ms._direct_supported_path(js, target, kin, m, dt, world=w, stance=stance, heading=0.0),
                                       stance)  # or raises
    assert stats["com_min_margin"] >= 0 and stats["zmp_min_margin"] >= 0


# ---- The floor's push in trajopt and the balance gate ----------------------------------------------------------------

DT = 0.025  # the hand-built segments' frame spacing, s


def _ramp(world, moves, T):
    """Returns the rest-to-rest min-jerk move ``moves`` from home over ``T`` s, sampled every DT s, as a JointState."""
    from curobo.types import JointState
    names = list(world.model.joint_names)
    n = int(round(T / DT)) + 1
    u = torch.linspace(0.0, T, n, dtype=torch.float64, device=world.device) / T
    p, v, a = (x.float() for x in (10 * u**3 - 15 * u**4 + 6 * u**5, (30 * u**2 - 60 * u**3 + 30 * u**4) / T,
                                   (60 * u - 180 * u**2 + 120 * u**3) / T**2))
    pos = torch.tensor(world.model.home, device=world.device).repeat(n, 1)
    vel, acc = torch.zeros_like(pos), torch.zeros_like(pos)
    for name, delta in moves.items():
        j = names.index(name)
        pos[:, j] += delta * p
        vel[:, j], acc[:, j] = delta * v, delta * a
    return JointState(position=pos, velocity=vel, acceleration=acc, joint_names=names)


def _transition_torques(tm, js) -> torch.Tensor:
    """Returns the ``[T, dof]`` torques the trajopt transition ``tm`` computes at ``js``'s frames, in batch chunks."""
    from curobo.types import JointState
    js = js.reorder(list(tm.joint_names))
    b, h = tm.robot_model._batch, tm.robot_model._horizon
    assert b * h <= tm.robot_dynamics._tau_buffer.shape[0]  # the chunk fits Dynamics' buffers
    q, v, a = (x.reshape(-1, x.shape[-1]) for x in (js.position, js.velocity, js.acceleration))
    out = []
    for start in range(0, q.shape[0], b * h):
        idx = (start + torch.arange(b * h, device=q.device)) % q.shape[0]
        chunk = JointState(position=q[idx].view(b, h, -1), velocity=v[idx].view(b, h, -1),
                           acceleration=a[idx].view(b, h, -1), jerk=torch.zeros_like(q[idx]).view(b, h, -1),
                           joint_names=list(tm.joint_names))
        tau = tm.compute_augmented_state(chunk).joint_torque.reshape(b * h, -1)
        out.append(tau[: q.shape[0] - start].clone())
    return torch.cat(out)


@needs_cuda
def test_static_home_torques(world):
    # At rest at home the knees and ankles carry the robot and the base joints carry nothing.
    names = list(world.model.joint_names)
    torques = world.segment_torques
    tau = torques(_ramp(world, {}, 2 * DT), heading=0.0)  # 3 frames of home at rest
    assert tau.shape == (3, len(names)) and torques.effort.shape == (len(names),)
    for side in ("left", "right"):
        knee, ankle = tau[:, names.index(f"{side}_knee_pitch_joint")], tau[:, names.index(f"{side}_ankle_pitch_joint")]
        assert float((knee + 0.60).abs().max()) <= 0.05, knee
        assert float((ankle - 5.66).abs().max()) <= 0.05, ankle
    assert float(tau[:, world.model.base].abs().max()) <= 0.05


@needs_cuda
def test_planner_hooks_every_trajopt_transition(world, planner):
    # Every trajopt transition, the metrics ones included, carries the floor's push.
    hooked = transitions(planner)
    assert len(hooked) >= 4
    assert all("compute_augmented_state" in vars(tm) and tm.robot_model.compute_com for tm in hooked)
    assert all("compute_augmented_state" not in vars(tm) for r in planner.ik_solver.get_all_rollout_instances()
               for tm in (r.transition_model, r.metrics_transition_model))
    # The trajopt CoM cost finds its support frame among the planner's tool poses.
    assert "stance" in planner.trajopt_solver.tool_frames
    assert all("stance" in tm.robot_model.tool_frames for tm in hooked)
    names = list(planner.trajopt_solver.joint_names)
    base = [names.index(j) for j in world.model.joint_names[world.model.base]]
    rest = _ramp(world, {}, 2 * DT)
    loads = [float(_transition_torques(tm, rest)[:, base].abs().max()) for tm in hooked]
    assert max(loads) <= 0.05, loads


@needs_cuda
def test_trajopt_success_test_leaves_torque_to_the_gate(planner):
    # trajopt's success test bounds position, speed, acceleration and jerk but leaves torque to the gate.
    ts = planner.trajopt_solver
    tests = [ts.metrics_rollout, ts.additional_metrics_rollouts["interpolated_rollout"]]
    for r in tests:
        weight = r.metrics_constraint_manager.get_cost("cspace").config.weight  # position, vel, acc, jerk, torque
        assert float(weight[4]) == 0.0 and float(weight[:4].min()) > 0.0, r.rollout_instance_name
    for r in ts.optimizer_rollouts:
        assert float(r.cost_manager.get_cost("cspace").config.weight[4]) > 0.0


@needs_cuda
def test_trajopt_weighs_self_collision_as_scene_collision(planner):
    for r in planner.trajopt_solver.optimizer_rollouts:
        costs = r.constraint_manager
        weights = {name: float(costs.get_cost(name)._weight) for name in ("self_collision", "scene_collision")}
        assert weights == {"self_collision": 1e5, "scene_collision": 1e5}, r.rollout_instance_name


def _plan_reach(world, plan, planner):
    """Returns a planned home-to-reach segment for the first pick conf of ``plan`` that plans."""
    from curobo.types import JointState
    from cutamp._curobo_internals import reset_planner
    from cutamp.motion.motion_solver import _plan_arm_to_conf
    skeleton, particles = plan
    op = next(op for op in skeleton if op.operator.metadata.action_type == "pick")
    obj, conf = op.values[0], op.values[-1]
    names = list(world.model.joint_names)
    home = torch.tensor(world.model.home, device=world.device)
    start = JointState.from_position(home[None], joint_names=names)
    # Resets the planner so every test plans from the same fresh state.
    reset_planner(planner)
    for q in particles[conf][accepted(world, plan, conf)][:8]:  # up to 8 reaches the IK check accepts
        try:
            return _plan_arm_to_conf(planner, q, start, disable_obstacle=obj, ground_op=op,
                                     around=straight_path(start, q))
        except RuntimeError:
            continue
    raise AssertionError("no reach planned from home")


@needs_cuda
def test_a_plans_zmp_pull_starts_at_its_shallower_end_postures_depth(world, zero_plan, planner):
    # trajopt's ZMP pull is referenced to the depth of the shallower end posture's mass centre inside the region.
    from curobo.types import JointState
    from cutamp.optimization.objective.balance import functional_margins
    from cutamp.stepping.stance import planar

    plan = planner.kinematics.get_active_js(_plan_reach(world, zero_plan, planner).get_interpolated_plan())
    q = model_frames(world.model, plan).position[[0, -1]]
    ends = JointState(position=q, velocity=torch.zeros_like(q), acceleration=torch.zeros_like(q),
                      joint_names=list(world.model.joint_names))
    com, _ = functional_margins(world, ends, planar(world.stance_soles), heading=0.0)
    assert float(com[1]) < float(com[0])
    assert float(planner.zmp_ends_depth) == pytest.approx(float(com.min()), abs=2e-4)


@needs_cuda
def test_segment_torques_equal_trajopt_s(world, zero_plan, planner):
    # On a planned segment, the gate's torques equal those every trajopt transition computes.
    names = list(world.model.joint_names)
    plan = planner.kinematics.get_active_js(_plan_reach(world, zero_plan, planner).get_interpolated_plan())
    tau = world.segment_torques(plan, heading=0.0)
    assert tau.shape == (plan.position.shape[-2], len(names))
    assert float(tau[:, world.model.body].abs().max()) > 1.0  # the legs carry the robot, so the match is not vacuous
    for tm in transitions(planner):
        torch.testing.assert_close(_transition_torques(tm, plan), tau, atol=1e-3, rtol=0)


@needs_cuda
def test_planned_torques_equal_segment_torques(world, zero_plan, planner):
    # The torques trajopt computed inside its replayed CUDA graphs equal the gate's torques on the same frames.
    from curobo.types import JointState
    _plan_reach(world, zero_plan, planner)
    ts = planner.trajopt_solver
    names = list(world.model.joint_names)
    interpolated = ts.additional_metrics_rollouts["interpolated_rollout"]
    executors = {"metrics": ts.metrics_rollout._compute_metrics_from_action_executor,
                 "interpolated": interpolated._compute_metrics_from_state_executor}
    for label, executor in executors.items():
        assert executor._graph is not None, label  # captured, so the plan's last call replayed it
        state = executor._graph_output[0].state
        js, columns = state.joint_state, list(state.joint_state.joint_names)
        n = len(columns)
        frames = JointState(position=js.position.reshape(-1, n), velocity=js.velocity.reshape(-1, n),
                            acceleration=js.acceleration.reshape(-1, n), joint_names=columns)
        tau = world.segment_torques(frames, heading=0.0)
        planned = state.joint_torque.reshape(-1, n)[:, [columns.index(j) for j in names]]
        assert float(tau[:, world.model.body].abs().max()) > 1.0, label  # the legs carry the robot
        torch.testing.assert_close(planned, tau, atol=1e-3, rtol=0, msg=lambda m: f"{label}: {m}")


def _stood(world, moves) -> torch.Tensor:
    """Returns home moved by ``moves``, with the base re-solved so both soles stay on the stance."""
    names, q = list(world.model.joint_names), torch.tensor(world.model.home, device=world.device)
    for name, delta in moves.items():
        q[names.index(name)] += delta
    return stand_on_the_stance(world, q[None], *world.joint_limits)[0]


def _there_and_back(world, moves, T, eps=0.01):
    """Returns ``moves`` from home out and back over ``T`` s as sin^4(pi t / T), the base re-solved to keep the soles
    on the stance."""
    from curobo.types import JointState
    names = list(world.model.joint_names)
    home = torch.tensor(world.model.home, device=world.device, dtype=torch.float64)

    def at(t):
        q = home.repeat(len(t), 1)
        for name, delta in moves.items():
            q[:, names.index(name)] += delta * torch.sin(math.pi * (t / T).clamp(0.0, 1.0)).pow(4)
        return q

    n = int(round(T / DT)) + 1
    t = torch.linspace(0.0, T, n, dtype=torch.float64, device=world.device)
    stood = stand_on_the_stance(world, torch.cat([at(t - eps), at(t), at(t + eps)]).float(), *world.joint_limits)
    before, q, after = stood.double().split(n)
    return JointState(position=q.float(), velocity=((after - before) / (2 * eps)).float(),
                      acceleration=((after - 2 * q + before) / eps**2).float(), joint_names=names)


class _Retract:
    """A right-hand retract to the particle's ``q_end``, as solve_curobo reads a ground op."""
    operator = SimpleNamespace(metadata=SimpleNamespace(arm="right", action_type="retract"))
    values, name = ("q_end",), "Retract(right)"

    def __str__(self):
        return self.name


def _retract(world, planner, start, conf, monkeypatch):
    """Returns solve_curobo's ``(plans, metrics)`` for a right-hand retract from ``start`` to ``conf``."""
    from cutamp.motion import motion_solver as ms
    from cutamp.stepping.chart import chart_key
    from cutamp.stepping.stance import planar
    from cutamp.utils.timer import TorchTimer

    monkeypatch.setattr(ms, "_motion_collisions", lambda planner, world, self_collision, q, dt: (
        torch.zeros(len(q), dtype=torch.bool, device=q.device),) * 2)
    motion = SimpleNamespace(inputs={}, stance=planar(world.stance_soles), kinematics=planner.kinematics,
                             check_supported_start=lambda: None, fallback_planner=lambda poses, held: planner,
                             build_collision_checker=lambda: None)
    particle = {"left_q0": start, chart_key("left_q0"): 0.0, "q_end": conf, chart_key("q_end"): 0.0}
    return ms.solve_curobo([_Retract()], particle, world, TorchTimer(), ik_tol=None, step_motion=motion)


@functools.lru_cache(maxsize=1)
def _planner_urdf():
    """Returns t2_planner.urdf as yourdfpy parses it, without a scene graph."""
    import yourdfpy
    return yourdfpy.URDF.load(str(T2 / "t2_planner.urdf"), load_meshes=False, build_scene_graph=False,
                              build_collision_scene_graph=False, load_collision_meshes=False)


def _reference_zmp(model, q_of_t, t, h=1e-4, g=9.81):
    """Returns ``(zmp_xy, com_xy)`` at time ``t`` of ``q_of_t`` from float64 first-principles multibody dynamics."""
    from trimesh.transformations import rotation_matrix

    from cutamp.robots.model import trunk_pose_from_q
    u = _planner_urdf()
    joint_to = {j.child: j for j in u.robot.joints}
    assert {j.type for j in u.robot.joints} == {"fixed", "revolute"}
    (root,) = {link.name for link in u.robot.links} - set(joint_to)  # "world", whose fixed joint carries the trunk
    locked = robot_yaml()["robot_cfg"]["kinematics"]["lock_joints"]
    links = [(n, link.inertial) for n, link in u.link_map.items() if link.inertial is not None and link.inertial.mass]
    m = np.array([i.mass for _, i in links])
    com = np.stack([i.origin[:3, 3] for _, i in links])                                     # in the link frame
    inertia = np.stack([i.origin[:3, :3] @ i.inertia @ i.origin[:3, :3].T for _, i in links])  # about the link's CoM

    def poses(q, frames):
        value = {**locked, **dict(zip(model.joint_names, q.tolist()))}
        value.update({j.name: j.mimic.multiplier * value[j.mimic.joint] + j.mimic.offset
                      for j in u.robot.joints if j.mimic is not None})
        X = {root: trunk_pose_from_q(model, q).numpy()}  # the root-trunk joint is the identity

        def pose(link):
            if link not in X:
                j = joint_to[link]
                motion = rotation_matrix(value[j.name], j.axis) if j.type == "revolute" else np.eye(4)
                X[link] = pose(j.parent) @ (np.eye(4) if j.origin is None else j.origin) @ motion
            return X[link]

        return np.stack([pose(f) for f in frames])

    def state(tau):
        X = poses(q_of_t(t + tau), [n for n, _ in links])
        return np.einsum("lij,lj->li", X[:, :3, :3], com) + X[:, :3, 3], X[:, :3, :3]

    st = {k: state(k * h) for k in (-2, -1, 0, 1, 2)}
    x = st[0][0]
    a = (st[1][0] - 2 * x + st[-1][0]) / h**2

    def spin(k):
        W = (st[k + 1][1] - st[k - 1][1]) / (2 * h) @ st[k][1].transpose(0, 2, 1)
        w = 0.5 * np.stack([W[:, 2, 1] - W[:, 1, 2], W[:, 0, 2] - W[:, 2, 0], W[:, 1, 0] - W[:, 0, 1]], -1)
        return np.einsum("lij,ljk,lmk,lm->li", st[k][1], inertia, st[k][1], w).sum(0)

    dL = (spin(1) - spin(-1)) / (2 * h)
    f = m * (g + a[:, 2])
    zmp = np.array([(f * x[:, 0] - m * x[:, 2] * a[:, 0]).sum() - dL[1],
                    (f * x[:, 1] - m * x[:, 2] * a[:, 1]).sum() + dL[0]]) / f.sum()
    return zmp, (m[:, None] * x).sum(0)[:2] / m.sum()


@needs_cuda
def test_zmp_matches_multibody_reference(world):
    # On a whole-body lean, the gate's CoM and ZMP match a float64 first-principles reference at every frame.
    from cutamp.optimization.objective.balance import com_zmp_in_support, support_pose
    names, T = list(world.model.joint_names), 0.6
    home = torch.tensor(world.model.home, dtype=torch.float64)
    end = _stood(world, {"waist_pitch_joint": -0.5, "waist_yaw_joint": 0.4, "left_knee_pitch_joint": 0.3,
                         "right_knee_pitch_joint": 0.3, "left_ankle_pitch_joint": -0.15,
                         "right_ankle_pitch_joint": -0.15, "left_shoulder_pitch_joint": -1.0,
                         "right_elbow_pitch_joint": -0.8}).double().cpu()
    assert float(end[names.index("base_j_pitch")]) == pytest.approx(0.266, abs=1e-3)  # the end conf stands
    delta = end - home
    plan = _ramp(world, {j: float(d) for j, d in zip(names, delta) if d != 0}, T)
    X = support_pose(world)
    frames = model_frames(world.model, plan)
    com, zmp = (xy @ X[:2, :2].T + X[:2, 3] for xy in com_zmp_in_support(world, frames, heading=0.0))
    assert float((zmp - com).abs().max()) > 0.05  # the motion moves the ZMP, so the match is not static

    def q_of_t(t):
        u = min(max(t / T, 0.0), 1.0)
        return (home + (10 * u**3 - 15 * u**4 + 6 * u**5) * delta).numpy()

    for k in range(plan.position.shape[0]):
        ref_zmp, ref_com = _reference_zmp(world.model, q_of_t, k * DT)
        np.testing.assert_allclose(com[k].cpu().numpy(), ref_com, atol=2e-4, err_msg=f"frame {k}")
        np.testing.assert_allclose(zmp[k].cpu().numpy(), ref_zmp, atol=3e-4, err_msg=f"frame {k}")


@needs_cuda
def test_the_gate_holds_the_zmp_to_the_functional_region(world):
    # A waist bow whose ZMP stays inside the soles but leaves the functional region fails the gate on its ZMP.
    from cutamp.motion import motion_solver as ms
    from cutamp.optimization.objective.balance import com_zmp_in_support, functional_margins, support_pose
    from cutamp.stepping.stance import planar
    stance = planar(world.stance_soles)
    path = _there_and_back(world, {"waist_pitch_joint": -0.4}, 1.5)
    frames = model_frames(world.model, path)
    com, zmp = functional_margins(world, frames, stance, heading=0.0)
    assert float(com.min()) >= 0 and float(zmp.min()) < 0
    to_world = support_pose(world)
    xy = com_zmp_in_support(world, frames, heading=0.0)[1] @ to_world[:2, :2].T + to_world[:2, 3]
    assert float(physical_support_margin(xy, stance.to(xy).expand(len(xy), 2, 3), world.model.sole_box).min()) > 0.02
    with pytest.raises(RuntimeError) as rejected:
        ms._supported_segment_gate(world, path, stance)
    assert rejected.value.check == "zmp"


@needs_cuda
def test_a_direct_path_outside_the_functional_region_goes_to_curobo(world, planner, monkeypatch):
    # A direct path ending with the mass centre outside the functional region fails the gate and goes to cuRobo.
    from cutamp.motion import motion_solver as ms
    asked, rejected, gate = [], [], ms._supported_segment_gate

    def curobo(planner, conf, last_js, *, disable_obstacle, ground_op, around):
        asked.append(ground_op)
        raise RuntimeError("cuRobo stubbed")

    def gate_seen(world, plan, stance):
        try:
            return gate(world, plan, stance)
        except RuntimeError as e:
            rejected.append(getattr(e, "check", None))
            raise

    monkeypatch.setattr(ms, "_plan_arm_to_conf", curobo)
    monkeypatch.setattr(ms, "_supported_segment_gate", gate_seen)
    bowed = _stood(world, {"waist_pitch_joint": -0.6, "left_shoulder_pitch_joint": -1.0,
                           "right_shoulder_pitch_joint": -1.0})
    with pytest.raises(RuntimeError, match="cuRobo stubbed"):
        _retract(world, planner, _stood(world, {}), bowed, monkeypatch)
    assert rejected == ["com"] and asked == ["Retract(right) retract"]


#: Joint moves of a stubbed cuRobo retract in which the idle left arm swings back as a counterweight.
_COUNTERWEIGHTED_BOW = {"waist_pitch_joint": -0.55, "right_shoulder_pitch_joint": -1.6,
                        "left_shoulder_pitch_joint": 1.2}


@needs_cuda
def test_an_idle_arm_swap_that_breaks_balance_keeps_curobos_arm(world, planner, monkeypatch):
    # When swapping the idle arm's detour for its direct return breaks balance, cuRobo's own arm motion is kept.
    from cutamp.motion import motion_solver as ms
    names = list(world.model.joint_names)
    curobos = _there_and_back(world, _COUNTERWEIGHTED_BOW, 8.0)
    lifted = curobos.clone()
    lifted.position[:, names.index("base_j_z")] += 0.05
    monkeypatch.setattr(ms, "_direct_supported_path", lambda *args, **kwargs: lifted)
    around = []
    monkeypatch.setattr(ms, "_plan_arm_to_conf", lambda *args, **kwargs: around.append(kwargs["around"]) or
                        SimpleNamespace(get_interpolated_plan=lambda: curobos))
    (entry,), _ = _retract(world, planner, curobos.position[0], curobos.position[-1], monkeypatch)
    assert entry["motion_source"] == "curobo"
    assert len(around) == 1 and around[0] is lifted  # cuRobo's graph search is given the direct path to draw around
    torch.testing.assert_close(entry["plan"].position, curobos.position, rtol=0, atol=0)


@needs_cuda
@pytest.mark.parametrize("curobos_fails", [False, True])
def test_an_idle_arm_swap_failing_another_check_falls_back_to_curobos_arm(world, planner, monkeypatch,
                                                                         curobos_fails):
    # When the idle-arm swap fails its torque check, cuRobo's own arm motion is checked in full and decides the segment.
    from cutamp.motion import motion_solver as ms
    names = list(world.model.joint_names)
    curobos = _there_and_back(world, _COUNTERWEIGHTED_BOW, 8.0)
    lifted, swapped = curobos.clone(), curobos.clone()
    lifted.position[:, names.index("base_j_z")] += 0.05
    monkeypatch.setattr(ms, "_direct_supported_path", lambda *args, **kwargs: lifted)
    monkeypatch.setattr(ms, "_plan_arm_to_conf",
                        lambda *args, **kwargs: SimpleNamespace(get_interpolated_plan=lambda: curobos))
    monkeypatch.setattr(ms, "_select_idle_arm_route", lambda path, idle, dt, collides: (swapped, "curobo_nominal_arm"))
    torques, failing = ms._check_torques, (swapped, curobos) if curobos_fails else (swapped,)

    def check_torques(world, plan):
        if any(plan is p for p in failing):
            raise ms.GateError("torque left_shoulder_pitch_joint", "stubbed")
        return torques(world, plan)

    monkeypatch.setattr(ms, "_check_torques", check_torques)
    if curobos_fails:
        with pytest.raises(RuntimeError) as failed:
            _retract(world, planner, curobos.position[0], curobos.position[-1], monkeypatch)
        assert failed.value.check == "torque left_shoulder_pitch_joint"
        return
    (entry,), _ = _retract(world, planner, curobos.position[0], curobos.position[-1], monkeypatch)
    assert entry["motion_source"] == "curobo"
    torch.testing.assert_close(entry["plan"].position, curobos.position, rtol=0, atol=0)


def test_torque_check_fails_a_nan_torque():
    # A NaN torque fails the gate's torque check and names its joint.
    from cutamp.motion.motion_solver import _check_torques
    from cutamp.robots import load_t2

    model = load_t2()
    n = len(model.joint_names)

    class Torques:  # a stub of world.segment_torques
        effort = torch.ones(n)

        def __init__(self, tau):
            self.tau = tau

        def __call__(self, js, *, heading):
            return self.tau

    tau = torch.zeros(3, n)
    _check_torques(SimpleNamespace(model=model, segment_torques=Torques(tau), locked_heading=0.0), None)
    tau[1, 7] = math.nan
    with pytest.raises(RuntimeError, match=f"torque passes {model.joint_names[7]}'s"):
        _check_torques(SimpleNamespace(model=model, segment_torques=Torques(tau), locked_heading=0.0), None)


def test_soles_planted_at_the_checker_tolerances():
    # A sole error at the checker's tolerance passes, and one past it or NaN fails.
    from cutamp.optimization.objective.balance import soles_planted
    from cutamp.stepping.stance import UNIT_M, UNIT_RAD
    from cutamp.tests.conftest import default_checker
    from cutamp.domain.constraints import KinematicConstraint
    tol, kc = default_checker().get_tol, KinematicConstraint.type
    assert (tol(kc, "sole_pos_err"), tol(kc, "sole_rot_err")) == (UNIT_M, UNIT_RAD) == (0.005, 0.05)
    pos = torch.tensor([UNIT_M, 0.0, 1.01 * UNIT_M, 0.0, math.nan, 0.0])
    rot = torch.tensor([UNIT_RAD, UNIT_RAD, 0.0, 1.01 * UNIT_RAD, 0.0, math.nan])
    assert soles_planted(pos, rot).tolist() == [True, True, False, False, False, False]


def test_the_cut_is_refused_when_measured_on_another_reach_table(tmp_path):
    from cutamp.robots import load_t2
    from cutamp.robots.model import checked_posture_cut, read_people_level, read_posture_cut

    model = load_t2(); reaches = tmp_path / "human_reaches.npz"; shutil.copy(model.reaches, reaches)
    record = json.loads(model.reaches.with_name("human_reaches_cut.json").read_text())
    (tmp_path / "human_reaches_cut.json").write_text(json.dumps(record))
    assert read_posture_cut(reaches) == record["cut"] == model.posture_cut
    assert read_people_level(reaches, 2) == model.people_level(2)
    reaches.write_bytes(reaches.read_bytes() + b"0")
    for read in (read_posture_cut, lambda table: read_people_level(table, 2)):
        with pytest.raises(ValueError, match="human_reaches_cut.json.*builders.posture_lookup.build cut"):
            read(reaches)
    assert checked_posture_cut(reaches) is None


@pytest.mark.parametrize("record", [None, "{"])
def test_a_missing_or_unreadable_cut_record_is_refused(tmp_path, record):
    from cutamp.robots import load_t2
    from cutamp.robots.model import checked_posture_cut, read_people_level, read_posture_cut

    reaches = tmp_path / "human_reaches.npz"
    shutil.copy(load_t2().reaches, reaches)
    if record is not None:
        (tmp_path / "human_reaches_cut.json").write_text(record)
    for read in (read_posture_cut, lambda table: read_people_level(table, 2)):
        with pytest.raises(ValueError, match="human_reaches_cut.json.*builders.posture_lookup.build cut"):
            read(reaches)
    assert checked_posture_cut(reaches) is None


def test_a_model_on_another_reach_table_refuses_its_cut_and_the_shipped_model_returns_the_records(tmp_path):
    from cutamp.robots import load_t2

    model = load_t2()
    record = model.reaches.with_name("human_reaches_cut.json")
    assert model.require_cut() == json.loads(record.read_text())["cut"]
    reaches = tmp_path / "human_reaches.npz"
    reaches.write_bytes(model.reaches.read_bytes() + b"0")
    shutil.copy(record, tmp_path)
    stale = dataclasses.replace(model, reaches=reaches, posture_cut=None)
    for read in (stale.require_cut, lambda: stale.people_level(2)):
        with pytest.raises(ValueError, match="python -B -m builders.posture_lookup.build cut"):
            read()


def test_peoples_level_counts_each_person_once_and_is_the_worst_of_a_plans_reaches():
    from cutamp.robots.model import people_level

    one = [[3.0, 1.0, 2.0, 4.0]]
    # One person: their own median for one reach, and their own worst for many.
    assert (people_level(one, 1), people_level(one, 2), people_level(one, 50)) == (2.0, 3.0, 4.0)
    # A person with 30 reaches counts as much as a person with two: counted by reaches, the level would be 1.
    people = [[1.0] * 30, [2.0, 9.0], [2.0, 10.0]]
    assert people_level(people, 1) == 2.0 and people_level(people, 3) == 9.0


@pytest.mark.parametrize("people", [[], [[1.0], []], [[1.0, float("nan")]], [[1.0, float("inf")]]])
def test_peoples_level_refuses_a_person_without_a_finite_cost(people):
    from cutamp.robots.model import people_level

    with pytest.raises(ValueError, match="finite likeness cost"):
        people_level(people, 2)


def test_the_shipped_records_level_never_falls_with_more_reaches():
    from cutamp.robots import load_t2
    from cutamp.robots.model import people_level

    model = load_t2()
    own = json.loads(model.reaches.with_name("human_reaches_cut.json").read_text())["own_costs"]
    levels = [model.people_level(count) for count in range(1, 13)]
    # A plan of more reaches than a lightly recorded person has still has a level.
    assert min(len(costs) for costs in own.values()) < 4
    assert levels == sorted(levels) and levels[0] < levels[-1] <= max(max(costs) for costs in own.values())
    assert levels[1] == people_level(own.values(), 2)


@pytest.mark.parametrize("costs", [{}, {"own_costs": [[1.0]]}, {"own_costs": {"1": [1.0], "2": []}}])
def test_a_record_without_peoples_costs_gives_its_cut_and_refuses_the_level(tmp_path, costs):
    """A record measured before people's costs were recorded, or whose costs are malformed, still gives its cut."""
    import hashlib

    from cutamp.robots import load_t2
    from cutamp.robots.model import read_people_level, read_posture_cut

    reaches = tmp_path / "human_reaches.npz"
    shutil.copy(load_t2().reaches, reaches)
    sha256 = hashlib.sha256(reaches.read_bytes()).hexdigest()
    (tmp_path / "human_reaches_cut.json").write_text(json.dumps({"cut": 7.0, "reaches_sha256": sha256, **costs}))
    assert read_posture_cut(reaches) == 7.0
    with pytest.raises(ValueError, match="human_reaches_cut.json.*builders.posture_lookup.build cut"):
        read_people_level(reaches, 2)
