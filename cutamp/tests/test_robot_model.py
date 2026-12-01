"""The one model type both robots plan on (``cutamp.robots.model.RobotModel``), and each robot's facts in it."""

import json
import sys

import numpy as np
import pytest
import torch
from curobo.config_io import load_yaml
from curobo.types import DeviceCfg

from cutamp.config import TAMPConfiguration, validate_tamp_config
from cutamp.tests import t2_scene
from cutamp.tests.conftest import needs_cuda, needs_graspgenx
from cutamp.tests.test_t2_31dof_assets import BOOSTER, T2, _build_module, _robot_yaml
from cutamp.tests.test_t2_hand import BLOCK_GRASPS, hand_spheres_cpu

CPU = DeviceCfg(device=torch.device("cpu"))
# t2_scene's world fixtures: pytest finds a fixture by its name in the module.
_t2_world_slot, t2_world = t2_scene._t2_world_slot, t2_scene.t2_world


def test_t1_is_the_generalised_type_with_its_own_facts():
    from cutamp.robots import RobotModel, load_container, load_t1_container, model, t1
    m = t1.REAL_LEGS
    assert t1.T1Model is RobotModel and load_t1_container is load_container
    assert all(getattr(t1, n) is getattr(model, n)
               for n in ("Support", "_span", "trunk_pose_from_q", "hip_height", "hip_height_percent"))
    assert (m.robot, m.name, m.can_step, m.pad_sweeps, m.hip_chain) == ("t1", "real_legs", True, None, ())
    assert m.tool_frames == t1.TOOL_FRAME_FOR_ARM and m.finger_joints == t1.GRIPPER_JOINT_NAMES
    assert (m.fingers_open, m.fingers_closed) == (t1.GRIPPER_OPEN, t1.GRIPPER_CLOSED)
    assert m.hand_links["left"] == ("left_base_link", "left_hand_link", "left_Link1", "left_Link11", "left_Link2", "left_Link22")
    assert m.hand_sphere_links == {"left": ("left_hand_link", "AL6"), "right": ("right_hand_link", "AR6")}
    assert m.head_joints == ("AAHead_yaw", "Head_pitch") and m.foot_box == (0.224868, 0.1, 0.04366)
    assert (m.hip_point, m.hip_heights) == (t1.HIP_POINT_IN_TRUNK, (t1.HIP_HEIGHT_UPRIGHT, t1.HIP_HEIGHT_DEEPEST))
    assert m.sweep_volume == {"left": t1.SWEEP_VOLUME_PATH, "right": t1.SWEEP_VOLUME_PATH}
    assert m.mesh_root == t1.T1_29DOF_DIR and m.home_lean == (0.0, 0.0)


def _t1_tool_from_ee_as_it_was(device_cfg: DeviceCfg) -> dict:
    # The old formula frozen as the oracle T1's numbers must still equal: get_t1_tool_from_ee's body at e9a73c8
    # (before it called tool_from_ee), with the load_sweep_volume() it called inlined.
    from cutamp.robots import t1
    with open(t1.SWEEP_VOLUME_PATH) as f:
        base_from_G = torch.tensor(json.load(f)["base_from_G"], device=device_cfg.device, dtype=torch.float32)
    G_from_base = torch.eye(4, device=device_cfg.device, dtype=torch.float32)
    G_from_base[:3, :3] = base_from_G[:3, :3].T
    G_from_base[:3, 3] = -base_from_G[:3, :3].T @ base_from_G[:3, 3]
    return {t1.LEFT_TOOL_FRAME: G_from_base, t1.RIGHT_TOOL_FRAME: G_from_base.clone()}


def test_t1s_tool_data_is_what_it_was():
    from cutamp.robots import t1
    from cutamp.robots.model import tool_from_ee, tool_link_spheres
    new, frozen = tool_from_ee(t1.REAL_LEGS, CPU), _t1_tool_from_ee_as_it_was(CPU)
    named = t1.get_t1_tool_from_ee(CPU)
    assert list(new) == list(frozen) == list(named) == [t1.LEFT_TOOL_FRAME, t1.RIGHT_TOOL_FRAME]
    base_from_G = torch.tensor(t1.load_sweep_volume()["base_from_G"], dtype=torch.float64)
    for frame in frozen:
        assert torch.equal(new[frame], frozen[frame]) and torch.equal(named[frame], frozen[frame])
        torch.testing.assert_close(base_from_G @ new[frame].double(), torch.eye(4, dtype=torch.float64),
                                   atol=1e-7, rtol=0)  # its rigid inverse, to float32 rounding
    rows = load_yaml(str(t1.T1_29DOF_DIR / "t1_29dof_spheres.yml"))["collision_spheres"]
    for arm in ("left", "right"):
        own = torch.tensor([[*s["center"], s["radius"]] for s in rows[f"{arm}_base_link"]], dtype=torch.float32)
        assert own.shape == (12, 4)
        assert torch.equal(tool_link_spheres(t1.REAL_LEGS, arm, CPU), own)
        assert torch.equal(t1.get_t1_gripper_spheres(arm, CPU), own)


def test_t2_model_is_the_generators_block():
    from cutamp.config import ROBOTS
    from cutamp.robots import load_model, t1
    m, block = load_model("t2"), _robot_yaml()["cutamp"]
    assert ROBOTS == ("t1", "t2") and load_model("t1") is t1.REAL_LEGS
    assert (m.robot, m.name, m.can_step) == ("t2", "t2_31dof", False) and load_model("t2") is m
    assert (m.cfg_path, m.asset_root) == (T2 / "t2_31dof.yml", T2)
    assert m.joint_names == tuple(block["joint_order"]) and len(m.home) == 35 and m.home == tuple(block["home"])
    assert (m.base, m.left_arm, m.right_arm, m.body, m.legs) == (
        slice(0, 6), slice(6, 13), slice(13, 20), slice(20, 35), slice(23, 35))
    assert m.tool_frames == {"left": "left_grasp_link", "right": "right_grasp_link"}
    assert m.fingers_open == (1.57, 0.0, 0.35, 0.35, 0.35, 0.35)
    assert m.fingers_closed == (1.57, 0.72, 0.81, 0.81, 0.81, 0.81)
    assert m.finger_joints == {s: tuple(block["finger_joints"][s]) for s in ("left", "right")}
    assert m.home_lean == pytest.approx((-0.05, 0.0), abs=1e-12) and m.envelope.joint_ranges == {}
    assert m.support.link == "stance"
    assert m.sole_frames == tuple(block["sole_frames"]) == ("left_sole_link", "right_sole_link")
    assert m.sole_box == (0.21582, 0.081772) and m.foot_box == (0.21582, 0.081772, 0.075232)
    assert m.head_joints == ("aa_head_yaw_joint", "head_pitch_joint")
    assert m.hand_links == m.hand_sphere_links and len(m.hand_links["right"]) == 13
    assert m.hand_links["left"][:2] == ("left_wrist_roll_link", "left_base_link")
    assert np.shape(m.pad_sweeps["right"]) == (5, _build_module().PAD_SWEEP_SAMPLES, 3)
    assert np.array_equal(m.pad_sweeps["left"], block["pad_sweeps"]["left"])
    assert m.hip_point == (0.0, 0.0, -0.090904) and [j[0] for j in m.hip_chain] == list(_build_module().WAIST_JOINTS)
    assert m.hip_chain == tuple((name, tuple(xyz), tuple(axis)) for name, xyz, axis in block["hip_chain"])
    assert m.hip_heights == tuple(block["hip_heights"])
    assert m.sweep_volume == {s: T2 / f"sweep_volume_{s}.json" for s in ("left", "right")}  # one per hand
    assert m.mesh_root == BOOSTER / "robots" / "T2" / "T2_31dof_Revo2Hand"
    with pytest.raises(ValueError, match=r"'t3'.*\('t1', 't2'\)"):
        load_model("t3")


def test_cli_takes_the_robot(monkeypatch):
    import cutamp.scripts.run_cutamp as rc
    seen = []
    monkeypatch.setattr(rc, "cutamp_demo", lambda env, config, **kw: seen.append(config))
    for argv, robot in (([], "t1"), (["--robot", "t2", "--env", "blocks_t1", "--surface_height", "0.75"], "t2")):
        monkeypatch.setattr(sys, "argv", ["run_cutamp", *argv])
        rc.entrypoint()
        assert seen[-1].robot == robot
    monkeypatch.setattr(sys, "argv", ["run_cutamp", "--robot", "t3"])
    with pytest.raises(SystemExit):
        rc.entrypoint()
    with pytest.raises(ValueError, match="t1"):
        validate_tamp_config(TAMPConfiguration(robot="t3"))


# ---- The T2's planning world ---------------------------------------------------------------------------------------


@needs_cuda
def test_a_t2_world_builds(t2_world):
    from cutamp.problem.tamp_world import check_tamp_world_not_in_collision
    from cutamp.stepping.stance import planar, stance_joint_limits
    from cutamp.stepping.step_validation import foot_half_extents, payload_body_ids
    w, m = t2_world, t2_world.model
    assert m.robot == "t2" and w.tool_frame_for_arm("right") == "right_grasp_link"
    assert w.stance_soles[:, 2, 3].abs().max() < 1e-5                           # both soles on the floor, and flat
    assert (w.stance_soles[:, :3, :3] - torch.eye(3, device=w.device)).abs().max() < 1e-5
    for arm in ("left", "right"):
        assert w.hand_spheres(arm).shape == (26, 4)                             # the hand's 26, none on the bare tool frame
        torch.testing.assert_close(w.hand_spheres(arm).cpu(), hand_spheres_cpu(arm), atol=1e-5, rtol=0)
    kp = w.kinematics.kinematics_config
    assert len(payload_body_ids(w, kp, "left")) == kp.link_sphere_idx_map.numel() - 26
    assert foot_half_extents(m) == (0.10791, 0.040886, 0.037616)
    lower, upper = stance_joint_limits(planar(w.stance_soles), *w.joint_limits, model=m)
    extra = load_yaml(str(m.cfg_path))["robot_cfg"]["kinematics"]["extra_links"]
    xy = lower.new_tensor([extra[f"base_link_{axis}"]["joint_limits"] for axis in "xy"])  # [axis, (lower, upper)]
    torch.testing.assert_close(lower[:2], xy[:, 0], atol=1e-6, rtol=0)
    torch.testing.assert_close(upper[:2], xy[:, 1], atol=1e-6, rtol=0)
    assert torch.equal(lower[2:], w.joint_limits[0, 2:]) and torch.equal(upper[2:], w.joint_limits[1, 2:])
    check_tamp_world_not_in_collision(w)


@needs_cuda
@needs_graspgenx
def test_t2_grasp_candidates_keep_the_thumb_rule(t2_world):
    from cutamp.sampling.grasps import drop_grasps, pads_touch
    from cutamp.utils.common import grasp_7dof_to_mat4x4
    w, obj = t2_world, "block3"
    mesh = w.get_object(obj).get_trimesh_mesh()  # the unit pose: the object frame
    for arm in ("left", "right"):
        kept = w.grasp_candidates(obj, arm)
        given, gate, by_spheres, by_thumb = w.grasp_counts[(obj, arm)]
        assert given == 128 and gate <= given and by_spheres >= by_thumb == len(kept.grasps) > 0
        obj_from_G, G_from_tool = grasp_7dof_to_mat4x4(kept.grasps), w.tool_from_ee[w.tool_frame_for_arm(arm)]
        assert drop_grasps(obj_from_G, w.hand_spheres(arm), w.get_collision_spheres(obj), float(mesh.bounds[0, 2]),
                           G_from_tool=G_from_tool).all(), arm
        assert pads_touch(obj_from_G, torch.tensor(w.model.pad_sweeps[arm], dtype=torch.float64), mesh,
                          G_from_tool).all(), arm
        # test_t2_hand measured these with the drops on the CPU; the world drops on the GPU
        assert {"given": given, "spheres": by_spheres, "thumb": by_thumb} == BLOCK_GRASPS[arm], arm


@needs_cuda
def test_no_step_world_is_a_copy_that_cannot_step(t2_world):
    w = t2_scene.no_step_world(t2_world)
    assert w is not t2_world and w.model is not t2_world.model and not w.model.can_step
    assert w.model.joint_names == t2_world.model.joint_names and w.model.tool_frames == t2_world.model.tool_frames
    assert w.kinematics is t2_world.kinematics and w.grasps is t2_world.grasps
    assert t2_world.robot_container.model is t2_world.model  # the world it copies keeps its own model


@pytest.fixture(scope="module")
def t2_planner(t2_world):
    """``t2_world``'s motion planner as solve_curobo builds it, on the home stance, built once."""
    from cutamp.motion import motion_solver as ms
    from cutamp.stepping.stance import planar
    with ms.build_motion_planner(t2_world, initial_soles=planar(t2_world.stance_soles)) as planner:
        yield planner


@needs_cuda
def test_the_motion_planner_builds_and_plans_on_the_t2(t2_world, t2_planner):
    # The motion planner on the T2's model, standing on its home stance: its joints are the model's; from home, a
    # move of the left elbow pitch by 0.2 rad plans, and the balance gate passes the planned path on that stance (the
    # soles on it, the CoM and the ZMP inside its support region, every torque and speed within its limit).
    from curobo.types import JointState

    from cutamp.motion import motion_solver as ms
    from cutamp.robots.t1 import MOTION_INTERPOLATION_DT
    from cutamp.stepping.stance import planar
    w, m, planner = t2_world, t2_world.model, t2_planner
    names = list(m.joint_names)
    assert tuple(planner.kinematics.joint_names) == m.joint_names
    home = torch.tensor(m.home, device=w.device)
    goal = home.clone()
    goal[names.index("left_elbow_pitch_joint")] += 0.2
    start = JointState.from_position(home[None], joint_names=names)
    result = ms._plan_arm_to_conf(planner, goal, start, disable_obstacle=None, ground_op="left elbow pitch")
    path = result.get_interpolated_plan()
    _, stats, _ = ms._supported_segment_gate(w, path, MOTION_INTERPOLATION_DT, planar(w.stance_soles))  # or raises
    assert stats["com_min_margin"] >= 0 and stats["zmp_min_margin"] >= 0


@needs_cuda
def test_the_motion_solver_uses_the_t2s_tool_frames(t2_world, t2_planner):
    # A straight segment's hand row, a held object's spheres and its pose along a path are in the arm's tool frame on
    # the run's model (world.tool_frame_for_arm), the T2's grasp frame, not T1's.
    from curobo.types import JointState, ToolPoseCriteria

    from cutamp.motion import motion_solver as ms
    from cutamp.tests.test_approach_segments import _criteria_rows, _row_is
    w, planner, arm, obj = t2_world, t2_planner, "left", "block3"
    frame, dc = w.tool_frame_for_arm(arm), planner.device_cfg
    with ms._line_motion(planner, arm, frame=frame):
        assert _row_is(_criteria_rows(planner), frame, ToolPoseCriteria.linear_motion(axis="x", device_cfg=dc))
    tracked = ToolPoseCriteria.track_position_and_orientation(non_terminal_scale=0.0, device_cfg=dc)
    assert _row_is(_criteria_rows(planner), frame, tracked)
    home = JointState.from_position(w.q_init.reshape(1, -1), joint_names=list(w.model.joint_names))
    world_from_obj = w.get_object_pose(obj)
    ms._attach_object(planner, obj, home, arm, frame=frame)
    try:
        kp = planner.attachment_manager.kinematics_params
        idx = kp.get_sphere_index_from_link_name(ms._ATTACH_LINK_FOR_ARM[arm])
        idx = idx[kp.link_spheres[0, idx, 3] > 0]
        spheres = planner.kinematics.compute_kinematics(home).robot_spheres.view(-1, 4)[idx]
        assert float((spheres[:, :3].mean(0) - world_from_obj[:3, 3]).norm()) < 0.01  # on the block, not off the hand
        world_from_tool = planner.kinematics.compute_kinematics(home).tool_poses.get_link_pose(frame).get_matrix()[0]
        world_from_G = world_from_tool @ torch.linalg.inv(w.tool_from_ee[frame])
        held = {arm: (obj, torch.linalg.inv(world_from_G) @ world_from_obj)}
        # 1e-3: float32 CUDA matmuls run in TF32 here (0.37 mm and 0.37 mrad seen); another frame is centimetres off
        torch.testing.assert_close(ms._held_obj_poses(w, planner, held, home)[arm][1][0], world_from_obj,
                                   atol=1e-3, rtol=0)
    finally:
        ms._detach_object(planner, obj, arm)
