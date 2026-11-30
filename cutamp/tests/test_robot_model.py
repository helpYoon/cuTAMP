"""The one model type both robots plan on (``cutamp.robots.model.RobotModel``), and each robot's facts in it."""

import numpy as np
import pytest
import torch
from curobo.config_io import load_yaml
from curobo.types import DeviceCfg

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


def test_t1s_tool_data_is_what_it_was():
    from cutamp.robots import t1
    from cutamp.robots.model import tool_from_ee, tool_link_spheres
    new, old = tool_from_ee(t1.REAL_LEGS, CPU), t1.get_t1_tool_from_ee(CPU)
    assert list(new) == list(old) == [t1.LEFT_TOOL_FRAME, t1.RIGHT_TOOL_FRAME]
    base_from_G = torch.tensor(t1.load_sweep_volume()["base_from_G"], dtype=torch.float64)
    for frame in old:
        assert torch.equal(new[frame], old[frame])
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
        given, by_spheres, by_thumb = w.grasp_counts[(obj, arm)]
        assert given == 128 and by_spheres >= by_thumb == len(kept.grasps) > 0
        obj_from_G, G_from_tool = grasp_7dof_to_mat4x4(kept.grasps), w.tool_from_ee[w.tool_frame_for_arm(arm)]
        assert drop_grasps(obj_from_G, w.hand_spheres(arm), w.get_collision_spheres(obj), float(mesh.bounds[0, 2]),
                           G_from_tool=G_from_tool).all(), arm
        assert pads_touch(obj_from_G, torch.tensor(w.model.pad_sweeps[arm]), mesh, G_from_tool).all(), arm
        # test_t2_hand measured these with the drops on the CPU; the world drops on the GPU
        assert {"given": given, "spheres": by_spheres, "thumb": by_thumb} == BLOCK_GRASPS[arm], arm


@needs_cuda
def test_no_step_world_is_a_copy_that_cannot_step(t2_world):
    w = t2_scene.no_step_world(t2_world)
    assert w is not t2_world and w.model is not t2_world.model and not w.model.can_step
    assert w.model.joint_names == t2_world.model.joint_names and w.model.tool_frames == t2_world.model.tool_frames
    assert w.kinematics is t2_world.kinematics and w.grasps is t2_world.grasps
    assert t2_world.robot_container.model is t2_world.model  # the world it copies keeps its own model
