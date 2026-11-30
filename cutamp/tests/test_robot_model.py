"""The one model type both robots plan on (``cutamp.robots.model.RobotModel``), and each robot's facts in it."""

import torch
from curobo.config_io import load_yaml
from curobo.types import DeviceCfg

CPU = DeviceCfg(device=torch.device("cpu"))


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
