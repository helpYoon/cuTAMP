"""The T2 end to end: the viewer shows the run's robot, and the saved plan carries its hand's shapes."""

import copy
import dataclasses

import numpy as np
import pytest
import torch

from cutamp.tests.conftest import needs_cuda
from cutamp.tests.test_t1_robot_module import _column_poses, _logged_poses, _record, yourdfpy_float

#: The Revo2 hand's two shapes, each hand's six driven joints (thumb turn, thumb curl, the four fingers' curl): the
#: open clamp it plans with and the closed one it grasps with (the design's "The hand").
OPEN_CLAMP = (1.57, 0.0, 0.35, 0.35, 0.35, 0.35)
CLOSED_CLAMP = (1.57, 0.72, 0.81, 0.81, 0.81, 0.81)


@yourdfpy_float
def test_the_viewer_runs_without_booster_assets(tmp_path, caplog):
    # Booster's meshes are not in the repository. Without them the viewer warns once, naming the folder it looked in,
    # and still shows the robot's frames under the robot's own entity.
    from cutamp.robots import load_model, load_rerun

    model = dataclasses.replace(load_model("t2"), mesh_root=tmp_path / "no-booster-assets")
    robot = _record(tmp_path / "viewer.rrd", lambda: load_rerun(model))
    assert caplog.text.count("no-booster-assets") == 1 and "meshes" in caplog.text
    home = torch.tensor(model.home, dtype=torch.float64)
    assert "t2" in robot.get_rr_columns(torch.stack([home, home]), head=torch.zeros(2, 2))


@needs_cuda
@yourdfpy_float
def test_rerun_robot_t2(tmp_path):
    # test_rerun_robot_real_legs on the T2. The "t2" entity's pose is cuRobo's trunk pose at a tilted, shifted conf,
    # and both palms land where cuRobo puts them. Every actuated URDF joint gets a value by name: the model's from q,
    # the head's two at their locked 0, each hand's six driven finger joints from its shape (the coupled ones follow
    # by the URDF). A conf takes exactly the model's joints. The trajectory path (get_rr_columns) logs the same root.
    from curobo.kinematics import Kinematics, KinematicsCfg
    from curobo.types import DeviceCfg, JointState
    from cutamp.robots import curobo_cfg, load_model, load_rerun

    model = load_model("t2")
    names = list(model.joint_names)
    q = torch.tensor(model.home, dtype=torch.float64)
    base = {"base_j_x": 0.05, "base_j_y": -0.03, "base_j_z": -0.02, "base_j_pitch": 0.4, "base_j_roll": -0.3,
            "base_j_yaw": 0.6}
    assert sorted(base) == sorted(names[model.base])
    for joint, delta in base.items():
        q[names.index(joint)] += delta
    others = [i for i, n in enumerate(names) if n not in base]
    q[others] += 0.01 * torch.arange(1, len(others) + 1, dtype=q.dtype)  # every other joint a distinct value

    path = tmp_path / "viewer.rrd"
    robot = _record(path, lambda: load_rerun(model, load_mesh=False),
                    lambda r: r.set_grippers(left="closed", right="open"),
                    lambda r: r.set_joint_positions(q.tolist()))
    with pytest.raises(ValueError, match="35 joints"):
        robot.set_joint_positions(q.tolist()[:-1])

    frames = ["trunk", "left_base_link", "right_base_link"]  # the trunk and the two palms
    kin = Kinematics(KinematicsCfg.from_robot_yaml_file(copy.deepcopy(curobo_cfg(model)), tool_frames=frames,
                                                        device_cfg=DeviceCfg()))
    q_kin = q[[names.index(n) for n in kin.joint_names]].float().to(kin.device_cfg.device)
    ks = kin.compute_kinematics(JointState.from_position(q_kin[None]))
    fk = {f: ks.tool_poses.get_link_pose(f, make_contiguous=True).get_matrix().reshape(4, 4).double().cpu().numpy()
          for f in frames}

    root = _logged_poses(path, "t2")[-1]
    np.testing.assert_allclose(root, fk["trunk"], rtol=0, atol=1e-5)

    cfg = dict(zip(robot.urdf.actuated_joint_names, robot.urdf.cfg))
    want = {**{names[i]: q[i].item() for i in others}, **dict(zip(model.finger_joints["left"], CLOSED_CLAMP)),
            **dict(zip(model.finger_joints["right"], OPEN_CLAMP)), "aa_head_yaw_joint": 0.0, "head_pitch_joint": 0.0}
    assert sorted(cfg) == sorted(want)
    for joint, value in want.items():
        assert cfg[joint] == pytest.approx(value, abs=1e-9), joint
    for palm in frames[1:]:
        np.testing.assert_allclose(root @ robot.urdf.get_transform(palm), fk[palm], rtol=0, atol=1e-5, err_msg=palm)

    home = torch.tensor(model.home, dtype=torch.float64)
    columns = robot.get_rr_columns(torch.stack([home, q]), head=torch.zeros(2, 2))
    np.testing.assert_allclose(_column_poses(columns["t2"])[1], fk["trunk"], rtol=0, atol=1e-5)


def test_the_saved_plan_carries_the_hand_shapes():
    # The saved plan records, for whoever executes it, each hand's driven finger joints and the open and closed
    # shapes in their order, beside the plan in the model's 35 joints.
    from curobo.types import JointState
    from cutamp.robots import load_model
    from cutamp.utils.plan_processor import raw_motion_plan

    model = load_model("t2")
    names = list(model.joint_names)[::-1] + list(model.head_joints)  # cuRobo's order, as test_t1_robot_module's

    def frames(n, start):
        x = start + torch.arange(n * len(names), dtype=torch.float32).reshape(1, n, len(names))
        return JointState(position=x, velocity=x + 1000, acceleration=x + 2000, joint_names=names)

    plan = [{"dt": 0.025, "arm": "left", "op_idx": 1, "phase": "insert", "gripper": "close", "plan": frames(4, 0.0),
             "held_objs": {}, "head": torch.zeros(4, 2)},
            {"dt": 0.025, "arm": None, "op_idx": 2, "phase": "retract", "gripper": None, "plan": frames(6, 1e4),
             "held_objs": {}, "head": torch.ones(6, 2)}]
    raw = raw_motion_plan(plan, model)
    assert raw["model"] == "t2_31dof" and raw["joint_names"] == list(model.joint_names)
    assert raw["hand_shapes"]["open"] == [1.57, 0.0, 0.35, 0.35, 0.35, 0.35]
    assert raw["hand_shapes"]["closed"] == [1.57, 0.72, 0.81, 0.81, 0.81, 0.81]
    assert raw["hand_shapes"]["joint_names"]["left"][0] == "left_thumb_metacarpal_joint"
    cols = [names.index(n) for n in model.joint_names]
    np.testing.assert_array_equal(raw["segments"][1]["position"], plan[1]["plan"].position[0][:, cols].numpy())
