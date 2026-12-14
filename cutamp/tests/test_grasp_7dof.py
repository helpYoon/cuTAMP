"""Tests of the 7-number grasp, the gripper's pose in the object frame as [x, y, z, qw, qx, qy, qz]."""

import pytest
import roma
import torch
from curobo.types import DeviceCfg

from cutamp.robots import load_t2
from cutamp.robots.model import load_sweep_volume, tool_from_ee
from cutamp.utils.common import (
    action_4dof_to_mat4x4,
    grasp_7dof_to_mat4x4,
    mat4x4_to_grasp_7dof,
)


def test_quaternion_order_is_curobos():
    q = roma.random_unitquat(16)  # xyzw
    wxyz = roma.quat_xyzw_to_wxyz(q)
    p = torch.randn(16, 3)
    m = grasp_7dof_to_mat4x4(torch.cat([p, wxyz], -1))
    ref = torch.eye(4).repeat(16, 1, 1)
    ref[:, :3, :3], ref[:, :3, 3] = roma.unitquat_to_rotmat(q), p
    assert torch.allclose(m, ref, atol=1e-6)


def test_round_trip():  # on a [2, 4] batch
    g = torch.cat([torch.randn(2, 4, 3), roma.quat_xyzw_to_wxyz(roma.random_unitquat((2, 4)))], -1)
    m = grasp_7dof_to_mat4x4(g)
    assert m.shape == (2, 4, 4, 4) and torch.allclose(grasp_7dof_to_mat4x4(mat4x4_to_grasp_7dof(m)), m, atol=1e-6)


def test_widths_are_checked():
    with pytest.raises(ValueError):
        grasp_7dof_to_mat4x4(torch.zeros(3, 4))
    with pytest.raises(ValueError):
        action_4dof_to_mat4x4(torch.zeros(3, 7))


def test_frame_pins_the_top_down_grasp():
    model = load_t2()
    sv, T = load_sweep_volume(model.sweep_volume["left"]), tool_from_ee(model, DeviceCfg())[model.tool_frames["left"]].cpu()
    R = torch.tensor([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]])  # columns: X_G = +y_obj (closing), Y_G = +x_obj, Z_G = -z_obj (down)
    obj_from_G = torch.eye(4)
    obj_from_G[:3, :3] = R
    obj_from_G[:3, 3] = torch.tensor([0, 0, 0.005]) - R @ torch.tensor(sv["offset_open"])  # open box centre 2 cm below the top
    obj_from_ee = obj_from_G @ T
    # The hand's rotation is Ry(+90 deg), with the closing axis along the object's +y.
    assert torch.allclose(obj_from_ee[:3, :3], torch.tensor([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]), atol=1e-6)
