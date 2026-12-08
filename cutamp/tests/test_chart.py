"""The T2's heading joint (a turn about the vertical at the root of its chain, ``base_j_heading``) and the chart
module that converts a posture between headings (``cutamp.stepping.chart``)."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from cutamp.robots import load_model
from cutamp.tests.conftest import needs_cuda

FK_BEFORE = Path(__file__).parent / "fixtures" / "t2_fk_before_heading.npz"  # the chain before the heading joint


def _fk(kin, q):
    """``(position [n, tools, 3], quaternion [n, tools, 4], com [n, 3])`` of ``q`` in ``kin``'s joint order."""
    from curobo.types import JointState

    q = torch.as_tensor(q, dtype=torch.float32, device=kin.device_cfg.device).contiguous()
    st = kin.compute_kinematics(JointState.from_position(q, joint_names=list(kin.joint_names)))
    n = len(q)
    return (st.tool_poses.position.reshape(n, -1, 3).double().cpu(), st.tool_poses.quaternion.reshape(n, -1, 4).double().cpu(),
            st.robot_com.reshape(n, -1)[:, :3].double().cpu())


def _turned(position, h):
    """``position`` ``[..., 3]`` turned by ``h`` rad about the room's vertical through its origin."""
    c, s = math.cos(h), math.sin(h)
    R = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    return position @ R.T


def _quat_gap(a, b):
    return float((1 - (a * b).sum(-1).abs()).max())


def test_t2_has_heading_joint_locked_and_t1_has_none():
    t2, t1 = load_model("t2"), load_model("t1")
    assert t2.heading_joint == "base_j_heading" and t1.heading_joint is None
    assert len(t2.joint_names) == 35 and "base_j_heading" not in t2.joint_names


@needs_cuda
def test_shipped_chain_is_todays():
    # Locked at 0 (the shipped file): today's 35 joints in today's order, and the same hands, soles and mass centre.
    from cutamp.robots.curobo import get_kinematics

    t2, before = load_model("t2"), np.load(FK_BEFORE)
    kin = get_kinematics(t2)
    assert tuple(kin.joint_names) == t2.joint_names
    assert list(kin.tool_frames) == [str(f) for f in before["tool_frames"]]
    position, quaternion, com = _fk(kin, before["q"])
    assert (position - torch.tensor(before["position"])).norm(dim=-1).max() < 1e-6
    assert _quat_gap(quaternion, torch.tensor(before["quaternion"]).double()) < 1e-6
    assert (com - torch.tensor(before["com"])).norm(dim=-1).max() < 1e-6


@needs_cuda
@pytest.mark.parametrize("h", [0.0, 0.5, 1.5, -3.0])
def test_unlocked_chain_turns_todays_robot(h):
    # With the heading joint free, the same 35 numbers at heading h are today's robot turned by h about the room's
    # origin: every frame on the robot (the stance link stays on the world) and the mass centre.
    from cutamp.robots.curobo import get_kinematics, heading_index

    t2, before = load_model("t2"), np.load(FK_BEFORE)
    kin = get_kinematics(t2, unlock_heading=True)
    i = heading_index(kin)
    names = list(kin.joint_names)
    assert names[i] == "base_j_heading" and tuple(names[:i] + names[i + 1:]) == t2.joint_names
    q = torch.tensor(before["q"])
    q36 = torch.cat([q[:, :i], torch.full((len(q), 1), h), q[:, i:]], 1)
    position, quaternion, com = _fk(kin, q36)
    on_robot = [k for k, f in enumerate(before["tool_frames"]) if str(f) != "stance"]
    assert (position[:, on_robot] - _turned(torch.tensor(before["position"]).double()[:, on_robot], h)).norm(dim=-1).max() < 2e-6
    assert (com - _turned(torch.tensor(before["com"]).double(), h)).norm(dim=-1).max() < 2e-6
    half = torch.tensor([math.cos(h / 2), 0.0, 0.0, math.sin(h / 2)], dtype=torch.float64)  # w, x, y, z
    b = torch.tensor(before["quaternion"]).double()[:, on_robot]
    w = half[0] * b[..., 0] - half[3] * b[..., 3]
    x = half[0] * b[..., 1] - half[3] * b[..., 2]
    y = half[0] * b[..., 2] + half[3] * b[..., 1]
    z = half[0] * b[..., 3] + half[3] * b[..., 0]
    assert _quat_gap(quaternion[:, on_robot], torch.stack([w, x, y, z], -1)) < 1e-6


# ---- cutamp.stepping.chart ------------------------------------------------------------------------------------------

def _random_postures(n, seed=0, dof=35):
    """``[n, dof]`` float64: base x, y within 1 m, z, pitch within 1.4, roll within 1.2, yaw any, joints within 1."""
    g = torch.Generator().manual_seed(seed)
    q = torch.rand(n, dof, generator=g, dtype=torch.float64) * 2 - 1
    q[:, 3] *= 1.4
    q[:, 4] *= 1.2
    q[:, 5] *= math.pi
    return q


def _trunk(q):
    """``(p [n, 3], R [n, 3, 3])`` of the base numbers read as a pose: R = Ry(pitch) Rx(roll) Rz(yaw)."""
    import roma

    return q[..., :3], roma.euler_to_rotmat("YXZ", q[..., 3:6])


def _rz(h):
    h = torch.as_tensor(h, dtype=torch.float64)
    c, s, o, i = h.cos(), h.sin(), torch.zeros_like(h), torch.ones_like(h)
    return torch.stack([c, -s, o, s, c, o, o, o, i], -1).reshape(*h.shape, 3, 3)


def test_rechart_is_the_same_trunk_seen_from_another_heading():
    from cutamp.stepping.chart import rechart

    q = _random_postures(256)
    g = torch.Generator().manual_seed(1)
    h1, h2 = ((torch.rand(256, generator=g, dtype=torch.float64) * 2 - 1) * math.pi for _ in range(2))
    new = rechart(q, h1, h2)
    (p, R), (p2, R2) = _trunk(q), _trunk(new)
    # the room pose is Rz(heading) applied to the chart's pose
    assert ((_rz(h1) @ p[..., None])[..., 0] - (_rz(h2) @ p2[..., None])[..., 0]).abs().max() < 1e-12
    assert (_rz(h1) @ R - _rz(h2) @ R2).abs().max() < 1e-12
    assert torch.equal(new[:, 6:], q[:, 6:])
    assert new[:, 4].abs().max() <= math.pi / 2 and new[:, 5].abs().max() <= math.pi


def test_rechart_round_trip():
    from cutamp.stepping.chart import from_room, rechart, to_room

    q = _random_postures(256)
    g = torch.Generator().manual_seed(2)
    h1, h2 = ((torch.rand(256, generator=g, dtype=torch.float64) * 2 - 1) * math.pi for _ in range(2))
    assert (rechart(rechart(q, h1, h2), h2, h1) - q).abs().max() < 1e-9
    assert (from_room(to_room(q, h1), h1) - q).abs().max() < 1e-9
    assert torch.equal(rechart(q, h1, h1)[:, 6:], q[:, 6:]) and (rechart(q, h1, h1) - q).abs().max() < 1e-12


def test_rechart_keeps_dtype_and_takes_a_plain_heading():
    from cutamp.stepping.chart import rechart

    q = _random_postures(4).float()
    out = rechart(q, 0.3, 0.0)
    assert out.dtype == torch.float32 and out.shape == q.shape
    assert (out - rechart(q.double(), torch.full((4,), 0.3, dtype=torch.float64), torch.zeros(4, dtype=torch.float64))).abs().max() < 1e-6


def test_rechart_wraps():
    from cutamp.stepping.chart import rechart

    q = _random_postures(16)
    near = rechart(q, 3.1, -3.1)  # the headings are 0.083 rad apart, across the wrap
    small = rechart(q, 6.2 - 2 * math.pi, 0.0)
    assert (near - small).abs().max() < 1e-9
    assert near[:, 5].abs().max() <= math.pi


def test_rechart_rates():
    # Velocity and acceleration of the re-charted path are the re-charted velocity and acceleration: against central
    # differences along a smooth path.
    from cutamp.stepping.chart import rechart

    q0 = _random_postures(32, seed=3)
    q0[:, 3:5] *= 0.5
    g = torch.Generator().manual_seed(4)
    a, b = (torch.rand(32, 35, generator=g, dtype=torch.float64) - 0.5 for _ in range(2))
    path = lambda t: q0 + a * t + b * t * t  # noqa: E731
    h1, h2, dt = 0.4, -1.3, 1e-4
    q, qd, qdd = rechart(path(0.0), h1, h2, qd=a, qdd=2 * b)
    plus, minus = rechart(path(dt), h1, h2), rechart(path(-dt), h1, h2)
    assert (qd - (plus - minus) / (2 * dt)).abs().max() < 1e-6
    assert (qdd - (plus - 2 * q + minus) / dt ** 2).abs().max() < 1e-4
    assert (q - rechart(path(0.0), h1, h2)).abs().max() == 0


def test_rechart_keeps_rows_apart():
    from cutamp.stepping.chart import rechart

    q = _random_postures(8)
    bad = q.clone()
    bad[3] = float("nan")
    out, good = rechart(bad, 0.7, -0.2), rechart(q, 0.7, -0.2)
    keep = [0, 1, 2, 4, 5, 6, 7]
    assert torch.equal(out[keep], good[keep]) and out[3, :6].isnan().all()


def test_into_chart_turns_a_floor_pose_back():
    from cutamp.stepping.chart import into_chart

    pose = torch.tensor([[1.0, 0.0, 0.5], [0.0, 2.0, 3.0]], dtype=torch.float64)
    out = into_chart(pose, torch.tensor([math.pi / 2, math.pi / 2], dtype=torch.float64))
    assert (out - torch.tensor([[0.0, -1.0, 0.5 - math.pi / 2], [2.0, 0.0, 3.0 - math.pi / 2]], dtype=torch.float64)).abs().max() < 1e-12
    assert float(into_chart(torch.tensor([0.0, 0.0, -3.0]), torch.tensor(3.0))[2]) == pytest.approx(2 * math.pi - 6.0, abs=1e-6)


def test_chart_heading_is_the_stance_heading_on_the_t2_and_zero_on_the_t1():
    from cutamp.stepping.chart import chart_heading

    stances = torch.tensor([[[0.0, 0.1, 0.4], [0.0, -0.1, 0.6]], [[1.0, 0.1, -3.1], [1.0, -0.1, 3.1]]], dtype=torch.float64)
    h = chart_heading(load_model("t2"), stances)
    assert h[0].item() == pytest.approx(0.5) and abs(abs(h[1].item()) - math.pi) < 1e-9
    assert torch.equal(chart_heading(load_model("t1"), stances), torch.zeros(2, dtype=torch.float64))


# ---- the kinematics' one door: robots.curobo.joint_state / strip_heading ---------------------------------------------

@needs_cuda
def test_joint_state_puts_the_heading_in_its_column():
    from cutamp.robots.curobo import get_kinematics, heading_index, joint_state, strip_heading

    t2, before = load_model("t2"), np.load(FK_BEFORE)
    kin = get_kinematics(t2, unlock_heading=True)
    q = torch.tensor(before["q"][:8], device=kin.device_cfg.device)
    h = torch.linspace(-1.0, 1.0, 8, device=q.device)
    js = joint_state(kin, q, h, locked=0.0)
    assert list(js.joint_names) == list(kin.joint_names) and js.position.shape == (8, 36)
    assert torch.equal(js.position[:, heading_index(kin)], h) and torch.equal(strip_heading(kin, js.position), q)
    assert torch.equal(joint_state(kin, q, 0.25, locked=0.0).position[:, 0], torch.full((8,), 0.25, device=q.device))
    moving = joint_state(kin, q, h, locked=0.0, velocity=q * 2, acceleration=q * 3)
    assert torch.equal(strip_heading(kin, moving.velocity), q * 2) and (moving.velocity[:, 0] == 0).all()
    assert torch.equal(strip_heading(kin, moving.acceleration), q * 3) and (moving.acceleration[:, 0] == 0).all()
    with pytest.raises(ValueError, match="35"):
        joint_state(kin, js.position, h, locked=0.0)  # a posture is the model's 35 numbers, never the kinematics' 36
    # limits, Jacobians, torques: the heading's column goes, whatever leads
    assert strip_heading(kin, kin.get_joint_limits().position).shape == (2, 35)


@needs_cuda
def test_joint_state_on_a_locked_kinematics_checks_the_lock():
    from cutamp.robots.curobo import get_kinematics, joint_state, strip_heading

    t2, before = load_model("t2"), np.load(FK_BEFORE)
    kin = get_kinematics(t2)  # the shipped file: the heading locked at 0
    q = torch.tensor(before["q"][:4], device=kin.device_cfg.device)
    assert torch.equal(joint_state(kin, q, 0.0, locked=0.0).position, q)
    assert torch.equal(joint_state(kin, q, torch.zeros(4, device=q.device), locked=0.0).position, q)
    with pytest.raises(ValueError, match="locked"):
        joint_state(kin, q, 0.3, locked=0.0)
    with pytest.raises(ValueError, match="locked"):
        joint_state(kin, q, torch.full((4,), 0.3, device=q.device), locked=0.0)
    assert strip_heading(kin, q) is q
    # a robot without the joint: any chart heading is 0 by construction and nothing is checked
    from cutamp.robots.t1 import T1
    t1 = get_kinematics(T1)
    q1 = torch.zeros(2, len(T1.joint_names), device=t1.device_cfg.device)
    assert torch.equal(joint_state(t1, q1, 0.0, locked=None).position, q1)


@needs_cuda
def test_room_exit_keeps_fk_past_blind_spot():
    # A deep forward bow on a stance turned 90 degrees, written back in room coordinates and charted again, is the
    # same robot: at chart pitch 1.45 and 1.75 the room's roll sits 7 and 10 degrees off its blind spot.
    from cutamp.robots.curobo import get_kinematics, joint_state
    from cutamp.stepping.chart import from_room, to_room

    t2 = load_model("t2")
    kin = get_kinematics(t2, unlock_heading=True)
    q = torch.tensor(t2.home, dtype=torch.float64).repeat(3, 1)
    q[:, t2.joint_names.index("base_j_pitch")] = torch.tensor([1.45, 1.57, 1.75], dtype=torch.float64)
    h = math.pi / 2
    back = from_room(to_room(q, h), h)
    a = _fk(kin, joint_state(kin, q.float().to(kin.device_cfg.device), h, locked=0.0).position)
    b = _fk(kin, joint_state(kin, back.float().to(kin.device_cfg.device), h, locked=0.0).position)
    assert (a[0] - b[0]).norm(dim=-1).max() < 1e-5 and (a[2] - b[2]).norm(dim=-1).max() < 1e-5
