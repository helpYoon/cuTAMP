"""Tests of the T2's heading joint and of the chart module that converts postures between headings."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from cutamp.robots import load_t2
from cutamp.tests.conftest import needs_cuda

FK_BEFORE = Path(__file__).parent / "fixtures" / "t2_fk_before_heading.npz"  # FK of the chain without the heading joint


def _fk(kin, q):
    """Return the tool positions, tool quaternions and mass centre of ``q`` in ``kin``'s joint order."""
    from curobo.types import JointState

    q = torch.as_tensor(q, dtype=torch.float32, device=kin.device_cfg.device).contiguous()
    st = kin.compute_kinematics(JointState.from_position(q, joint_names=list(kin.joint_names)))
    n = len(q)
    return (st.tool_poses.position.reshape(n, -1, 3).double().cpu(), st.tool_poses.quaternion.reshape(n, -1, 4).double().cpu(),
            st.robot_com.reshape(n, -1)[:, :3].double().cpu())


def _turned(position, h):
    """Return ``position`` turned by ``h`` rad about the room's vertical through its origin."""
    c, s = math.cos(h), math.sin(h)
    R = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    return position @ R.T


def _quat_gap(a, b):
    return float((1 - (a * b).sum(-1).abs()).max())


def test_the_heading_joint_is_not_among_the_postures_joints():
    from cutamp.robots.model import HEADING_JOINT

    t2 = load_t2()
    assert HEADING_JOINT == "base_j_heading"
    assert len(t2.joint_names) == 35 and HEADING_JOINT not in t2.joint_names


@needs_cuda
def test_shipped_chain_is_todays():
    """With the heading locked at 0 the chain has the reference's 35 joints, frames and mass centre."""
    from cutamp.robots.curobo import get_kinematics

    t2, before = load_t2(), np.load(FK_BEFORE)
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
    """With the heading joint free, a posture at heading h is the reference robot turned by h about the origin."""
    from cutamp.robots.curobo import get_kinematics, heading_index

    t2, before = load_t2(), np.load(FK_BEFORE)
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


def _random_postures(n, seed=0, dof=35):
    """Return ``n`` random float64 postures with bounded base angles and the rest within 1."""
    g = torch.Generator().manual_seed(seed)
    q = torch.rand(n, dof, generator=g, dtype=torch.float64) * 2 - 1
    q[:, 3] *= 1.4
    q[:, 4] *= 1.2
    q[:, 5] *= math.pi
    return q


def _trunk(q):
    """Return the base position and rotation Ry(pitch) Rx(roll) Rz(yaw) of ``q``."""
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
    """The re-charted velocity and acceleration match central differences along a re-charted smooth path."""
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


def test_chart_heading_is_the_stance_heading():
    from cutamp.stepping.chart import chart_heading

    stances = torch.tensor([[[0.0, 0.1, 0.4], [0.0, -0.1, 0.6]], [[1.0, 0.1, -3.1], [1.0, -0.1, 3.1]]], dtype=torch.float64)
    h = chart_heading(stances)
    assert h[0].item() == pytest.approx(0.5) and abs(abs(h[1].item()) - math.pi) < 1e-9


@needs_cuda
def test_joint_state_puts_the_heading_in_its_column():
    from cutamp.robots.curobo import get_kinematics, heading_index, joint_state, strip_heading

    t2, before = load_t2(), np.load(FK_BEFORE)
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
    # the heading's column is dropped whatever leads it
    assert strip_heading(kin, kin.get_joint_limits().position).shape == (2, 35)


@needs_cuda
def test_joint_state_on_a_locked_kinematics_checks_the_lock():
    from cutamp.robots.curobo import get_kinematics, joint_state, strip_heading

    t2, before = load_t2(), np.load(FK_BEFORE)
    kin = get_kinematics(t2)  # the shipped file, with the heading locked at 0
    q = torch.tensor(before["q"][:4], device=kin.device_cfg.device)
    assert torch.equal(joint_state(kin, q, 0.0, locked=0.0).position, q)
    assert torch.equal(joint_state(kin, q, torch.zeros(4, device=q.device), locked=0.0).position, q)
    with pytest.raises(ValueError, match="locked"):
        joint_state(kin, q, 0.3, locked=0.0)
    with pytest.raises(ValueError, match="locked"):
        joint_state(kin, q, torch.full((4,), 0.3, device=q.device), locked=0.0)
    assert strip_heading(kin, q) is q


@needs_cuda
def test_room_exit_keeps_fk_past_blind_spot():
    """A deep bow on a turned stance, written in room coordinates and charted again, has the same FK."""
    from cutamp.robots.curobo import get_kinematics, joint_state
    from cutamp.stepping.chart import from_room, to_room

    t2 = load_t2()
    kin = get_kinematics(t2, unlock_heading=True)
    q = torch.tensor(t2.home, dtype=torch.float64).repeat(3, 1)
    q[:, t2.joint_names.index("base_j_pitch")] = torch.tensor([1.45, 1.57, 1.75], dtype=torch.float64)
    h = math.pi / 2
    back = from_room(to_room(q, h), h)
    a = _fk(kin, joint_state(kin, q.float().to(kin.device_cfg.device), h, locked=0.0).position)
    b = _fk(kin, joint_state(kin, back.float().to(kin.device_cfg.device), h, locked=0.0).position)
    assert (a[0] - b[0]).norm(dim=-1).max() < 1e-5 and (a[2] - b[2]).norm(dim=-1).max() < 1e-5


def _t2_stance(h=0.0, about=(0.0, 0.0)):
    """Return a side-by-side stance about the T2's home mid-sole turned by ``h`` about the floor point ``about``."""
    soles = torch.tensor([[load_t2().home_mid_x, 0.1, 0.0], [load_t2().home_mid_x, -0.1, 0.0]],
                         dtype=torch.float64)
    c, s, p = math.cos(h), math.sin(h), torch.tensor(about, dtype=torch.float64)
    xy = (soles[:, :2] - p) @ torch.tensor([[c, s], [-s, c]], dtype=torch.float64) + p
    return torch.cat((xy, soles[:, 2:] + h), -1)


@pytest.mark.parametrize("h", [0.0, 0.7, math.pi / 2, 3.0])
def test_standing_posture_is_home_in_its_own_chart(h):
    from cutamp.optimization.objective.posture_cost import standing_posture
    from cutamp.stepping.chart import chart_heading, into_chart

    t2 = load_t2()
    home = torch.tensor(t2.home, dtype=torch.float64)
    stance = _t2_stance(h, about=(0.4, -0.3))[None]
    heading = chart_heading(stance)
    standing = standing_posture(t2, stance, heading=heading)[0]
    # in its own chart only the place differs from home
    centre = into_chart(torch.cat((stance[0, :, :2].mean(0), torch.zeros(1, dtype=torch.float64))), heading[0])[:2]
    moved = home.clone()
    moved[:2] += centre - _t2_stance()[:, :2].mean(0)
    torch.testing.assert_close(standing, moved, atol=1e-12, rtol=0)


def test_posture_cost_same_in_every_heading():
    from cutamp.optimization.objective.posture_cost import posture_cost, standing_posture
    from cutamp.stepping.chart import chart_heading

    t2 = load_t2()
    ix = t2.joint_names.index("base_j_x")
    gen = torch.Generator().manual_seed(0)
    for h in (0.0, 0.7, math.pi / 2, 3.0):
        stance = _t2_stance(h)[None].repeat(8, 1, 1)  # the whole problem turned about the room's origin
        heading = chart_heading(stance)
        standing = standing_posture(t2, stance, heading=heading)
        # The same robot turned with its stance has the same numbers in the turned chart, so the same cost.
        q = standing + 0.2 * torch.randn(8, len(t2.home), generator=gen, dtype=torch.float64)
        at_home = standing_posture(t2, _t2_stance()[None].repeat(8, 1, 1), heading=torch.zeros(8, dtype=torch.float64))
        want = posture_cost(q - standing + at_home, _t2_stance()[None].repeat(8, 1, 1), t2,
                            heading=torch.zeros(8, dtype=torch.float64))
        torch.testing.assert_close(posture_cost(q, stance, t2, heading=heading), want, atol=1e-9, rtol=0)
        # 0.10 m of the pelvis along the robot's own forward costs the same whichever way it faces.
        forward = standing[:1].clone()
        forward[0, ix] += 0.10
        cost = float(posture_cost(forward, stance[:1], t2, heading=heading[:1]))
        assert cost == pytest.approx(t2.posture_weights[ix] * 0.01, rel=1e-9)


def test_stance_limits_turn_with_the_stance():
    from cutamp.stepping.chart import chart_heading
    from cutamp.stepping.stance import stance_joint_limits

    t2 = load_t2()
    lower, upper = torch.zeros(2, len(t2.home), dtype=torch.float64)
    want = stance_joint_limits(_t2_stance()[None], lower, upper, t2, heading=torch.zeros(1, dtype=torch.float64))
    for h in (0.7, math.pi / 2, 3.0):
        stance = _t2_stance(h)[None]
        got = stance_joint_limits(stance, lower, upper, t2, heading=chart_heading(stance))
        for a, b in zip(got, want):  # the box is rounded outward to 1 mm
            torch.testing.assert_close(a[:, :2], b[:, :2], atol=1e-3 + 1e-9, rtol=0)


def test_leans_are_read_along_the_stance_in_every_heading():
    from cutamp.optimization.objective.plan_costs import forward_lean, side_lean
    from cutamp.optimization.objective.posture_cost import standing_posture
    from cutamp.stepping.chart import chart_heading

    t2 = load_t2()
    pitch, roll = (t2.joint_names.index(f"base_j_{a}") for a in ("pitch", "roll"))
    for h in (0.0, 0.7, math.pi / 2, 3.0):
        stance = _t2_stance(h, about=(0.4, -0.3))[None]
        heading = chart_heading(stance)
        q = standing_posture(t2, stance, heading=heading)
        assert abs(float(side_lean(q, stance, t2, heading=heading))) < 1e-12
        assert abs(float(forward_lean(q, stance, t2, heading=heading))) < 1e-12
        q[0, pitch] += 0.3  # a bow in the chart is forward along the stance whichever way it faces
        assert float(forward_lean(q, stance, t2, heading=heading)) == pytest.approx(0.3, abs=1e-12)
        q[0, pitch] -= 0.3
        q[0, roll] -= 0.2   # to the robot's left
        assert float(side_lean(q, stance, t2, heading=heading)) == pytest.approx(
            math.sin(0.2 + t2.home_lean[1]) - math.sin(t2.home_lean[1]), abs=1e-9)


@needs_cuda
def test_room_postures_keep_the_robot_and_drop_the_headings():
    """``room_postures`` writes charted postures in room coordinates without headings and leaves the rest alone."""
    from cutamp.robots.curobo import get_kinematics, joint_state
    from cutamp.stepping.chart import chart_key, room_postures

    kin = get_kinematics(load_t2(), unlock_heading=True)
    q = _random_postures(6).float().to(kin.device_cfg.device)
    heading = torch.linspace(-3.0, 3.0, 6).to(q)
    other = torch.eye(4)
    given = {"q": q, chart_key("q"): heading, "pose": other}
    out = room_postures(given)
    assert given["q"] is q and given[chart_key("q")] is heading and out["pose"] is other
    assert chart_key("q") not in out

    def where(x, h):
        state = kin.compute_kinematics(joint_state(kin, x, h, locked=None))
        return state.tool_poses.position.clone(), state.robot_com[..., :3].clone()

    for a, b in zip(where(out["q"], 0.0), where(q, heading)):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=0)


def test_a_posture_is_read_in_its_own_heading_entry_and_never_without_one():
    from cutamp.stepping.chart import chart_key, heading_of

    q, h = torch.zeros(3, 35), torch.full((3,), 0.4)
    assert heading_of({"q": q, chart_key("q"): h}, "q") is h
    with pytest.raises(KeyError):
        heading_of({"q": q}, "q")


@needs_cuda
def test_rechart_with_rates_keeps_rows_apart_on_the_gpu():
    """A non-finite row or heading leaves the other rows of a rechart with rates unchanged on the GPU."""
    from cutamp.stepping.chart import rechart

    dev = torch.device("cuda")
    q, qd, qdd = (_random_postures(8, seed=s).to(dev) for s in (0, 1, 2))
    here = torch.full((8,), 0.2, dtype=torch.float64, device=dev)
    good = rechart(q, here, 0.9, qd, qdd)
    bad, bad_here = q.clone(), here.clone()
    bad[3] = float("nan")
    bad_here[5] = float("nan")
    out = rechart(bad, bad_here, 0.9, qd, qdd)
    keep = [0, 1, 2, 4, 6, 7]
    for got, want in zip(out, good):
        assert torch.equal(got[keep], want[keep])
        assert got[3, 3:6].isnan().all() and got[5, [0, 1, 3, 4, 5]].isnan().all()  # z is not turned


def test_rechart_between_the_same_two_plain_headings_does_no_work():
    """Re-charting between two equal plain headings returns the given tensors."""
    from cutamp.stepping.chart import ROOM, rechart, to_room

    q, qd, qdd = (_random_postures(4, seed=s) for s in (0, 1, 2))
    assert rechart(q, 0.3, 0.3) is q and to_room(q, ROOM) is q
    out = rechart(q, ROOM, ROOM, qd, qdd)
    assert out[0] is q and out[1] is qd and out[2] is qdd
    with pytest.raises(ValueError, match="needs its velocity"):
        rechart(q, ROOM, ROOM, None, qdd)
