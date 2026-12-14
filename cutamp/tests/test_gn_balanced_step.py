"""CPU tests of the IK projection's balance-first Gauss-Newton step."""
import math

import pytest
import roma
import torch

from cutamp.optimization.ik import projection
from cutamp.optimization.ik.projection import (
    GN_COM_MARGIN,
    GN_DAMPING,
    _balanced_step,
    _null_space_off,
    _null_space_step,
    _rotmat_to_rotvec,
    _row_layout,
    _side_lean_row,
    _upright_rows,
)
from cutamp.optimization.objective.posture_cost import posture_cost, posture_offset, posture_scale, standing_posture
from cutamp.optimization.objective.plan_costs import forward_lean
from cutamp.robots import load_t2

T2 = load_t2()

#: The base's pitch and roll joint columns.
UPRIGHT = (list(T2.joint_names).index("base_j_pitch"), list(T2.joint_names).index("base_j_roll"))
F64 = torch.float64


#: The half-widths (x, y) of the synthetic balance region, metres.
HALF = (0.087, 0.13)


def _rectangle_region(half, rows):
    """Return the rectangle of half-widths ``half`` as four planes about the origin for ``rows`` rows."""
    normals = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]).expand(rows, 4, 2)
    bounds = torch.tensor([half[0], half[0], half[1], half[1]]).expand(rows, 4)
    return normals, bounds, torch.zeros(rows, 2)


def _stance(heading):
    """Return ``[B, 2, 3]`` float64 stances with both soles at the origin, turned by ``heading``."""
    stance = torch.zeros(len(heading), 2, 3, dtype=F64)
    stance[..., 2] = heading.to(F64)[:, None]
    return stance


def _step(args, region=None, heading=None, **kwargs):
    """Run ``_balanced_step`` on a ``_synthetic`` argument tuple, by default on its own region at heading 0."""
    region = args[10] if region is None else region
    heading = torch.zeros(len(args[0]), dtype=args[0].dtype) if heading is None else heading
    kwargs = {"model": T2, "scale": torch.ones(len(T2.joint_names), dtype=F64), **kwargs}
    return _balanced_step(*args[:10], region, *args[11:], heading=heading,
                          standing=standing_posture(T2, _stance(heading), heading=0.0), **kwargs)


def _violation(region, com):
    normals, bounds, _ = region
    return ((normals * com.unsqueeze(-2)).sum(-1) - bounds).amax(-1)


def _synthetic(seed, B=64, coll=False):
    """Return a random ``_balanced_step`` argument tuple of four ``B``-row blocks and its four per-block tuples."""
    g = torch.Generator().manual_seed(seed)
    dof = len(T2.joint_names)
    lower = -(2 * torch.rand(dof, generator=g) + 0.2)
    upper = 2 * torch.rand(dof, generator=g) + 0.2
    half = HALF
    col_mask, _ = _row_layout(T2, ("left", "left", "right", "right"), 4 * B, dof, torch.device("cpu"),
                              torch.float32)

    deps = []
    for c in col_mask.split(B):
        q = lower + torch.rand(B, dof, generator=g) * (upper - lower)
        on_limit = torch.rand(B, dof, generator=g) < 0.05
        q = torch.where(on_limit, torch.where(torch.rand(B, dof, generator=g) < 0.5, lower, upper), q)
        jac = 0.4 * torch.randn(B, 6, dof, generator=g) * c.unsqueeze(1)
        jac_com = 0.05 * torch.randn(B, 2, dof, generator=g) * c.unsqueeze(1)
        com = (2 * torch.rand(B, 2, generator=g) - 1) * torch.tensor(half) * 1.08
        r = 0.01 * torch.randn(B, 6, generator=g)
        jac_sole = 0.3 * torch.randn(B, 12, dof, generator=g) * c.unsqueeze(1)
        r_sole = 1e-3 * torch.randn(B, 12, generator=g)
        pen = torch.relu(0.01 * torch.randn(B, 1, generator=g))
        jac_pen = 0.1 * torch.randn(B, 1, dof, generator=g) * c.unsqueeze(1)
        deps.append((q, r, jac, jac_com, com, jac_sole, r_sole, pen, jac_pen))

    def args(dep, c):
        q, r, jac, jac_com, com, jac_sole, r_sole, pen, jac_pen = dep
        return (q, r, jac, jac_com, com, lower, upper, c, jac_sole, r_sole, _rectangle_region(half, len(q)),
                (pen, jac_pen) if coll else None, coll)

    stack = args([torch.cat(x) for x in zip(*deps)], col_mask)
    blocks = [args(d, c) for d, c in zip(deps, col_mask.split(B))]
    return stack, blocks


def test_rotmat_to_rotvec_matches_roma_bitwise():
    torch.manual_seed(0)
    axes = torch.nn.functional.normalize(torch.randn(4096, 3), dim=-1)
    sets = (roma.random_rotmat(4096),                              # generic
            roma.rotvec_to_rotmat(1e-4 * torch.randn(4096, 3)),    # small-angle series branch
            roma.rotvec_to_rotmat((math.pi - 1e-3) * axes))        # near pi: choice != 3 branches
    for dtype in (torch.float32, torch.float64):
        for R in sets:
            R = R.to(dtype)
            assert torch.equal(_rotmat_to_rotvec(R), roma.rotmat_to_rotvec(R))


@pytest.mark.parametrize("coll", [False, True])
def test_balanced_step_moves_no_pinned_column(coll, monkeypatch):
    stack, _ = _synthetic(0, coll=coll)
    (step, step3, step12), col_mask = _step(stack), stack[7]
    assert torch.all(step[col_mask == 0] == 0)
    assert torch.any(step[col_mask == 1] != 0)  # not vacuous: the free columns move
    # Lifts the lean limit so only the collision row decides whether the preference levels run.
    monkeypatch.setattr(projection, "GN_LEAN_BACK", 10.0)
    step, step3, step12 = _step(stack)
    assert torch.equal(step3, step12) != coll and torch.equal(step, step3) != coll
    if coll:
        assert torch.equal(step12, _step(stack[:-1] + (False,))[0])
        in_contact = stack[11][0][:, 0] > 0
        assert bool(in_contact.any()) and torch.equal(step[in_contact], step12[in_contact])


def test_the_centring_never_carries_the_com_out(monkeypatch):
    """The centring never carries the CoM past a side that levels 1-2's step leaves it inside."""
    # The centring step is flipped so that it pushes outward.
    import cutamp.optimization.ik.projection as gn
    real = gn._centring_step
    monkeypatch.setattr(gn, "_centring_step", lambda *a, **k: -real(*a, **k))
    stack, _ = _synthetic(0, coll=True)
    step, _, step12 = _step(stack)
    jac_com, com, region = stack[3], stack[4], stack[10]

    def lin(s):
        return com + (jac_com @ s.unsqueeze(-1)).squeeze(-1)

    assert bool((step != step12).any())  # not vacuous: the lower levels still move rows they keep inside
    assert not bool(((_violation(region, lin(step)) > 0) & (_violation(region, lin(step12)) <= 0)).any())

    # The row layout pins each block's other arm on an interleaved arm order.
    dof = len(T2.joint_names)
    layout, is_left = _row_layout(T2, ("left", "right", "left", "right"), 12, dof, torch.device("cpu"),
                                  torch.float32)
    expected = torch.ones(12, dof)
    expected[0:3, T2.right_arm] = 0
    expected[3:6, T2.left_arm] = 0
    expected[6:9, T2.right_arm] = 0
    expected[9:12, T2.left_arm] = 0
    assert torch.equal(layout, expected)
    assert torch.equal(is_left, torch.tensor([True, False, True, False]).repeat_interleave(3))
    with pytest.raises(ValueError):  # rows that don't split into equal dep blocks
        _row_layout(T2, ("left", "right"), 5, dof, torch.device("cpu"), torch.float32)
    with pytest.raises(ValueError):  # an arm that is neither left nor right
        _row_layout(T2, ("left", "up"), 4, dof, torch.device("cpu"), torch.float32)


@pytest.mark.parametrize("coll", [False, True])
def test_region_step_stack_matches_per_dep(coll):
    """No row's step depends on which other deps share its call."""
    for seed in range(10):
        stack, blocks = _synthetic(seed, coll=coll)
        steps, per_dep = _step(stack), [_step(b) for b in blocks]
        for k in range(3):
            assert torch.equal(steps[k], torch.cat([s[k] for s in per_dep]))


def test_a_corner_takes_two_balance_rows():
    g = torch.Generator().manual_seed(0)
    dof, B = len(T2.joint_names), 32
    half = HALF
    q, lower, upper = torch.zeros(B, dof), -3 * torch.ones(dof), 3 * torch.ones(dof)
    jac_com = 0.05 * torch.randn(B, 2, dof, generator=g)
    com = (torch.tensor(half) * 1.02).expand(B, 2)                # past +x and +y at once
    region = _rectangle_region(half, B)
    step12 = _balanced_step(q, torch.zeros(B, 6), 0.4 * torch.randn(B, 6, dof, generator=g), jac_com, com, lower,
                            upper, torch.ones(B, dof), 0.3 * torch.randn(B, 12, dof, generator=g),
                            torch.zeros(B, 12), region, heading=torch.zeros(B), scale=torch.ones(dof, dtype=F64),
                            standing=None, model=T2)[2]
    landed = com + (jac_com @ step12.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(landed, (torch.tensor(half) - GN_COM_MARGIN).expand(B, 2), rtol=0, atol=1e-4)


def _double(x):
    """Return ``x``, or each item of a tuple ``x``, in float64 where it is a float tensor."""
    if isinstance(x, tuple):
        return tuple(_double(y) for y in x)
    return x.double() if torch.is_tensor(x) and x.is_floating_point() else x


def test_a_moved_region_gives_the_same_steps():
    """A region and a CoM moved together by a planar offset give the same three steps."""
    offset = torch.tensor([0.3, -0.2], dtype=torch.float64)
    for seed in range(3):
        stack = _double(_synthetic(seed, coll=True)[0])
        region = stack[10]
        normals, bounds, _ = region
        moved = (normals, bounds + (normals * offset).sum(-1), offset.expand(len(bounds), 2))
        args = stack[:4] + (stack[4] + offset,) + stack[5:]
        for got, want in zip(_step(args, moved), _step(stack, region)):
            torch.testing.assert_close(got, want, rtol=0, atol=1e-6)


def test_planes_that_are_not_sides_change_nothing():
    stack, _ = _synthetic(1, coll=True)
    normals, bounds, centre = stack[10]
    spare = torch.nn.functional.normalize(torch.randn(len(bounds), 6, 2, generator=torch.Generator().manual_seed(2)), dim=-1)
    wide = (torch.cat([normals, spare], 1), torch.cat([bounds, torch.full((len(bounds), 6), float("inf"))], 1), centre)
    for got, want in zip(_step(stack, wide), _step(stack)):
        assert torch.equal(got, want)


def test_the_side_lean_row_reads_the_heading():
    """The side lean row moves the roll alone at heading 0 and mostly the pitch a quarter turn on."""
    from cutamp.optimization.objective.plan_costs import side_lean

    dof, B = len(T2.joint_names), 3
    q = torch.zeros(B, dof)
    q[:, UPRIGHT[0]], q[:, UPRIGHT[1]] = 0.3, 0.2                                      # bowed forward and leaning
    heading = torch.tensor([0.0, math.pi / 2, 0.7])
    stance = torch.zeros(B, 2, 3)
    stance[..., 2] = heading[:, None]
    rows, target = _side_lean_row(q, torch.ones(B, dof), heading, T2)
    d = _null_space_step(_null_space_off(torch.zeros(B, 1, dof), torch.zeros(B, 6, dof)), rows, target).to(q.dtype)
    before, after = side_lean(q, stance, T2, heading=0.0).abs(), side_lean(q + d, stance, T2, heading=0.0).abs()
    assert bool((after < 0.2 * before).all())
    assert float(d[0, UPRIGHT[0]]) == 0 and float(d[0, UPRIGHT[1]]) < 0
    assert float(d[1, UPRIGHT[0]].abs()) > 5 * float(d[1, UPRIGHT[1]].abs())
    assert not d[:, [i for i in range(dof) if i not in UPRIGHT]].any()


def test_with_a_heading_the_side_lean_comes_before_the_centring(monkeypatch):
    """With a heading, levels 3 to 5 each act only in what the levels above them leave."""
    # The lean limit is lifted, since these random trunks are past it.
    from unittest import mock

    from cutamp.optimization.ik import projection
    from cutamp.optimization.objective.plan_costs import side_lean

    monkeypatch.setattr(projection, "GN_LEAN_BACK", 10.0)

    stack, _ = _synthetic(0, coll=True)
    q, jac, jac_com, com, jac_sole, region = stack[0], stack[2], stack[3], stack[4], stack[8], stack[10]
    heading = (2 * torch.rand(len(q), generator=torch.Generator().manual_seed(1)) - 1) * 0.8
    stance = torch.zeros(len(q), 2, 3)
    stance[..., 2] = heading[:, None]
    # The T2's joint weights, as the planner's IK uses them.
    scale = posture_scale(T2, "cpu")
    step, step3, step12 = _step(stack, heading=heading, scale=scale)
    assert torch.equal(step12, _step(stack, scale=scale)[2])  # levels 1-2 do not read the heading
    d3, d4 = step3 - step12, step - step3
    leaned = d3.norm(dim=-1) > 1e-3
    centred = leaned & (d4.norm(dim=-1) > 1e-3)
    assert int(leaned.sum()) >= 40 and int(centred.sum()) >= 40
    for rows in (jac_sole, jac):
        assert float((rows @ d3.unsqueeze(-1))[leaned].abs().max()) < 1e-6
        assert float((rows @ d4.unsqueeze(-1))[centred].abs().max()) < 1e-6
    lean12, lean3 = (side_lean(q + s, stance, T2, heading=0.0).abs() for s in (step12, step3))
    assert bool((lean3[leaned] < lean12[leaned]).all())
    row = _side_lean_row(q + step12, torch.ones_like(q), heading, T2)[0].to(q.dtype)
    assert float((row @ d4.unsqueeze(-1))[centred].abs().max()) < 1e-6

    def after(s):
        return com + (jac_com @ s.unsqueeze(-1)).squeeze(-1)

    assert float(after(step)[centred].norm(dim=-1).median()) < float(after(step3)[centred].norm(dim=-1).median())

    # Level 5 alone: the whole step against the same call with the posture step zeroed.
    real_off, real_posture, extras, calls = projection._null_space_off, projection._posture_step, {}, []

    def off_spy(ja, jac, extra=None):
        off = real_off(ja, jac, extra)
        extras[off] = extra
        return off

    def posture_spy(off, target):
        out = real_posture(off, target)
        calls.append((extras[off], out))
        return out

    with (mock.patch.object(projection, "_null_space_off", off_spy),
          mock.patch.object(projection, "_posture_step", posture_spy)):
        assert torch.equal(_step(stack, heading=heading, scale=scale)[0], step)
    extra, dq5 = calls[-1]                                   # the last active-set round's step, the one returned
    assert extra.shape[1] == 3
    assert float((extra @ dq5.unsqueeze(-1)).abs().max()) < 1e-6
    with mock.patch.object(projection, "_posture_step", lambda off, target: torch.zeros_like(target)):
        step4 = _step(stack, heading=heading, scale=scale)[0]
    d5 = step - step4
    moved = d5.norm(dim=-1) > 1e-4
    assert int(moved.sum()) >= 40
    cost4, cost5 = (posture_cost(q + s, stance, T2, heading=0.0) for s in (step4, step))
    assert bool((cost5[moved] < cost4[moved]).all())
    for rows in (jac_sole, jac, jac_com, row):
        assert float((rows @ d5.unsqueeze(-1))[moved].abs().max()) < 1e-6
    kept_inside = _violation(region, after(step12)) <= 0
    assert bool((_violation(region, after(step))[kept_inside] <= 1e-6).all())
    assert bool((_violation(region, after(step3))[kept_inside] <= 1e-6).all())


def test_posture_step_is_the_null_space_step_with_identity_rows():
    """Where the projector off the rows above is exact, the posture step is the null-space step of identity rows."""
    from cutamp.optimization.ik.projection import _posture_step

    g = torch.Generator().manual_seed(0)
    B, dof = 3, 16
    keep = torch.ones(B, dof, dtype=F64)
    keep[:, 14:] = 0                                                  # columns 14 and 15 pinned
    ja, jac, extra = (torch.randn(B, m, dof, generator=g, dtype=F64) * keep.unsqueeze(1) for m in (4, 6, 3))
    t = torch.randn(B, dof, generator=g, dtype=F64) * keep
    t = t / t.norm(dim=-1, keepdim=True)
    s = torch.linalg.svdvals(torch.cat([ja, jac, extra], 1)).amin(-1)             # [B]
    assert bool((s >= 0.1).all())
    d = GN_DAMPING + (t * t).sum(-1)
    off = _null_space_off(ja, jac, extra)
    want = _null_space_step(off, torch.diag_embed(keep), t)
    got = _posture_step(off, t)
    assert bool(((got - want).abs().amax(-1) <= 10 * 1e-9 / (s ** 2 * d)).all())  # ten times the eps leak
    assert not bool(got[:, 14:].any())


def test_a_heavier_joint_moves_less():
    """A weight of 100 on one free joint makes that joint move less."""
    stack, _ = _synthetic(0, coll=True)
    col = T2.joint_names.index("base_j_yaw")
    assert bool(stack[7][:, col].all())                                        # free on every row
    scale = torch.ones(stack[0].shape[1], dtype=F64)
    scale[col] = 100 ** -0.5
    light, heavy = _step(stack)[0], _step(stack, scale=scale)[0]
    assert float(heavy[:, col].abs().sum()) < float(light[:, col].abs().sum())


def test_the_upright_rows_are_the_slopes_of_the_bow_and_the_turn():
    """The upright rows are the forward lean's and the trunk turn's slopes, each with minus its value as the target."""
    model = T2
    names, g = list(model.joint_names), torch.Generator().manual_seed(0)
    pitch, roll, yaw = (names.index(f"base_j_{a}") for a in ("pitch", "roll", "yaw"))
    q = 2 * torch.rand(64, len(names), generator=g, dtype=F64) - 1
    heading = 3 * torch.rand(64, generator=g, dtype=F64) - 1.5
    stance = _stance(heading)
    standing = standing_posture(model, stance, heading=0.0)
    rows, target = _upright_rows(q, torch.ones_like(q), heading, standing, model)
    torch.testing.assert_close(target[:, 0], -forward_lean(q, stance, model, heading=0.0))
    torch.testing.assert_close(target[:, 1], -posture_offset(q, standing, model)[:, yaw])
    want = torch.zeros_like(rows)
    for col in (pitch, roll):
        h = torch.zeros_like(q)
        h[:, col] = 1e-6
        want[:, 0, col] = (forward_lean(q + h, stance, model, heading=0.0) - forward_lean(q - h, stance, model, heading=0.0)) / 2e-6
    want[:, 1, yaw] = 1
    torch.testing.assert_close(rows, want, rtol=0, atol=1e-7)


def test_the_upright_rows_go_the_short_way_round():
    """The upright rows turn the trunk the short way round, right an upside-down bow and give zero when frozen."""
    names = list(T2.joint_names)
    pitch, yaw = names.index("base_j_pitch"), names.index("base_j_yaw")
    heading = torch.tensor([math.pi - 0.1], dtype=F64)
    standing = standing_posture(T2, _stance(heading), heading=0.0)
    free = torch.ones_like(standing)
    for off, want in ((0.2 - 2 * math.pi, -0.2), (math.pi - 0.01, 0.01 - math.pi), (math.pi + 0.01, math.pi - 0.01)):
        q = standing.clone()
        q[:, yaw] += off
        assert _upright_rows(q, free, heading, standing, T2)[1][0, 1] == pytest.approx(want, abs=1e-9)
    zero = torch.zeros(1, dtype=F64)
    standing = standing_posture(T2, _stance(zero), heading=0.0)
    q = standing.clone()
    q[:, pitch] = 2.9
    rows, target = _upright_rows(q, free, zero, standing, T2)
    assert target[0, 0] == pytest.approx(T2.home_lean[0] - 2.9, abs=1e-9)
    assert float(rows[0, 0, pitch]) == pytest.approx(1.0, abs=1e-9)
    rows, target = _upright_rows(q, torch.zeros_like(q), zero, standing, T2)
    none = torch.zeros(1, 1, len(names)), torch.zeros(1, 6, len(names))
    assert not _null_space_step(_null_space_off(*none), rows, target, damping=GN_DAMPING).any()


@pytest.mark.parametrize("seed", [0, 1])
def test_upright_last_moves_only_what_the_levels_above_leave(monkeypatch, seed):
    """The upright last level lowers bow and turn without moving the soles, the hand, the CoM or the side lean."""
    # The lean limit is lifted so that the two calls differ only by the last level.
    from dataclasses import replace

    from cutamp.optimization.ik import projection

    monkeypatch.setattr(projection, "GN_LEAN_BACK", 10.0)
    stack, _ = _synthetic(seed, coll=True)
    q, jac, jac_com, com, jac_sole, region = stack[0], stack[2], stack[3], stack[4], stack[8], stack[10]
    heading = (2 * torch.rand(len(q), generator=torch.Generator().manual_seed(1)) - 1) * 0.8
    stance, scale = _stance(heading), posture_scale(T2, "cpu")
    standing, yaw = standing_posture(T2, stance, heading=0.0), T2.joint_names.index("base_j_yaw")
    upright = dict(upright_last=True, model=replace(T2, deepest_bow=-10.0))  # every row past the deepest bow
    step, _, step12 = _step(stack, heading=heading, scale=scale, **upright)
    per_row = _step(stack, heading=heading, scale=scale.expand(len(q), -1), **upright)[0]
    torch.testing.assert_close(per_row, step)                        # joint weights given one set a row
    upright_rows = projection._upright_rows
    monkeypatch.setattr(projection, "_upright_rows", lambda *a: (upright_rows(*a)[0], 0 * upright_rows(*a)[1]))
    step4 = _step(stack, heading=heading, scale=scale, **upright)[0]
    d5 = step - step4
    moved = d5.norm(dim=-1) > 1e-4
    assert int(moved.sum()) >= 40
    contact = stack[11][0][:, 0] > 0
    assert bool(contact.any()) and not bool(d5[contact].any())       # a row in contact takes the shorter step

    def off_upright(s):
        turn = posture_offset(q + s, standing, T2)[:, yaw]
        return forward_lean((q + s).to(F64), stance, T2, heading=0.0) ** 2 + turn ** 2

    assert bool((off_upright(step) < off_upright(step4))[moved].all())
    side = _side_lean_row(q + step12, torch.ones_like(q), heading, T2)[0].to(q.dtype)
    for rows in (jac_sole, jac, jac_com, side):
        assert float((rows @ d5.unsqueeze(-1))[moved].abs().max()) < 1e-6
    after12, after = (com + (jac_com @ s.unsqueeze(-1)).squeeze(-1) for s in (step12, step))
    inside = _violation(region, after12) <= 0
    assert bool((_violation(region, after)[inside] <= 1e-6).all())


def test_upright_last_acts_only_past_peoples_deepest_bow():
    """A row bowing past the deepest bow takes the upright form and any other row the posture cost, bit for bit."""
    from dataclasses import replace

    stack, _ = _synthetic(0, coll=True)
    q = stack[0]
    heading = (2 * torch.rand(len(q), generator=torch.Generator().manual_seed(1)) - 1) * 0.8
    on = dict(heading=heading, scale=posture_scale(T2, "cpu"))
    upright = _step(stack, upright_last=True, model=replace(T2, deepest_bow=-10.0), **on)[0]  # every row past it
    posture = _step(stack, **on)[0]
    assert bool((upright != posture).any(-1).sum() >= 40)
    none_past = _step(stack, upright_last=True, model=replace(T2, deepest_bow=10.0), **on)[0]
    assert torch.equal(none_past, posture)
    cap = float(forward_lean(q.to(F64), _stance(heading), T2, heading=0.0).median())
    some = _step(stack, upright_last=True, model=replace(T2, deepest_bow=cap), **on)[0]
    as_upright, as_posture = (some == upright).all(-1), (some == posture).all(-1)
    assert bool((as_upright & ~as_posture).any()) and bool((as_posture & ~as_upright).any())
    off = (forward_lean(q.to(F64), _stance(heading), T2, heading=0.0) - cap).abs() > 0.5  # far from the cap
    assert bool(off.any()) and bool((as_upright | as_posture)[off].all())
    # with the upright form off, the deepest bow is not read
    assert torch.equal(posture, _step(stack, model=replace(T2, deepest_bow=-10.0), **on)[0])


def test_upright_last_is_off_by_default(monkeypatch):
    from cutamp.optimization.ik import projection

    stack, _ = _synthetic(0, coll=True)
    monkeypatch.setattr(projection, "_upright_rows", lambda *a: pytest.fail("the upright rows ran"))
    _step(stack, scale=posture_scale(T2, "cpu"))


def test_a_posture_is_upright_last_in_its_refreshes_only(monkeypatch):
    """settled_posture runs its eight start stages without the upright form and its refreshes with it."""
    from cutamp.optimization.ik import projection

    seen = []
    monkeypatch.setattr(projection, "gn_project_balanced",
                        lambda world, q, target, arms, **k: seen.append((k["iters"], k["upright_last"])) or q)
    monkeypatch.setattr("cutamp.optimization.objective.balance.hand_poses", lambda *a, **k: torch.eye(4)[None])
    projection.settled_posture(None, torch.zeros(1, 3), torch.eye(4)[None], "left", None, heading=0.0)
    assert seen == [(5, False)] * 8 + [(3, True)] * 12


def _lean_step(lean, pull=0.0, limit=True):
    """Return each row's lean after levels 1-2 step from ``lean`` with the hand pulling the pitch by ``pull``."""
    from unittest import mock

    from cutamp.optimization.ik.projection import _balanced_step

    dof, B, pitch = len(T2.joint_names), len(lean), UPRIGHT[0]
    q = torch.zeros(B, dof)
    q[:, pitch] = lean + T2.home_lean[0]
    jac, r = torch.zeros(B, 6, dof), torch.zeros(B, 6)
    if pull:
        jac[:, 0, pitch], r[:, 0] = 1.0, pull
    with mock.patch.object(projection, "GN_LEAN_BACK", projection.GN_LEAN_BACK if limit else 10.0):
        step = _balanced_step(q, r, jac, torch.zeros(B, 2, dof), torch.zeros(B, 2), -3 * torch.ones(dof),
                              3 * torch.ones(dof), torch.ones(B, dof), torch.zeros(B, 12, dof), torch.zeros(B, 12),
                              _rectangle_region(HALF, B), heading=torch.zeros(B), scale=torch.ones(dof, dtype=F64),
                              standing=None, model=T2)[2]
    return lean + step[:, pitch]


def test_a_trunk_leaning_back_past_the_limit_is_brought_back_to_it():
    """Level 1 brings a trunk 0.25 rad back to just inside the lean limit and moves a 1 rad fold toward it."""
    from cutamp.optimization.ik.projection import GN_LEAN_BACK, GN_LEAN_MARGIN, GN_STEP_CLAMP

    assert GN_LEAN_BACK == pytest.approx(math.radians(10))
    after = _lean_step(torch.tensor([-0.25, -1.0]))
    assert float(after[0]) == pytest.approx(-(GN_LEAN_BACK - GN_LEAN_MARGIN), abs=1e-5)
    assert float(after[1]) == pytest.approx(-1.0 + GN_STEP_CLAMP, abs=1e-5)


def test_the_hand_cannot_pull_the_trunk_back_past_the_limit():
    """A hand pulling the trunk back is held at the lean limit, and a pull forward is unchanged."""
    from cutamp.optimization.ik.projection import GN_LEAN_BACK, GN_LEAN_MARGIN

    lean = torch.tensor([-0.1])
    assert float(_lean_step(lean, pull=-0.3, limit=False)) == pytest.approx(-0.25, abs=1e-5)
    assert float(_lean_step(lean, pull=-0.3)) == pytest.approx(-(GN_LEAN_BACK - GN_LEAN_MARGIN), abs=1e-5)
    torch.testing.assert_close(_lean_step(lean, pull=0.3), _lean_step(lean, pull=0.3, limit=False), rtol=0, atol=1e-7)


@pytest.mark.parametrize("coll", [False, True])
def test_no_step_carries_a_trunk_back_past_the_limit(coll, monkeypatch):
    """No step carries a trunk past the lean limit or one past it further back, and every free trunk past it returns."""
    from cutamp.optimization.ik.projection import GN_LEAN_BACK, _forward_lean_row

    stack, _ = _synthetic(4, coll=coll)
    q = stack[0]
    row, lean = _forward_lean_row(q, torch.ones_like(q), torch.zeros(len(q)), T2)
    row, inside = row[:, 0] * stack[7].to(row.dtype), lean >= -GN_LEAN_BACK

    def counts(steps):
        after = [lean + (row * s.to(row.dtype)).sum(-1) for s in steps]
        return ([int((inside & (a < -GN_LEAN_BACK - 1e-6)).sum()) for a in after],
                [int((~inside & (a < lean - 1e-6)).sum()) for a in after],
                [int((~inside & (a > lean + 1e-6)).sum()) for a in after])

    crossing, further, back = counts(_step(stack))
    assert crossing == further == [0, 0, 0] and back == [int((~inside).sum())] * 3, (crossing, further, back)
    # Without the limit some steps cross, so the rows are not vacuous.
    monkeypatch.setattr(projection, "GN_LEAN_BACK", 10.0)
    crossing, further, _ = counts(_step(stack))
    assert min(crossing) >= 1 and min(further) >= 17, (crossing, further)
