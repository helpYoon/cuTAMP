"""CPU tests for the balance-first GN core (cutamp/optimization/ik/projection.py)."""
import math

import pytest
import roma
import torch

from cutamp.optimization.ik import projection
from cutamp.optimization.ik.projection import (
    GN_COM_MARGIN,
    GN_DAMPING,
    _balanced_step,
    _null_space_step,
    _rotmat_to_rotvec,
    _row_layout,
    _side_lean_row,
    _upright_rows,
)
from cutamp.optimization.objective.posture_cost import posture_cost, posture_offset, posture_scale, standing_posture
from cutamp.optimization.objective.step_costs import forward_lean
from cutamp.robots import load_model
from cutamp.robots.t1 import REAL_LEGS

#: The base's pitch and roll columns, which the lean levels read.
UPRIGHT = (list(REAL_LEGS.joint_names).index("base_j_pitch"), list(REAL_LEGS.joint_names).index("base_j_roll"))
F64 = torch.float64


#: The half-widths (x, y) of the synthetic balance region, metres.
HALF = (0.087, 0.13)


def _rectangle_region(half, rows):
    """A rectangle as a region: four planes about a centre at 0."""
    normals = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]).expand(rows, 4, 2)
    bounds = torch.tensor([half[0], half[0], half[1], half[1]]).expand(rows, 4)
    return normals, bounds, torch.zeros(rows, 2)


def _stance(heading):
    """``[B, 2, 3]`` float64: both soles at the origin, each turned ``heading`` ``[B]``: the stance whose heading the
    lean levels read and whose standing posture the last level measures from."""
    stance = torch.zeros(len(heading), 2, 3, dtype=F64)
    stance[..., 2] = heading.to(F64)[:, None]
    return stance


def _step(args, region=None, heading=None, **kwargs):
    """``_balanced_step`` on ``_synthetic``'s argument tuple, on ``region`` (default: its own rectangle) and
    ``heading`` (default: 0 on every row), the last level measuring from the standing posture on :func:`_stance`."""
    region = args[10] if region is None else region
    heading = torch.zeros(len(args[0]), dtype=args[0].dtype) if heading is None else heading
    return _balanced_step(*args[:10], region, *args[11:], upright=UPRIGHT, heading=heading,
                          standing=standing_posture(REAL_LEGS, _stance(heading)), model=REAL_LEGS, **kwargs)


def _violation(region, com):
    normals, bounds, _ = region
    return ((normals * com.unsqueeze(-2)).sum(-1) - bounds).amax(-1)


def _synthetic(seed, B=64, coll=False):
    """``(stack, blocks)``: one ``_balanced_step`` argument tuple on four dep-major ``B``-row
    blocks of the real legs' cspace and its four per-block slices, with 12 synthetic sole rows, a rectangular
    balance region ``HALF`` about 0 and, with ``coll``, a synthetic collision row, in contact on about half the rows,
    and the preference levels on (:func:`_step` adds their columns and heading). Some joints sit on a limit and some
    CoM rows are outside, so every active set fires."""
    g = torch.Generator().manual_seed(seed)
    dof = len(REAL_LEGS.joint_names)
    lower = -(2 * torch.rand(dof, generator=g) + 0.2)
    upper = 2 * torch.rand(dof, generator=g) + 0.2
    half = HALF
    col_mask, _ = _row_layout(REAL_LEGS, ("left", "left", "right", "right"), 4 * B, dof, torch.device("cpu"),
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
    # The preference levels run beside the collision row only, and change none of the planes or frozen sets above
    # them: levels 1-2's step is bitwise the one they take without them, and a row in contact takes levels 1-2's
    # alone. The lean's limit is lifted for this: its row is held on the whole step, so a preference can switch it on.
    monkeypatch.setattr(projection, "GN_LEAN_BACK", 10.0)
    step, step3, step12 = _step(stack)
    assert torch.equal(step3, step12) != coll and torch.equal(step, step3) != coll
    if coll:
        assert torch.equal(step12, _step(stack[:-1] + (False,))[0])
        in_contact = stack[11][0][:, 0] > 0
        assert bool(in_contact.any()) and torch.equal(step[in_contact], step12[in_contact])


def test_the_centring_never_carries_the_com_out(monkeypatch):
    # A row takes the levels above where the centring's step would carry the CoM past a side that levels 1-2's step
    # leaves it inside (linear, as levels 1-2's pushes are tested). The centring never pulls that far on these rows,
    # so here it pushes outward.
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

    # The pins on an interleaved arm order, against a layout built block by block.
    # The base columns are free: the sole rows hold the stance.
    dof = len(REAL_LEGS.joint_names)
    layout, is_left = _row_layout(REAL_LEGS, ("left", "right", "left", "right"), 12, dof, torch.device("cpu"),
                                  torch.float32)
    expected = torch.ones(12, dof)
    expected[0:3, REAL_LEGS.right_arm] = 0
    expected[3:6, REAL_LEGS.left_arm] = 0
    expected[6:9, REAL_LEGS.right_arm] = 0
    expected[9:12, REAL_LEGS.left_arm] = 0
    assert torch.equal(layout, expected)
    assert torch.equal(is_left, torch.tensor([True, False, True, False]).repeat_interleave(3))
    with pytest.raises(ValueError):  # rows that don't split into equal dep blocks
        _row_layout(REAL_LEGS, ("left", "right"), 5, dof, torch.device("cpu"), torch.float32)
    with pytest.raises(ValueError):  # an arm that is neither left nor right
        _row_layout(REAL_LEGS, ("left", "up"), 4, dof, torch.device("cpu"), torch.float32)


@pytest.mark.parametrize("coll", [False, True])
def test_region_step_stack_matches_per_dep(coll):
    # Every op is row-wise and the active-set rounds always run in full, so no row's step depends on which other deps
    # share its call.
    for seed in range(10):
        stack, blocks = _synthetic(seed, coll=coll)
        steps, per_dep = _step(stack), [_step(b) for b in blocks]
        for k in range(3):
            assert torch.equal(steps[k], torch.cat([s[k] for s in per_dep]))


def test_a_corner_takes_two_balance_rows():
    g = torch.Generator().manual_seed(0)
    dof, B = len(REAL_LEGS.joint_names), 32
    half = HALF
    q, lower, upper = torch.zeros(B, dof), -3 * torch.ones(dof), 3 * torch.ones(dof)
    jac_com = 0.05 * torch.randn(B, 2, dof, generator=g)
    com = (torch.tensor(half) * 1.02).expand(B, 2)                # past +x and +y at once
    region = _rectangle_region(half, B)
    step12 = _balanced_step(q, torch.zeros(B, 6), 0.4 * torch.randn(B, 6, dof, generator=g), jac_com, com, lower,
                            upper, torch.ones(B, dof), 0.3 * torch.randn(B, 12, dof, generator=g),
                            torch.zeros(B, 12), region)[2]
    landed = com + (jac_com @ step12.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(landed, (torch.tensor(half) - GN_COM_MARGIN).expand(B, 2), rtol=0, atol=1e-4)


def _double(x):
    """``x``, or each item of a tuple ``x``, in float64 where it is a float tensor."""
    if isinstance(x, tuple):
        return tuple(_double(y) for y in x)
    return x.double() if torch.is_tensor(x) and x.is_floating_point() else x


def test_a_moved_region_gives_the_same_steps():
    # _balanced_step reads the planes and the CoM about the region's centre: a region and a CoM moved
    # together by a planar offset give the same three steps.
    # Float64: in float32 the offset rounds the bounds and the CoM by an ulp, which the solves amplify to about 1e-6.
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
    # A stepped plan's side lean (step_costs.side_lean, the trunk's up axis along the left of the stance's heading) as
    # one row. Nothing above it here, so the row's own columns show: at heading 0 the roll alone moves and the forward
    # bow stays; a quarter turn on, the pitch does.
    from cutamp.optimization.objective.step_costs import side_lean

    dof, B = len(REAL_LEGS.joint_names), 3
    q = torch.zeros(B, dof)
    q[:, UPRIGHT[0]], q[:, UPRIGHT[1]] = 0.3, 0.2                                      # bowed forward and leaning
    heading = torch.tensor([0.0, math.pi / 2, 0.7])
    stance = torch.zeros(B, 2, 3)
    stance[..., 2] = heading[:, None]
    rows, target = _side_lean_row(q, UPRIGHT, torch.ones(B, dof), heading)
    d = _null_space_step(torch.zeros(B, 1, dof), torch.zeros(B, 6, dof), rows, target).to(q.dtype)
    before, after = side_lean(q, stance, REAL_LEGS).abs(), side_lean(q + d, stance, REAL_LEGS).abs()
    assert bool((after < 0.2 * before).all())
    assert float(d[0, UPRIGHT[0]]) == 0 and float(d[0, UPRIGHT[1]]) < 0
    assert float(d[1, UPRIGHT[0]].abs()) > 5 * float(d[1, UPRIGHT[1]].abs())
    assert not d[:, [i for i in range(dof) if i not in UPRIGHT]].any()


def test_with_a_heading_the_side_lean_comes_before_the_centring(monkeypatch):
    # A stepped plan's lower levels, in the order its plans are ranked by: level 3 the side lean, level 4 the CoM toward
    # the centre in what the side lean leaves, then level 5 the least human posture cost in what both leave (``d4``
    # holds levels 4 and 5). Levels 1-2 are as without the heading; no lower level moves the soles or the hand; levels
    # 4-5 keep the side lean where level 3 put it; and the whole step crosses no plane that levels 1-2's leaves the CoM
    # inside. The lean's limit is lifted: it is the one thing levels 1-2 read the heading for, and these rows' random
    # trunks are past it.
    from unittest import mock

    from cutamp.optimization.ik import projection
    from cutamp.optimization.objective.step_costs import side_lean

    monkeypatch.setattr(projection, "GN_LEAN_BACK", 10.0)

    stack, _ = _synthetic(0, coll=True)
    q, jac, jac_com, com, jac_sole, region = stack[0], stack[2], stack[3], stack[4], stack[8], stack[10]
    heading = (2 * torch.rand(len(q), generator=torch.Generator().manual_seed(1)) - 1) * 0.8
    stance = torch.zeros(len(q), 2, 3)
    stance[..., 2] = heading[:, None]
    # Every level on the T1's weights, as the planner's IK runs them (gn_project_balanced's scale): level 5's cost is
    # the one posture_cost measures below.
    scale = posture_scale(REAL_LEGS, "cpu")
    step, step3, step12 = _step(stack, heading=heading, scale=scale)
    assert torch.equal(step12, _step(stack, scale=scale)[2])  # levels 1-2 do not read the heading
    d3, d4 = step3 - step12, step - step3
    leaned = d3.norm(dim=-1) > 1e-3
    centred = leaned & (d4.norm(dim=-1) > 1e-3)
    assert int(leaned.sum()) >= 40 and int(centred.sum()) >= 40
    for rows in (jac_sole, jac):
        assert float((rows @ d3.unsqueeze(-1))[leaned].abs().max()) < 1e-6
        assert float((rows @ d4.unsqueeze(-1))[centred].abs().max()) < 1e-6
    lean12, lean3 = (side_lean(q + s, stance, REAL_LEGS).abs() for s in (step12, step3))
    assert bool((lean3[leaned] < lean12[leaned]).all())
    row = _side_lean_row(q + step12, UPRIGHT, torch.ones_like(q), heading)[0].to(q.dtype)
    assert float((row @ d4.unsqueeze(-1))[centred].abs().max()) < 1e-6

    def after(s):
        return com + (jac_com @ s.unsqueeze(-1)).squeeze(-1)

    assert float(after(step)[centred].norm(dim=-1).median()) < float(after(step3)[centred].norm(dim=-1).median())

    # Level 5 alone, the whole step against the same call with its step zeroed. Its solve has three rows above it, the
    # side lean's and the CoM's two, and its step is in their null space; it lowers the posture cost wherever it moves
    # a row, and moves neither the soles, the hand, the CoM nor the side lean.
    real, calls = projection._posture_step, []

    def spy(ja, jac, target, extra=None):
        out = real(ja, jac, target, extra)
        calls.append((extra, out))
        return out

    with mock.patch.object(projection, "_posture_step", spy):
        assert torch.equal(_step(stack, heading=heading, scale=scale)[0], step)
    extra, dq5 = calls[-1]                                   # the last active-set round's: the step it returns
    assert extra.shape[1] == 3
    # Under 1e-6, as the other null-space checks below: the projector's eps leak is about eps / s^2 of the step along
    # a direction the rows above hold at singular value s, so on these rows (s down to 6e-4) it is not a fixed share.
    assert float((extra @ dq5.unsqueeze(-1)).abs().max()) < 1e-6
    with mock.patch.object(projection, "_posture_step", lambda ja, jac, target, extra=None: torch.zeros_like(target)):
        step4 = _step(stack, heading=heading, scale=scale)[0]
    d5 = step - step4
    moved = d5.norm(dim=-1) > 1e-4
    assert int(moved.sum()) >= 40
    cost4, cost5 = (posture_cost(q + s, stance, REAL_LEGS) for s in (step4, step))
    assert bool((cost5[moved] < cost4[moved]).all())
    for rows in (jac_sole, jac, jac_com, row):
        assert float((rows @ d5.unsqueeze(-1))[moved].abs().max()) < 1e-6
    kept_inside = _violation(region, after(step12)) <= 0
    assert bool((_violation(region, after(step))[kept_inside] <= 1e-6).all())
    assert bool((_violation(region, after(step3))[kept_inside] <= 1e-6).all())


def _null_space_step_then(ja, jac, rows, target, extra=None):
    """``projection._null_space_step`` at 198905c, before its projections moved into ``_null_space_off``: frozen as
    the oracle the refactor must equal bit for bit."""
    f64, eps = torch.float64, 1e-9

    def eye(n):
        return torch.eye(n, device=jac.device, dtype=f64)

    ja, jac, rows, target = ja.to(f64), jac.to(f64), rows.to(f64), target.to(f64)
    rows0 = rows
    ja_pinv = ja.mT @ torch.linalg.inv_ex(ja @ ja.mT + eps * eye(ja.shape[1]))[0]
    jn = jac - (jac @ ja_pinv) @ ja
    s_inv = torch.linalg.inv_ex(jn @ jac.mT + eps * eye(6))[0]

    def off(x):
        x = x - (x @ ja_pinv) @ ja
        return x - ((x @ jac.mT) @ s_inv) @ jn

    rows = off(rows)
    if extra is not None:
        extra = extra.to(f64)
        en = off(extra)
        rows = rows - ((rows @ extra.mT) @ torch.linalg.inv_ex(en @ extra.mT + eps * eye(extra.shape[1]))[0]) @ en
    damping = (GN_DAMPING + (target * target).sum(-1)).view(-1, 1, 1)
    y = torch.linalg.solve_ex(rows @ rows0.mT + damping * eye(rows.shape[1]), target.unsqueeze(-1))[0]
    return (rows.mT @ y).squeeze(-1)


def test_null_space_step_is_unchanged_by_the_refactor():
    # As the levels call it: level 1's rows in float64, the hand rows in float32, a level's own rows in float64.

    dof = len(REAL_LEGS.joint_names)
    for seed in range(3):
        g = torch.Generator().manual_seed(seed)
        ja = torch.randn(16, 15, dof, generator=g, dtype=F64)
        jac = torch.randn(16, 6, dof, generator=g)
        rows, target = torch.randn(16, 2, dof, generator=g, dtype=F64), torch.randn(16, 2, generator=g, dtype=F64)
        extra = torch.randn(16, 3, dof, generator=g, dtype=F64)
        for e in (None, extra):
            assert torch.equal(_null_space_step(ja, jac, rows, target, extra=e),
                               _null_space_step_then(ja, jac, rows, target, extra=e))


def test_posture_step_is_the_null_space_step_with_identity_rows():
    # Where the projector off the rows above is exact, the closed form is the damped least squares of identity rows.
    # Columns 14 and 15 are pinned, as _balanced_step masks them: zero in every Jacobian and in the target.
    from cutamp.optimization.ik.projection import _posture_step

    g = torch.Generator().manual_seed(0)
    B, dof = 3, 16
    keep = torch.ones(B, dof, dtype=F64)
    keep[:, 14:] = 0
    ja, jac, extra = (torch.randn(B, m, dof, generator=g, dtype=F64) * keep.unsqueeze(1) for m in (4, 6, 3))
    t = torch.randn(B, dof, generator=g, dtype=F64) * keep
    t = t / t.norm(dim=-1, keepdim=True)
    s = torch.linalg.svdvals(torch.cat([ja, jac, extra], 1)).amin(-1)             # [B]
    assert bool((s >= 0.1).all())
    d = GN_DAMPING + (t * t).sum(-1)
    want = _null_space_step(ja, jac, torch.diag_embed(keep), t, extra)
    got = _posture_step(ja, jac, t, extra)
    assert bool(((got - want).abs().amax(-1) <= 10 * 1e-9 / (s ** 2 * d)).all())  # the eps leak, 10x
    assert not bool(got[:, 14:].any())


def test_with_weights_one_levels_one_to_four_are_unchanged(monkeypatch):
    from cutamp.optimization.ik import projection

    stack, _ = _synthetic(0, coll=True)
    ones = torch.ones(stack[0].shape[1], dtype=F64)
    for got, want in zip(_balanced_step(*stack[:12], centre=False, scale=ones),
                         _balanced_step(*stack[:12], centre=False)):
        assert torch.equal(got, want)
    monkeypatch.setattr(projection, "_posture_step", lambda ja, jac, target, extra=None: torch.zeros_like(target))
    for got, want in zip(_step(stack, scale=ones), _step(stack)):
        assert torch.equal(got, want)


def test_a_heavier_joint_moves_less():
    # A weight of 100 on one free column (its Jacobian columns scaled by 1/10 in every level, its step scaled back).
    stack, _ = _synthetic(0, coll=True)
    col = REAL_LEGS.joint_names.index("base_j_yaw")
    assert bool(stack[7][:, col].all())                                        # free on every row
    scale = torch.ones(stack[0].shape[1], dtype=F64)
    scale[col] = 100 ** -0.5
    light, heavy = _step(stack)[0], _step(stack, scale=scale)[0]
    assert float(heavy[:, col].abs().sum()) < float(light[:, col].abs().sum())


@pytest.mark.parametrize("robot", ["t1", "t2"])
def test_the_upright_rows_are_the_slopes_of_the_bow_and_the_turn(robot):
    # Row 0 the forward lean's slopes in the base's pitch and roll, row 1 the trunk's turn from the stance's heading;
    # both targets are minus the value. The T2's home leans 0.05 rad back: the lean is measured from it.
    model = load_model(robot)
    names, g = list(model.joint_names), torch.Generator().manual_seed(0)
    pitch, roll, yaw = (names.index(f"base_j_{a}") for a in ("pitch", "roll", "yaw"))
    q = 2 * torch.rand(64, len(names), generator=g, dtype=F64) - 1
    heading = 3 * torch.rand(64, generator=g, dtype=F64) - 1.5
    stance = _stance(heading)
    standing = standing_posture(model, stance)
    rows, target = _upright_rows(q, torch.ones_like(q), heading, standing, model)
    torch.testing.assert_close(target[:, 0], -forward_lean(q, stance, model))
    torch.testing.assert_close(target[:, 1], -posture_offset(q, standing, model)[:, yaw])
    want = torch.zeros_like(rows)
    for col in (pitch, roll):
        h = torch.zeros_like(q)
        h[:, col] = 1e-6
        want[:, 0, col] = (forward_lean(q + h, stance, model) - forward_lean(q - h, stance, model)) / 2e-6
    want[:, 1, yaw] = 1
    torch.testing.assert_close(rows, want, rtol=0, atol=1e-7)


def test_the_upright_rows_go_the_short_way_round():
    # A trunk 0.2 rad off the stance's heading, its yaw stored a whole turn away, turns back by 0.2 rad, not on by 6.1;
    # one 0.01 rad short of the half turn goes back, one 0.01 rad past it goes on round. A trunk bowed 2.9 rad (upside
    # down) is sent back to upright. With its columns frozen the level gives exactly zero.
    names = list(REAL_LEGS.joint_names)
    pitch, yaw = names.index("base_j_pitch"), names.index("base_j_yaw")
    heading = torch.tensor([math.pi - 0.1], dtype=F64)
    standing = standing_posture(REAL_LEGS, _stance(heading))
    free = torch.ones_like(standing)
    for off, want in ((0.2 - 2 * math.pi, -0.2), (math.pi - 0.01, 0.01 - math.pi), (math.pi + 0.01, math.pi - 0.01)):
        q = standing.clone()
        q[:, yaw] += off
        assert _upright_rows(q, free, heading, standing, REAL_LEGS)[1][0, 1] == pytest.approx(want, abs=1e-9)
    zero = torch.zeros(1, dtype=F64)
    standing = standing_posture(REAL_LEGS, _stance(zero))
    q = standing.clone()
    q[:, pitch] = 2.9
    rows, target = _upright_rows(q, free, zero, standing, REAL_LEGS)
    assert target[0, 0] == pytest.approx(REAL_LEGS.home_lean[0] - 2.9, abs=1e-9)
    assert float(rows[0, 0, pitch]) == pytest.approx(1.0, abs=1e-9)
    rows, target = _upright_rows(q, torch.zeros_like(q), zero, standing, REAL_LEGS)
    none = torch.zeros(1, 1, len(names)), torch.zeros(1, 6, len(names))
    assert not _null_space_step(*none, rows, target, damping=GN_DAMPING).any()


@pytest.mark.parametrize("seed", [0, 1])
def test_upright_last_moves_only_what_the_levels_above_leave(monkeypatch, seed):
    # The last level in its upright form against the same call with its target zeroed: where it moves a row it lowers
    # bow^2 + turn^2, and it moves neither the soles, the hand, the CoM nor the side lean. Projected once, seed 1's
    # rows move the soles up to 1 mm: the damping is small and some rows have almost no freedom left. The lean's limit is
    # lifted: where the last level alone decides whether a step crosses it, the two calls differ by the level above too.
    from cutamp.optimization.ik import projection

    monkeypatch.setattr(projection, "GN_LEAN_BACK", 10.0)
    stack, _ = _synthetic(seed, coll=True)
    q, jac, jac_com, com, jac_sole, region = stack[0], stack[2], stack[3], stack[4], stack[8], stack[10]
    heading = (2 * torch.rand(len(q), generator=torch.Generator().manual_seed(1)) - 1) * 0.8
    stance, scale = _stance(heading), posture_scale(REAL_LEGS, "cpu")
    standing, yaw = standing_posture(REAL_LEGS, stance), REAL_LEGS.joint_names.index("base_j_yaw")
    step, _, step12 = _step(stack, heading=heading, scale=scale, upright_last=True)
    per_row = _step(stack, heading=heading, scale=scale.expand(len(q), -1), upright_last=True)[0]
    torch.testing.assert_close(per_row, step)                        # the weight fit's joint weights, one set a row
    upright_rows = projection._upright_rows
    monkeypatch.setattr(projection, "_upright_rows", lambda *a: (upright_rows(*a)[0], 0 * upright_rows(*a)[1]))
    step4 = _step(stack, heading=heading, scale=scale, upright_last=True)[0]
    d5 = step - step4
    moved = d5.norm(dim=-1) > 1e-4
    assert int(moved.sum()) >= 40
    contact = stack[11][0][:, 0] > 0
    assert bool(contact.any()) and not bool(d5[contact].any())       # a row in contact takes the shorter step

    def off_upright(s):
        turn = posture_offset(q + s, standing, REAL_LEGS)[:, yaw]
        return forward_lean((q + s).to(F64), stance, REAL_LEGS) ** 2 + turn ** 2

    assert bool((off_upright(step) < off_upright(step4))[moved].all())
    side = _side_lean_row(q + step12, UPRIGHT, torch.ones_like(q), heading)[0].to(q.dtype)
    for rows in (jac_sole, jac, jac_com, side):
        assert float((rows @ d5.unsqueeze(-1))[moved].abs().max()) < 1e-6
    after12, after = (com + (jac_com @ s.unsqueeze(-1)).squeeze(-1) for s in (step12, step))
    inside = _violation(region, after12) <= 0
    assert bool((_violation(region, after)[inside] <= 1e-6).all())


def test_upright_last_is_off_by_default(monkeypatch):
    from cutamp.optimization.ik import projection

    stack, _ = _synthetic(0, coll=True)
    monkeypatch.setattr(projection, "_upright_rows", lambda *a: pytest.fail("the upright rows ran"))
    _step(stack, scale=posture_scale(REAL_LEGS, "cpu"))


def test_a_posture_is_upright_last_in_its_refreshes_only(monkeypatch):
    # The start's eight stages keep the least human posture cost; the refreshes after it, one stage each, do not.
    from cutamp.optimization.ik import projection

    seen = []
    monkeypatch.setattr(projection, "gn_project_balanced",
                        lambda world, q, target, arms, **k: seen.append((k["iters"], k["upright_last"])) or q)
    monkeypatch.setattr("cutamp.optimization.objective.balance.hand_poses", lambda *a: torch.eye(4)[None])
    projection.settled_posture(None, torch.zeros(1, 3), torch.eye(4)[None], "left", None)
    assert seen == [(5, False)] * 8 + [(3, True)] * 12


def _lean_step(lean, pull=0.0, limit=True):
    """``_balanced_step``'s levels 1-2 on rows standing on a stance of heading 0 with the trunk leaning ``lean``
    ``[B]`` (radians from home's, negative back; on that heading the lean is the base's pitch less home's), no balance,
    sole or collision row acting, and the hand asking the base's pitch for ``pull`` more. Returns each row's lean
    after the step. ``limit`` False: the call without a heading, which has no lean row."""
    from cutamp.optimization.ik.projection import _balanced_step

    dof, B, pitch = len(REAL_LEGS.joint_names), len(lean), UPRIGHT[0]
    q = torch.zeros(B, dof)
    q[:, pitch] = lean + REAL_LEGS.home_lean[0]
    jac, r = torch.zeros(B, 6, dof), torch.zeros(B, 6)
    if pull:
        jac[:, 0, pitch], r[:, 0] = 1.0, pull
    on = dict(heading=torch.zeros(B), model=REAL_LEGS) if limit else {}
    step = _balanced_step(q, r, jac, torch.zeros(B, 2, dof), torch.zeros(B, 2), -3 * torch.ones(dof),
                          3 * torch.ones(dof), torch.ones(B, dof), torch.zeros(B, 12, dof), torch.zeros(B, 12),
                          _rectangle_region(HALF, B), **on)[2]
    return lean + step[:, pitch]


def test_a_trunk_leaning_back_past_the_limit_is_brought_back_to_it():
    # Level 1 holds the backward lean at GN_LEAN_BACK (10 degrees, the human reach data's bound): a row 0.25 rad back
    # ends GN_LEAN_MARGIN inside it in one step, one 1 rad back (a fold) moves toward it by the step box.
    from cutamp.optimization.ik.projection import GN_LEAN_BACK, GN_LEAN_MARGIN, GN_STEP_CLAMP

    assert GN_LEAN_BACK == pytest.approx(math.radians(10))
    after = _lean_step(torch.tensor([-0.25, -1.0]))
    assert float(after[0]) == pytest.approx(-(GN_LEAN_BACK - GN_LEAN_MARGIN), abs=1e-5)
    assert float(after[1]) == pytest.approx(-1.0 + GN_STEP_CLAMP, abs=1e-5)


def test_the_hand_cannot_pull_the_trunk_back_past_the_limit():
    # A trunk 0.1 rad back, inside the limit, whose hand asks the base to pitch 0.3 rad further back: without the
    # limit the step takes it to 0.25 rad back; with it the row is held at the limit. A pull forward is not changed.
    from cutamp.optimization.ik.projection import GN_LEAN_BACK, GN_LEAN_MARGIN

    lean = torch.tensor([-0.1])
    assert float(_lean_step(lean, pull=-0.3, limit=False)) == pytest.approx(-0.25, abs=1e-5)
    assert float(_lean_step(lean, pull=-0.3)) == pytest.approx(-(GN_LEAN_BACK - GN_LEAN_MARGIN), abs=1e-5)
    torch.testing.assert_close(_lean_step(lean, pull=0.3), _lean_step(lean, pull=0.3, limit=False), rtol=0, atol=1e-7)


@pytest.mark.parametrize("coll", [False, True])
def test_no_step_carries_a_trunk_back_past_the_limit(coll, monkeypatch):
    # On the synthetic rows, preferences on with ``coll``: none of the three steps a caller may take carries a trunk
    # that is inside the limit past it, nor one past it further back (linear, as the row is held), and every free
    # trunk past it comes back. Without the limit some steps do both: the rows are not vacuous. A step that would
    # cross is clipped at the limit, not refused: refused, a posture whose way upright passes the limit stalls there.
    from cutamp.optimization.ik.projection import GN_LEAN_BACK, _forward_lean_row

    stack, _ = _synthetic(3, coll=coll)
    q = stack[0]
    row, lean = _forward_lean_row(q, torch.ones_like(q), torch.zeros(len(q)), REAL_LEGS)
    row, inside = row[:, 0] * stack[7].to(row.dtype), lean >= -GN_LEAN_BACK

    def counts(steps):
        after = [lean + (row * s.to(row.dtype)).sum(-1) for s in steps]
        return ([int((inside & (a < -GN_LEAN_BACK - 1e-6)).sum()) for a in after],
                [int((~inside & (a < lean - 1e-6)).sum()) for a in after],
                [int((~inside & (a > lean + 1e-6)).sum()) for a in after])

    crossing, further, back = counts(_step(stack))
    assert crossing == further == [0, 0, 0] and min(back) >= 20, (crossing, further, back)
    monkeypatch.setattr(projection, "GN_LEAN_BACK", 10.0)
    crossing, further, _ = counts(_step(stack))
    assert min(crossing) >= 2 and min(further) >= 4, (crossing, further)
