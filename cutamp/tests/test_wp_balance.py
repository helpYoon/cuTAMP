"""Trajopt's balance code as Warp kernels (``cutamp.motion.wp_balance``) against its plain PyTorch reference: the
floor's push (``floor_wrench.make_floor_wrench_fn``), the CoM and ZMP costs (``forward_reference``) and the success
test's balance constraint (``violation_reference``). On frames made here for both robots (every joint moved, the base
tilted, the hip height from below the deepest squat to above upright, soles and the support frame turned in space,
quaternions off unit length, floors that push hard, barely, and pull), on stances with level and with turned soles:
each kernel's value is the reference's, and each hand-written gradient is the reference's autograd in float64, which
itself matches central differences."""

import math
from types import SimpleNamespace

import pytest
import torch

from cutamp.tests.conftest import needs_cuda

N_TOOLS, SOLE_TOOLS, SUPPORT_TOOL = 5, (1, 3), 4
N_LINKS, SOLE_LINKS = 14, (7, 11)
STANCES = {
    "level": [[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]],
    "turned": [[0.05, 0.12, 0.4], [-0.03, -0.1, -0.3]],  # the soles' yaws differ: the region has slanted sides
    "staggered": [[0.15, 0.1, 0.2], [-0.1, -0.12, 0.2]],
}
#: The most a kernel may differ from the float64 reference, as a share of the largest entry of the same column (the
#: last axis: a joint, a coordinate). Measured on these frames (both robots, all stances), the kernels are
#: at most 4.0e-7 off in value and 1.9e-6 in gradient, the float32 PyTorch reference itself 3.3e-7 and 2.2e-6; a
#: wrong term is of order 1.
VALUE_RTOL, GRADIENT_RTOL = 5e-6, 5e-5


def _model(robot):
    from cutamp.robots import load_model

    return load_model(robot)


def _frames(model, dtype, device, stance="level", batch=4, horizon=25, seed=0, spread=0.004):
    """A trajopt state of ``[batch, horizon]`` frames, its tensors leaves that require a gradient. The last row's
    frames are balanced on ``stance``: the mass centre and the ZMP within millimetres of its centroid."""
    from cutamp.motion.floor_wrench import base_axes
    from cutamp.optimization.objective.balance import physical_support_centroid

    gen = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64)  # noqa: E731
    names, dof = list(model.joint_names), len(model.joint_names)
    base = list(range(dof))[model.base]
    q = torch.tensor(model.home, dtype=torch.float64).repeat(batch, horizon, 1) + 0.3 * rand(batch, horizon, dof)
    # The hip height from below the deepest squat to above upright (the limits' table is clamped at both ends).
    lift = torch.linspace(-0.7, 0.2, batch * horizon, dtype=torch.float64)
    q[..., names.index("base_j_z")] += lift.reshape(batch, horizon)
    tau = 40.0 * rand(batch, horizon, dof)
    fz = 300.0 + 150.0 * rand(batch, horizon)
    # Around ZMP_FZ_FLOOR, none, and a floor that pulls.
    fz[0, :6] = torch.tensor([0.4, 0.999, 1.001, 0.0, -50.0, 3.0], dtype=torch.float64)
    tau[..., base[2]] = fz
    position = 0.3 * rand(batch, horizon, N_TOOLS, 3)
    position[..., SOLE_TOOLS[0], 1] += 0.1
    position[..., SOLE_TOOLS[1], 1] -= 0.1
    position[0, 6:9, SOLE_TOOLS[0], :2] = torch.tensor([0.0, 0.1], dtype=torch.float64)  # the CoM past either sole:
    position[0, 6:9, SOLE_TOOLS[1], :2] = torch.tensor([0.0, -0.1], dtype=torch.float64)  # the split is clamped
    quaternion = rand(batch, horizon, N_TOOLS, 4)
    level = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    quaternion[..., SUPPORT_TOOL, :] = level + 0.15 * rand(batch, horizon, 4)
    com = torch.cat([0.07 * rand(batch, horizon, 2), 0.6 + 0.1 * rand(batch, horizon, 1),
                     torch.full((batch, horizon, 1), 30.0, dtype=torch.float64)], -1)
    com[0, 6, 1], com[0, 7, 1] = 0.3, -0.3
    # The balanced row: the support frame level at the origin, and the base's torques built from a floor wrench whose
    # ZMP is chosen (its moment about the origin, moved to the pelvis, on the base's turning axes).
    centre = physical_support_centroid(torch.tensor(STANCES[stance], dtype=torch.float64), model.sole_box)
    com[-1, :, :2] = centre + 0.004 * rand(horizon, 2)
    zmp = centre + spread * rand(horizon, 2)
    position[-1, :, SUPPORT_TOOL] = 0.0
    quaternion[-1, :, SUPPORT_TOOL] = level
    force = torch.stack([10.0 * rand(horizon), 10.0 * rand(horizon), fz[-1].clamp_min(100.0)], -1)
    about_origin = torch.stack([zmp[:, 1] * force[:, 2], -zmp[:, 0] * force[:, 2], torch.zeros_like(zmp[:, 0])], -1)
    about_pelvis = about_origin - torch.linalg.cross(q[-1][:, base[:3]], force)
    axes = base_axes(q[-1][:, base[3]], q[-1][:, base[4]])
    tau[-1][:, base[:3]] = force
    tau[-1][:, base[3:]] = torch.stack([(axis * about_pelvis).sum(-1) for axis in axes], -1)
    leaves = [x.to(device=device, dtype=dtype).requires_grad_(True) for x in (q, tau, position, quaternion, com)]
    return _state(*leaves), leaves


def _state(q, tau, position, quaternion, com):
    return SimpleNamespace(joint_state=SimpleNamespace(position=q), free_joint_torque=tau,
                           cuda_robot_model_state=SimpleNamespace(
                               tool_poses=SimpleNamespace(position=position, quaternion=quaternion), robot_com=com))


def _costs(model, stance, dtype, device, heading=0.0):
    """The CoM and the ZMP cost on ``stance``, at trajopt's weights, their stance buffers in ``dtype``."""
    from curobo.types import DeviceCfg

    from cutamp.optimization.objective.balance import (
        ComOverAchievedStanceCost,
        ComOverStanceCostCfg,
        ZmpOverAchievedStanceCost,
    )
    from cutamp.robots.curobo import TRAJOPT_ZMP_WEIGHT

    soles = torch.tensor(STANCES[stance], dtype=dtype, device=device)
    dc = DeviceCfg(device=torch.device(device))
    com = ComOverAchievedStanceCost(ComOverStanceCostCfg(weight=[5.0e5], device_cfg=dc), soles, model, heading=heading)
    zmp = ZmpOverAchievedStanceCost(ComOverStanceCostCfg(weight=[TRAJOPT_ZMP_WEIGHT], device_cfg=dc), soles, model,
                                    SUPPORT_TOOL, model.joint_names, heading=heading)
    zmp.ends_depth.fill_(0.04)  # a plan whose shallower end posture stands 40 mm inside the region
    return com, zmp


def _floor(model, kind, heading=0.0):
    from cutamp.motion.floor_wrench import make_floor_wrench_fn
    from cutamp.motion.wp_balance import FloorWrench

    base = list(range(len(model.joint_names)))[model.base]
    make = FloorWrench if kind == "kernel" else make_floor_wrench_fn
    if kind == "kernel":
        fn = make(base, SOLE_TOOLS, SOLE_LINKS, N_LINKS, heading=heading)
        return lambda state: fn(state.joint_state, state.cuda_robot_model_state, state.free_joint_torque)
    fn = make(base, SOLE_TOOLS, SOLE_LINKS, N_LINKS)
    return lambda state: fn(state.joint_state, state.cuda_robot_model_state, state.free_joint_torque, heading=heading)


def _functions(model, stance, dtype, device, kind, heading=0.0):
    """``{name: state -> tensor}``: the kernels (``kind`` ``"kernel"``) or their PyTorch reference."""
    com, zmp = _costs(model, stance, dtype, device, heading)
    if kind == "kernel":
        return {"floor": _floor(model, kind, heading), "com": com.forward, "zmp": zmp.forward, "violation": zmp.violation}
    return {"floor": _floor(model, kind, heading), "com": com.forward_reference, "zmp": zmp.forward_reference,
            "violation": zmp.violation_reference}


def _evaluate(functions, state, leaves, name, weights=None):
    """``(value, gradients)`` of ``functions[name]`` at ``state``: the gradients of its entries' sum weighted by
    ``weights`` (so a kernel's backward is given a cotangent that is not all ones), cloned at once (a kernel's
    gradients are buffers its next call writes)."""
    value = functions[name](state)
    if weights is None:
        return value.detach().clone(), None
    grads = torch.autograd.grad((value * weights.to(value)).sum(), leaves, allow_unused=True)
    return value.detach().clone(), [None if g is None else g.detach().clone().double().cpu() for g in grads]


def _worst(got, reference):
    """The largest error of ``got`` against ``reference`` as a share of the largest entry of the same column."""
    got, reference = got.double().cpu(), reference.double().cpu()
    assert got.shape == reference.shape, (got.shape, reference.shape)
    finite = reference.isfinite()
    assert bool((got.isfinite() == finite).all())
    scale = torch.where(finite, reference, 0.0).abs().flatten(0, -2).amax(0).clamp_min(1e-30)
    return float((torch.where(finite, got - reference, 0.0).abs() / scale).max())


def _weights(value, seed=1):
    return 0.5 + torch.rand(value.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


CASES = [(robot, stance) for robot in ("t1", "t2") for stance in STANCES]


@needs_cuda
@pytest.mark.parametrize("robot, stance", CASES)
def test_each_kernels_value_and_gradient_are_the_references(robot, stance):
    model = _model(robot)
    state, leaves = _frames(model, torch.float32, "cuda", stance)
    exact_state, exact_leaves = _frames(model, torch.float64, "cpu", stance)
    kernels = _functions(model, stance, torch.float32, "cuda", "kernel")
    exact = _functions(model, stance, torch.float64, "cpu", "reference")
    for name in ("floor", "com", "zmp"):
        weights = _weights(exact[name](exact_state))
        value, grads = _evaluate(kernels, state, leaves, name, weights)
        exact_value, exact_grads = _evaluate(exact, exact_state, exact_leaves, name, weights)
        assert _worst(value, exact_value) < VALUE_RTOL, (name, _worst(value, exact_value))
        for leaf, got, want in zip(("q", "tau", "position", "quaternion", "com"), grads, exact_grads):
            if want is None:
                assert got is None or not bool(got.any()), (name, leaf)
            else:
                assert bool(want.any()), (name, leaf)  # the frames exercise this gradient
                assert _worst(got, want) < GRADIENT_RTOL, (name, leaf, _worst(got, want))
    value, _ = _evaluate(kernels, state, leaves, "violation")
    exact_value, _ = _evaluate(exact, exact_state, exact_leaves, "violation")
    assert bool((exact_value > 0).any()) and bool((exact_value == 0).any())
    # A frame on the region's edge is 0 in one and a rounding step past it in the other, so a few micrometres are let
    # through; past that, measured, the kernels and the float32 reference are both at most 9e-6 of the value off.
    torch.testing.assert_close(value.double().cpu(), exact_value, rtol=1e-4, atol=2e-6)


@pytest.mark.parametrize("robot", ["t1", "t2"])
def test_the_zmp_cost_pulls_inward_to_the_shallower_end_postures_depth(robot):
    # The trajectory's ZMP cost grows from the depth of the plan's shallower end posture (``ends_depth``, 40 mm in
    # ``_costs``) to the side: a ZMP nearer the side than that end costs, and its frame is pushed back, however deep
    # inside the region it still is. A ZMP as deep as that end costs nothing, so standing at either end posture is
    # free. Before a plan gives its ends (0) the pull starts at the side. The barrier alone is zero deeper than its
    # band, which let cuRobo's arm motions swing the ZMP out to the band (median 16 mm nearer the side than either
    # end posture on the 18 optimized segments of the T2 benchmark at seed 1).
    from cutamp.optimization.objective.balance import COM_INSIDE_MARGIN

    model = _model(robot)
    state, leaves = _frames(model, torch.float64, "cpu", "level", spread=0.02)
    _, zmp = _costs(model, "level", torch.float64, "cpu")
    outside = zmp.outside(state)[-1]  # the balanced row
    between = (outside < -COM_INSIDE_MARGIN) & (outside > -0.04 + 1e-3)
    deeper = outside < -0.04
    assert int(between.sum()) >= 5 and int(deeper.sum()) >= 1  # the frames exercise it
    cost = zmp.forward_reference(state)[-1, :, 0]
    assert bool((cost[between] > 0).all()) and bool((cost[deeper] == 0).all())
    (slope,) = torch.autograd.grad(cost[between].sum(), leaves[1])
    assert bool(slope[-1][between].any(-1).all())  # each such frame's base torques carry a slope
    zmp.ends_depth.fill_(0.0)
    assert bool((zmp.forward_reference(state)[-1, :, 0][between] == 0).all())


@pytest.mark.parametrize("robot", ["t1", "t2"])
def test_the_references_gradients_match_central_differences(robot):
    # The float64 reference's autograd, which the kernels' gradients are held to above, against central differences
    # along random directions through all five inputs at once.
    model = _model(robot)
    state, leaves = _frames(model, torch.float64, "cpu", "turned", batch=2, horizon=12)
    reference = _functions(model, "turned", torch.float64, "cpu", "reference")
    gen = torch.Generator().manual_seed(2)
    for name in ("floor", "com", "zmp"):
        weights = _weights(reference[name](state))
        _, grads = _evaluate(reference, state, leaves, name, weights)
        for _ in range(3):
            direction = [torch.randn(x.shape, generator=gen, dtype=torch.float64) for x in leaves]
            slope = sum(float((g * d).sum()) for g, d in zip(grads, direction) if g is not None)
            eps = 1e-6
            with torch.no_grad():
                ahead, behind = (
                    float((reference[name](_state(*(x + sign * eps * d for x, d in zip(leaves, direction)))) * weights)
                          .sum()) for sign in (1.0, -1.0))
            assert slope == pytest.approx((ahead - behind) / (2 * eps), rel=1e-5), name


@needs_cuda
def test_a_frame_that_is_not_a_number_fails_the_success_test():
    # cuRobo calls a frame feasible when its constraint is at most 0. A NaN in the mass centre or the floor's wrench
    # must not read as inside: the constraint is NaN there, as the reference's is.
    model = _model("t2")
    state, (_, tau, _, _, com) = _frames(model, torch.float32, "cuda")
    with torch.no_grad():
        com[1, 0, 0] = float("nan")
        tau[1, 1, 0] = float("nan")
    kernels = _functions(model, "level", torch.float32, "cuda", "kernel")
    reference = _functions(model, "level", torch.float32, "cuda", "reference")
    got, want = kernels["violation"](state), reference["violation"](state)
    assert bool(want[1, :2].isnan().all()) and bool((got.isnan() == want.isnan()).all())
    for name in ("com", "zmp"):
        assert bool((kernels[name](state).isnan() == reference[name](state).isnan()).all())


@needs_cuda
def test_a_backward_after_the_kernels_next_call_is_refused():
    # A kernel writes its gradient into buffers its next call of the same shape overwrites. cuRobo's rollouts finish
    # each backward before the next forward; one that did not would read another call's gradient, and raises.
    model = _model("t1")
    state, _ = _frames(model, torch.float32, "cuda")
    kernels = _functions(model, "level", torch.float32, "cuda", "kernel")
    for name in ("floor", "com", "zmp"):
        first = kernels[name](state)
        kernels[name](state)
        with pytest.raises(RuntimeError, match="overwritten"):
            first.sum().backward()


@needs_cuda
def test_the_kernels_replay_in_a_cuda_graph_and_follow_the_stance():
    # Forward and backward of the three, captured after the warm-up runs cuRobo's executor makes (they load the Warp
    # module and allocate the buffers), then replayed on other inputs and on a moved stance.
    model = _model("t2")
    state, leaves = _frames(model, torch.float32, "cuda")
    _, other_leaves = _frames(model, torch.float32, "cuda", "turned", seed=5)
    com, zmp = _costs(model, "level", torch.float32, "cuda")
    zmp.sides = com.sides
    floor = _floor(model, "kernel")

    def run():
        total = floor(state).sum() + com.forward(state).sum() + zmp.forward(state).sum()
        return (total, zmp.violation(state), *torch.autograd.grad(total, leaves))

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        out = run()
    with torch.no_grad():
        for x, y in zip(leaves, other_leaves):
            x.copy_(y)
    com.set_stance(torch.tensor(STANCES["turned"], device="cuda"))
    graph.replay()
    replayed = [x.clone() for x in out]
    for got, want in zip(replayed, run()):
        torch.testing.assert_close(got, want, rtol=1e-6, atol=0)


@needs_cuda
@pytest.mark.parametrize("kind", ["kernel", "reference"])
def test_the_costs_and_the_floors_push_are_the_same_in_every_heading(kind):
    # Trajopt on kinematics with the heading locked at 1.2 rad: the base's numbers and torques are along the turned
    # chart, the tool poses and the mass centre in the room. The same frames written both ways cost the same.
    from cutamp.motion.floor_wrench import base_axes, base_wrench
    from cutamp.stepping.chart import rechart

    model, h, device = _model("t2"), 1.2, "cuda"
    base = list(range(len(model.joint_names)))[model.base]
    state, (q, tau, position, quaternion, com) = _frames(model, torch.float32, device, stance="turned")
    c, s = math.cos(h), math.sin(h)
    back = torch.tensor([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64, device=device)  # Rz(-h)
    q64, tau64 = q.detach().double(), tau.detach().double()
    force, moment, _ = base_wrench(q64[..., base], tau64[..., base])
    q_h = rechart(q64, 0.0, h)
    tau_h = tau64.clone()
    tau_h[..., base[:3]] = force @ back.T
    axes = base_axes(q_h[..., base[3]], q_h[..., base[4]])
    tau_h[..., base[3:]] = torch.stack([(axis * (moment @ back.T)).sum(-1) for axis in axes], -1)
    turned = _state(q_h.float(), tau_h.float(), position.detach(), quaternion.detach(), com.detach())
    room = _state(*(x.detach() for x in (q, tau, position, quaternion, com)))
    here, there = _functions(model, "turned", torch.float32, device, kind), _functions(model, "turned", torch.float32,
                                                                                         device, kind, heading=h)
    for name in here:
        a, b = here[name](room).clone(), there[name](turned).clone()
        fine = a.isfinite() & b.isfinite()
        assert bool((a.isfinite() == b.isfinite()).all()), name
        scale = float(a[fine].abs().max().clamp_min(1.0))
        assert float((a[fine] - b[fine]).abs().max()) <= 2e-4 * scale, name
