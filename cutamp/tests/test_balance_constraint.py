"""Tests for the COM polygon penalty math, hard gate, and mask."""
import pytest

from cutamp.tests.conftest import make_blocks_t1_world, needs_cuda, world_stances

#: A lean from home that carries the CoM far past the support's front edge ({joint: delta}): the floating base carries
#: the whole body 30 cm ahead of the stance its support region stays on.
EXTREME_LEAN = {"base_j_x": 0.3}

#: The spread test_mask_matches_penalty_gate adds to home ({joint: sigma}, m), so that its rows straddle the keyframe
#: rectangle's edge: the trunk rides the floating base, whose x and y carry the CoM across the stance's edges.
EDGE_SPREAD = {"base_j_x": 0.1, "base_j_y": 0.1}

def _moved(world, moves: dict):
    """``world``'s home with each joint in ``moves`` ({name: delta}) moved."""
    names = list(world.kinematics.joint_names)
    q = world.q_init.detach().clone()
    for name, delta in moves.items():
        q[names.index(name)] += delta
    return q


@needs_cuda
def test_the_balance_check_excludes_extreme_lean():
    """The balance check on the world's stance returns the expected shape, classifies
    home poses as inside (the CoM over the support's centre) and the
    EXTREME_LEAN as OUTSIDE the functional stability region."""
    import torch
    from cutamp.tests.conftest import balanced
    world = make_blocks_t1_world()
    home = world.q_init.detach().clone()
    bent = _moved(world, EXTREME_LEAN)
    q_batch = torch.stack([home, home, home, bent], dim=0)  # [4, full_dof]
    mask = balanced(world, q_batch)
    assert mask.shape == (4,), f"expected shape (4,), got {mask.shape}"
    assert bool(mask[:3].all()), (
        f"home poses should be inside polygon; mask={mask}"
    )
    assert not bool(mask[3]), f"deeply-bent pose should be OUTSIDE polygon; mask[3]={mask[3]}"


def test_constraint_checker_filters_com_violators():
    """FunctionalStability registered as hard constraint must filter violating
    particles from the satisfying mask. No CUDA needed — exercises
    ConstraintChecker on a synthetic cost dict."""
    import torch
    from cutamp.optimization.objective.judging import ConstraintChecker
    from cutamp.scripts.utils import default_constraint_to_tol
    from cutamp.domain.constraints import FunctionalStability

    checker = ConstraintChecker(default_constraint_to_tol.copy())
    # 4 particles: 0 and 2 inside polygon on every conf; 1 fails on
    # left_q1; 3 fails on right_q3.
    cost_dict = {
        FunctionalStability.type: {
            "type": "constraint",
            "values": {
                # Penalty values: 0.0 = inside polygon; 1e-2 ≈ 1cm outside.
                # tol from default_constraint_to_tol[FunctionalStability.type] = 4e-4.
                "left_q1":  torch.tensor([0.0, 1e-2, 0.0, 0.0]),
                "right_q3": torch.tensor([0.0, 0.0, 0.0, 1e-2]),
                "left_q0":  torch.tensor([0.0, 0.0, 0.0, 0.0]),
            },
        },
    }
    mask = checker.get_mask(cost_dict, verbose=False)
    assert mask.tolist() == [True, False, True, False], (
        f"Expected COM-violators (idx 1, 3) filtered; got mask={mask.tolist()}"
    )


@needs_cuda
def test_curobo_batched_com_kernel_returns_per_batch_distinct():
    """A B=4 batched robot_com must equal four B=1 calls: cuRobo's CoM kernel (CUDA) is outside the source guard."""
    import torch
    from curobo.types import JointState
    world = make_blocks_t1_world()
    kin = world.kinematics
    full_names = list(world.kinematics.joint_names)

    # Build four distinct configurations spanning the COM excursion range: home, the lean, every leg and trunk
    # joint bent, and a left-arm reach.
    home = world.q_init.detach().clone()
    bent_forward = _moved(world, EXTREME_LEAN)
    bent_body = home.clone()
    bent_body[world.model.body] += 0.3
    reach = _moved(world, {world.model.joint_names[world.model.left_arm][0]: -1.2})

    configs = [home, bent_forward, bent_body, reach]

    # Reference: per-sample B=1 COMs (always correct).
    ref_coms = []
    for q in configs:
        js = JointState.from_position(q.unsqueeze(0), joint_names=full_names)
        ks = kin.compute_kinematics(kin.get_active_js(js))
        ref_coms.append(ks.robot_com[..., :3].reshape(3).clone())
    ref_coms = torch.stack(ref_coms, dim=0)  # [4, 3]

    # Batched: all 4 in one call.
    q_batch = torch.stack(configs, dim=0)
    js_batch = JointState.from_position(q_batch, joint_names=full_names)
    ks_batch = kin.compute_kinematics(kin.get_active_js(js_batch))
    batched_coms = ks_batch.robot_com[..., :3].reshape(-1, 3)  # [4, 3]

    # Each batch slot's COM must match its single-call reference.
    max_diff = (batched_coms - ref_coms).abs().max().item()
    assert max_diff < 1e-5, (
        f"Batched COM kernel returned non-matching COMs (max diff {max_diff:.6f}).\n"
        f"  ref (B=1 stacked):\n{ref_coms.cpu().numpy()}\n"
        f"  batched (B=4):\n{batched_coms.cpu().numpy()}\n"
        f"Bundled cuRobo's batched COM kernel may have regressed — check the "
        f"per-batch matAddrBase handling in write_center_of_mass_tile "
        f"(curobo/_src/curobolib/kernels/kinematics/kinematics_forward_helper.cuh)."
    )


@needs_cuda
def test_compute_com_polygon_penalties_is_differentiable():
    """The shared helper must return tensors that carry an autograd
    connection back to the input joint positions. This is the property
    that makes the hard FunctionalStability constraint actually usable as an
    Adam gradient source (the prior (~mask).float() lost this)."""
    from cutamp.optimization.objective.balance import COM_TOL, compute_com_polygon_penalties

    world = make_blocks_t1_world()

    # Use a configuration with the COM outside the support polygon so the
    # penalty is non-zero and the gradient is non-trivially non-zero.
    leaning = _moved(world, EXTREME_LEAN)

    B = 4
    q = leaning.unsqueeze(0).expand(B, -1).contiguous().clone().requires_grad_(True)
    particles = {"left_q1": q}

    pens = compute_com_polygon_penalties(world, particles, {"left_q1": world_stances(world, B)})
    assert "left_q1" in pens, f"Expected 'left_q1' key in result; got {list(pens.keys())}"
    p = pens["left_q1"]
    assert p.shape == (B,), f"Expected shape ({B},), got {p.shape}"
    assert p.requires_grad, "Penalty tensor must carry an autograd connection."
    p0 = float(p[0].detach())
    assert p0 > COM_TOL, f"premise: the lean must put the COM outside; penalty {p0:.6f}"

    # Backward through the sum; q.grad must be populated and non-trivial.
    p.sum().backward()
    assert q.grad is not None, "Expected q.grad to be populated after backward."
    # Leaning configuration has COM outside the polygon, so the gradient
    # through the FK chain and penalty function is non-zero.
    assert q.grad.abs().sum().item() > 0, (
        f"Expected non-zero gradient on q (COM is outside polygon); got all-zero grad."
    )


@needs_cuda
def test_compute_com_polygon_penalties_grads_match_per_conf():
    """With several confs, each conf's gradient must equal its gradient
    computed alone. world.kinematics keeps FK outputs and backward state in
    buffers shared by same-shape calls, so one FK call per conf left every
    backward but the last reading the last call's link transforms."""
    import torch
    from cutamp.optimization.objective.balance import compute_com_polygon_penalties

    from curobo.types import JointState

    torch.manual_seed(0)
    world = make_blocks_t1_world()
    home = world.q_init.detach().clone()
    qs = {f"left_q{i}": (home + 0.4 * torch.randn(16, home.numel(), device=home.device)).requires_grad_(True)
          for i in range(3)}
    # An earlier FK of the batched call's shape (other q, so an overwrite shows).
    earlier = world.kinematics.compute_kinematics(JointState.from_position(home.expand(48, -1).contiguous())).robot_spheres
    snapshot = earlier.clone()
    stances = {name: world_stances(world, 16) for name in qs}
    pens = compute_com_polygon_penalties(world, qs, stances)
    assert torch.equal(earlier, snapshot), "the batched FK overwrote an earlier same-shape FK's outputs"
    assert all((p > 0).any() for p in pens.values())  # non-trivial gradients
    sum(p.sum() for p in pens.values()).backward()
    for name, q in qs.items():
        together, q.grad = q.grad.clone(), None  # clone: FK may return grads in its buffers
        compute_com_polygon_penalties(world, {name: q}, stances)[name].sum().backward()
        torch.testing.assert_close(together, q.grad)


def test_com_tol_is_the_on_boundary_penalty():
    # The gate's tolerance is the barrier's on-boundary value, derived from its constants so a new margin or
    # weight moves both. Pinned at 4e-4: the derivation must leave results bit-identical.
    from cutamp.optimization.objective.balance import COM_INSIDE_MARGIN, COM_INSIDE_WEIGHT, COM_TOL
    assert COM_TOL == COM_INSIDE_WEIGHT * COM_INSIDE_MARGIN ** 2 == 4e-4


def test_the_barrier_is_zero_inside_the_margin_and_the_tolerance_on_the_side():
    # Against the distance past the nearest side: zero more than the 2 cm margin inside (the hard gate relies on
    # this), below the tolerance 1 mm inside, the tolerance on the side, and 1 mm outside the outside quadratic plus
    # the saturated barrier, above it.
    import torch
    from cutamp.optimization.objective.balance import COM_INSIDE_MARGIN, COM_TOL, com_barrier

    pen = com_barrier(torch.tensor([-0.05, -COM_INSIDE_MARGIN, -0.001, 0.0, 0.001], dtype=torch.float64))
    assert pen[:2].tolist() == [0.0, 0.0]
    assert pen[2].item() == pytest.approx((COM_INSIDE_MARGIN - 0.001) ** 2) and pen[2] < COM_TOL
    assert pen[3].item() == pytest.approx(COM_TOL)
    assert pen[4].item() == pytest.approx(0.001 ** 2 + (0.001 + COM_INSIDE_MARGIN) ** 2) and pen[4] > COM_TOL
