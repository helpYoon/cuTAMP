"""Tests of the CoM balance penalty, gate and mask, the ZMP's frame, and the kinematic and motion constraints."""
import pytest

from cutamp.tests.conftest import (POS_TOL, ROT_TOL, clone_particles, default_checker, first_pick, fixed_stances,
                                   hips_crossed, needs_cuda, world_stances)

#: A 30 cm base shift ahead of the stance that carries the CoM far past the support's front edge.
EXTREME_LEAN = {"base_j_x": 0.3}


def _moved(world, moves: dict):
    """Return ``world``'s home with each joint in ``moves`` moved by its delta."""
    names = list(world.model.joint_names)
    q = world.q_init.detach().clone()
    for name, delta in moves.items():
        q[names.index(name)] += delta
    return q


@needs_cuda
def test_the_balance_check_excludes_extreme_lean(world):
    """The balance check puts home inside the functional stability region and EXTREME_LEAN outside."""
    import torch
    from cutamp.tests.conftest import balanced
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
    """FunctionalStability as a hard constraint drops violating particles from the satisfying mask."""
    import torch
    from cutamp.domain.constraints import FunctionalStability

    checker = default_checker()
    # particles 0 and 2 are inside on every conf, 1 fails on left_q1 and 3 on right_q3
    cost_dict = {
        FunctionalStability.type: {
            "type": "constraint",
            "values": {
                # 0.0 is inside and 1e-2 is past the 4e-4 tolerance
                "left_q1":  torch.tensor([0.0, 1e-2, 0.0, 0.0]),
                "right_q3": torch.tensor([0.0, 0.0, 0.0, 1e-2]),
                "left_q0":  torch.tensor([0.0, 0.0, 0.0, 0.0]),
            },
        },
    }
    mask = checker.get_mask(cost_dict)
    assert mask.tolist() == [True, False, True, False], (
        f"Expected COM-violators (idx 1, 3) filtered; got mask={mask.tolist()}"
    )


@needs_cuda
def test_curobo_batched_com_kernel_returns_per_batch_distinct(world):
    """A batched robot_com of four confs equals four single-conf calls."""
    import torch
    kin = world.kinematics

    # home, the lean, every body joint bent, and a left-arm reach
    home = world.q_init.detach().clone()
    bent_forward = _moved(world, EXTREME_LEAN)
    bent_body = home.clone()
    bent_body[world.model.body] += 0.3
    reach = _moved(world, {world.model.joint_names[world.model.left_arm][0]: -1.2})

    configs = [home, bent_forward, bent_body, reach]

    # one call per conf as the reference
    ref_coms = []
    for q in configs:
        ks = kin.compute_kinematics(world.joint_state(q.unsqueeze(0), heading=0.0))
        ref_coms.append(ks.robot_com[..., :3].reshape(3).clone())
    ref_coms = torch.stack(ref_coms, dim=0)  # [4, 3]

    # all four in one call
    q_batch = torch.stack(configs, dim=0)
    ks_batch = kin.compute_kinematics(world.joint_state(q_batch, heading=0.0))
    batched_coms = ks_batch.robot_com[..., :3].reshape(-1, 3)  # [4, 3]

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
def test_compute_com_polygon_penalties_is_differentiable(world):
    """The balance penalties carry a gradient back to the joint positions."""
    from cutamp.optimization.objective.balance import COM_TOL, functional_stability_penalties


    # a lean with the CoM outside, so the penalty and its gradient are non-zero
    leaning = _moved(world, EXTREME_LEAN)

    B = 4
    q = leaning.unsqueeze(0).expand(B, -1).contiguous().clone().requires_grad_(True)
    particles = {"left_q1": q, "left_q1@heading": q.new_zeros(B)}

    pens = functional_stability_penalties(world, particles, {"left_q1": world_stances(world, B)})
    assert "left_q1" in pens, f"Expected 'left_q1' key in result; got {list(pens.keys())}"
    p = pens["left_q1"]
    assert p.shape == (B,), f"Expected shape ({B},), got {p.shape}"
    assert p.requires_grad, "Penalty tensor must carry an autograd connection."
    p0 = float(p[0].detach())
    assert p0 > COM_TOL, f"premise: the lean must put the COM outside; penalty {p0:.6f}"

    p.sum().backward()
    assert q.grad is not None, "Expected q.grad to be populated after backward."
    assert q.grad.abs().sum().item() > 0, (
        "Expected non-zero gradient on q (COM is outside polygon); got all-zero grad."
    )


@needs_cuda
def test_compute_com_polygon_penalties_grads_match_per_conf(world):
    """Each conf's gradient from one call over several confs equals its gradient computed alone."""
    import torch
    from cutamp.optimization.objective.balance import functional_stability_penalties

    torch.manual_seed(0)
    home = world.q_init.detach().clone()
    qs = {f"left_q{i}": (home + 0.4 * torch.randn(16, home.numel(), device=home.device)).requires_grad_(True)
          for i in range(3)}
    # an earlier FK of the batched call's shape, with other q so an overwrite shows
    earlier = world.kinematics.compute_kinematics(world.joint_state(home.expand(48, -1).contiguous(),
                                                                    heading=0.0)).robot_spheres
    snapshot = earlier.clone()
    stances = {name: world_stances(world, 16) for name in qs}
    pens = functional_stability_penalties(world, {**qs, **{name + "@heading": q.new_zeros(16) for name, q in qs.items()}},
                                          stances)
    assert torch.equal(earlier, snapshot), "the batched FK overwrote an earlier same-shape FK's outputs"
    assert all((p > 0).any() for p in pens.values())  # non-trivial gradients
    sum(p.sum() for p in pens.values()).backward()
    for name, q in qs.items():
        together, q.grad = q.grad.clone(), None  # cloned because FK may return grads in its buffers
        functional_stability_penalties(world, {name: q, name + "@heading": q.new_zeros(16)},
                                       stances)[name].sum().backward()
        torch.testing.assert_close(together, q.grad)


def test_com_tol_is_the_on_boundary_penalty():
    """COM_TOL is the barrier's on-boundary value, the squared inside margin."""
    from cutamp.optimization.objective.balance import COM_INSIDE_MARGIN, COM_TOL
    assert COM_TOL == COM_INSIDE_MARGIN ** 2 == 4e-4


def test_the_barrier_is_zero_inside_the_margin_and_the_tolerance_on_the_side():
    """The barrier is zero past the inside margin, under the tolerance just inside and at least it from the side out."""
    import torch
    from cutamp.optimization.objective.balance import COM_INSIDE_MARGIN, COM_TOL, com_barrier

    pen = com_barrier(torch.tensor([-0.05, -COM_INSIDE_MARGIN, -0.001, 0.0, 0.001], dtype=torch.float64))
    assert pen[:2].tolist() == [0.0, 0.0]
    assert pen[2].item() == pytest.approx((COM_INSIDE_MARGIN - 0.001) ** 2) and pen[2] < COM_TOL
    assert pen[3].item() == pytest.approx(COM_TOL)
    assert pen[4].item() == pytest.approx(0.001 ** 2 + (0.001 + COM_INSIDE_MARGIN) ** 2) and pen[4] > COM_TOL


@needs_cuda
def test_zmp_frame_is_the_stance(world):
    """At rest the ZMP equals the CoM, both measured from the massless stance frame at the home mid-sole."""
    import torch
    from curobo.types import JointState
    from cutamp.optimization.objective.balance import fk_state, com_zmp_in_support
    home = world.q_init.view(1, -1)
    rest = torch.zeros_like(home.expand(3, -1))
    com, zmp = com_zmp_in_support(world, JointState(position=home.expand(3, -1), velocity=rest, acceleration=rest,
                                                    joint_names=list(world.model.joint_names)), heading=0.0)
    mid_sole = world.stance_soles[:, :2, 3].mean(0)
    want = fk_state(world, home, heading=0.0).robot_com[..., :2].reshape(1, 2) - mid_sole
    torch.testing.assert_close(com, want.expand(3, 2), rtol=0.0, atol=1e-6)
    torch.testing.assert_close(zmp, com, rtol=0.0, atol=1e-6)
    kp = world.kinematics.kinematics_config
    assert float(kp.link_masses_com[kp.link_name_to_idx_map["stance"], 3]) == 0.0


@needs_cuda
def test_kinematic_constraint_checks_the_soles(world, zero_plan):
    """A pick posture shifted 1 cm in base x reads 1 cm sole errors, and the checker drops only that particle."""
    import torch
    from cutamp.optimization.objective.cost_function import CostFunction
    from cutamp.optimization.loop.rollout import RolloutFunction
    from cutamp.scripts.utils import default_constraint_to_tol
    from cutamp.domain.constraints import KinematicConstraint

    kc = KinematicConstraint.type
    assert {n: default_constraint_to_tol[kc][n] for n in ("sole_pos_err", "sole_rot_err")} == {
        "sole_pos_err": POS_TOL, "sole_rot_err": ROT_TOL}

    skeleton, particles = zero_plan
    rollout_fn, cost_fn = RolloutFunction(skeleton, world), CostFunction(skeleton, world)
    checker = default_checker()
    _, conf, _ = first_pick(world, zero_plan)
    t = rollout_fn.conf_params.index(conf)
    n = len(particles[conf])

    def sole_values(p):
        with torch.no_grad():
            rollout = rollout_fn(p)
            values = cost_fn(rollout, p, achieved_stances=fixed_stances(world, p))[kc]["values"]
        assert rollout["world_from_soles"].shape == (n, len(rollout_fn.conf_params), 2, 4, 4)
        soles = {name: values[name] for name in ("sole_pos_err", "sole_rot_err")}
        return soles, checker.get_mask({kc: {"type": "constraint", "values": soles}})

    before, mask_before = sole_values(particles)
    assert before["sole_pos_err"].shape == before["sole_rot_err"].shape == (n, 2 * len(rollout_fn.conf_params))
    row = int(before["sole_pos_err"][:, 2 * t:2 * t + 2].amax(-1).argmin())  # its soles start within 1 mm
    assert float(before["sole_pos_err"][row, 2 * t:2 * t + 2].max()) < 1e-3

    shifted = clone_particles(particles)
    with torch.no_grad():
        shifted[conf][row, list(world.model.joint_names).index("base_j_x")] += 0.01
    after, mask_after = sole_values(shifted)
    err = after["sole_pos_err"][row, 2 * t:2 * t + 2]
    assert float((err - 0.01).abs().max()) < 1e-3, err
    expected = mask_before.clone()
    expected[row] = False
    assert torch.equal(mask_after, expected)


@needs_cuda
def test_retract_confs_join_the_motion_constraints(world, zero_plan):
    """Retract postures with crossed hips or a too-low base read self-collision or joint limit and nothing else."""
    import torch
    from cutamp.optimization.objective.cost_function import CostFunction
    from cutamp.optimization.loop.rollout import RolloutFunction
    from cutamp.scripts.utils import default_constraint_to_tol
    from cutamp.domain.constraints import FunctionalStability, Motion
    skeleton, particles = zero_plan
    retracts = [op.values[-1] for op in skeleton if op.operator.metadata.action_type == "retract"]
    names = list(world.model.joint_names)
    particles = clone_particles(particles)
    n, z = len(particles[retracts[0]]), names.index("base_j_z")
    with torch.no_grad():
        particles[retracts[0]][0] = hips_crossed(world)
        particles[retracts[0]][1, z] = world.joint_limits[0][z] - 0.05  # below the base height's lower limit
        cost_dict = CostFunction(skeleton, world)(
            RolloutFunction(skeleton, world)(particles), particles,
            achieved_stances=fixed_stances(world, particles))
    assert FunctionalStability.type in cost_dict  # the CoM is a hard constraint at every posture
    values = cost_dict[Motion.type]["values"]
    joint_limit, self_collision = values["retract_joint_limit"], values["retract_self_collision"]
    assert joint_limit.shape == self_collision.shape == (n, len(retracts))
    assert float(self_collision[0, 0]) > 0.0 and float(joint_limit[1, 0]) > 0.0
    others = torch.ones_like(joint_limit, dtype=torch.bool)
    others[:2, 0] = False
    assert not bool(joint_limit[others].any()) and not bool(self_collision[others].any())
    tols = {k: default_constraint_to_tol[Motion.type][k] for k in values}
    assert tols == dict.fromkeys(tols, 0.0)
