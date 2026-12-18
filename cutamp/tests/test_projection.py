"""Tests of the balance-first IK projection on the T2's kinematics."""
import inspect

import pytest
import roma
import torch

from cutamp.optimization.ik import projection
from cutamp.optimization.ik.projection import gn_project_balanced, settled_posture
from cutamp.optimization.objective.balance import (fk_state, functional_region_planes, hand_poses,
                                                   margin_from_support_planes, physical_support_centroid)
from cutamp.optimization.objective.posture_cost import standing_posture
from cutamp.optimization.objective.posture_lookup import (PostureReference, likeness_cost, posture_reference,
                                                          reach_tables)
from cutamp.robots.model import hip_height_percent
from cutamp.tests.conftest import (FAR, HELD_LEG_JOINTS, MIRRORED_LEG_JOINTS, POS_TOL, ROT_TOL, balanced, first_pick,
                                   hand_error, hips_crossed, moved_targets, near_reaches, needs_cuda, noisy_start, poses,
                                   sole_errors, stand_on_the_stance, world_stances)
from cutamp.utils.common import curobo_pose_error

#: How far the IK tests move each hand's target from its home pose.
REACH = (0.10, 0.0, 0.0)


def _reach_target(world, arm, n):
    """Return ``arm``'s hand pose at home moved by ``REACH``, repeated ``n`` times."""
    target = poses(world, world.q_init[None], world.tool_frame_for_arm(arm)).expand(n, 4, 4).clone()
    target[:, :3, 3] += torch.tensor(REACH, device=target.device)
    return target


def _ik(world, target, arm):
    """Return IK postures for ``target`` on ``arm`` from a noisy home start, each passing the IK check."""
    from cutamp.optimization.ik.projection import gn_project_balanced
    from cutamp.optimization.objective.judging import IKTol
    from cutamp.tests.conftest import default_checker, ik_check
    q = world.q_init.expand(len(target), -1).clone()
    arm_cols = getattr(world.model, f"{arm}_arm")
    noise = torch.randn(q[:, arm_cols].shape, device=q.device, generator=torch.Generator(q.device).manual_seed(0))
    q[:, arm_cols] += 0.1 * noise
    movables = target.new_zeros(len(target), 0, 4)
    q = gn_project_balanced(world, q, target, arm, stances=world_stances(world, len(q)), iters=30, movables=movables,
                            heading=0.0)
    ok, _, _ = ik_check(world, q, target, arm, movables, IKTol.from_checker(default_checker()))
    assert bool(ok.all()), (arm, int(ok.sum()))
    return q


def _four_dep_stack(world):
    """Return four arm-sorted 8-row IK deps, a warm one and a far one per arm."""
    B = 8
    qs, targets = [], []
    for arm in ("left", "right"):
        target = _reach_target(world, arm, B)
        q0 = _ik(world, target, arm)
        moved = target.clone()
        moved[:, 0, 3] += 0.003
        moved[:, 2, 3] += 0.0025
        far = target.clone()
        far[:, 0, 3] = 0.9
        qs += [q0, q0]
        targets += [moved, far]
    return torch.cat(qs), torch.cat(targets), ("left", "left", "right", "right")


def _without_com_level(monkeypatch):
    """Make ``_balanced_step`` see a zero CoM and CoM Jacobian until ``monkeypatch`` undoes it."""
    import cutamp.optimization.ik.projection as projection
    step = projection._balanced_step
    assert list(inspect.signature(step).parameters)[3:5] == ["jac_com", "com"]

    def no_com(q, r, jac, jac_com, com, *args, **kwargs):
        assert jac_com.shape == (q.shape[0], 2, q.shape[1]) and com.shape == (q.shape[0], 2)
        return step(q, r, jac, torch.zeros_like(jac_com), torch.zeros_like(com), *args, **kwargs)

    monkeypatch.setattr(projection, "_balanced_step", no_com)


def _pose_errors(world, q, target, arm):
    """Return the position and rotation errors of ``q`` against ``target`` on ``arm``'s tool frame."""
    from cutamp.utils.common import curobo_pose_error
    return curobo_pose_error(poses(world, q, world.tool_frame_for_arm(arm)), target)


def _quat_to_mat(q_wxyz):
    return roma.unitquat_to_rotmat(q_wxyz[..., [1, 2, 3, 0]].contiguous())


def _fk_pose(world, q, frame):
    """Return the cloned position, quaternion and FK state of ``frame`` at ``q``."""
    from cutamp.optimization.objective.balance import fk_state
    state = fk_state(world, q, world.kinematics_jac, heading=0.0)
    pose = state.tool_poses.get_link_pose(frame)
    B = q.shape[0]
    return pose.position.reshape(B, 3).clone(), pose.quaternion.reshape(B, 4).clone(), state


@needs_cuda
def test_tool_jacobian_matches_finite_differences(world):
    """The tool Jacobian's rows 0-2 are world-frame linear and rows 3-5 world-frame angular."""
    frame = world.tool_frame_for_arm("left")
    kin = world.kinematics_jac
    frame_idx = list(kin.tool_frames).index(frame)

    torch.manual_seed(0)
    q0 = world.q_init.unsqueeze(0).clone() + 0.05 * torch.randn(1, world.q_init.numel(), device="cuda")
    pos0, quat0, state = _fk_pose(world, q0, frame)
    J = world.strip_heading(state.tool_jacobians[0, 0, frame_idx], kin).clone()  # [6, dof]
    R0 = _quat_to_mat(quat0)[0]

    eps = 1e-3
    for k in range(q0.shape[1]):  # every column: base, arms, legs and trunk
        dq = torch.zeros_like(q0)
        dq[0, k] = eps
        pos1, quat1, _ = _fk_pose(world, q0 + dq, frame)
        fd_lin = (pos1 - pos0)[0] / eps
        dR = _quat_to_mat(quat1)[0] @ R0.T
        fd_ang = 0.5 * torch.tensor([
            dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1],
        ], device="cuda") / eps
        assert torch.allclose(J[:3, k], fd_lin, atol=2e-3), f"linear rows, joint {k}"
        assert torch.allclose(J[3:, k], fd_ang, atol=2e-3), f"angular rows, joint {k}"


@needs_cuda
def test_gn_project_balanced_keeps_com_in_and_closes_pose(world):
    """The projection converges from a warm start and, toward a far target, ends balanced and closer than it started."""
    from cutamp.optimization.ik.projection import gn_project_balanced

    B = 8
    target = _reach_target(world, "left", B)
    q0 = _ik(world, target, "left")
    moved = target.clone()
    moved[:, 0, 3] += 0.003
    moved[:, 2, 3] += 0.0025
    q1 = gn_project_balanced(world, q0, moved, "left", stances=world_stances(world, len(q0)), heading=0.0)
    pos, rot = _pose_errors(world, q1, moved, "left")
    assert bool((pos < 0.005).all() & (rot < 0.05).all()), f"pos {pos.max().item():.4f}"
    assert bool(balanced(world, q1).all())

    # Enough iterations for the weighted, damped steps to reach the far target.
    far = target.clone()
    far[:, 0, 3] = 0.9
    pos0, _ = _pose_errors(world, q0, far, "left")
    q2 = gn_project_balanced(world, q0, far, "left", stances=world_stances(world, len(q0)), iters=200, heading=0.0)
    pos2, _ = _pose_errors(world, q2, far, "left")
    assert bool(balanced(world, q2).all())
    assert bool((pos2 < pos0 - 0.05).all()), f"{pos0.min().item():.3f} -> {pos2.max().item():.3f}"

    # Without its CoM level, the projection ends closer to the far target but outside the region on most rows.
    with pytest.MonkeyPatch.context() as m:
        _without_com_level(m)
        q3 = gn_project_balanced(world, q0, far, "left", stances=world_stances(world, len(q0)), iters=200, heading=0.0)
    pos3, _ = _pose_errors(world, q3, far, "left")
    out = ~balanced(world, q3)
    assert int(out.sum()) >= B // 2
    assert bool((pos3[out] < pos2[out]).all()), f"{pos3[out].max().item():.3f} vs {pos2[out].min().item():.3f}"


@needs_cuda
def test_gn_project_balanced_pins_per_row(world):
    """Each row keeps its own dep's frozen columns and tool frame."""
    from cutamp.optimization.ik.projection import gn_project_balanced

    model = world.model
    q, T, arms = _four_dep_stack(world)
    q1 = gn_project_balanced(world, q, T, arms, stances=world_stances(world, len(q)), heading=0.0)
    per_dep = torch.cat([gn_project_balanced(world, qi, Ti, a, stances=world_stances(world, len(qi)), heading=0.0)
                         for qi, Ti, a in zip(q.split(8), T.split(8), arms)])
    assert (q1 - per_dep).abs().max().item() <= 1e-5  # slack for batch-dependent GPU reductions
    left_only = gn_project_balanced(world, q[:16], T[:16], arms[:2], stances=world_stances(world, len(q[:16])),
                                    heading=0.0)  # a stack with no right-arm rows
    assert (left_only - per_dep[:16]).abs().max().item() <= 1e-5
    assert torch.equal(q1[:16, model.right_arm], q[:16, model.right_arm])
    assert torch.equal(q1[16:, model.left_arm], q[16:, model.left_arm])
    assert not torch.equal(q1[:16, model.left_arm], q[:16, model.left_arm])
    for rows, arm in ((slice(0, 8), "left"), (slice(16, 24), "right")):
        pos, rot = _pose_errors(world, q1[rows], T[rows], arm)
        assert bool((pos < 2e-3).all() & (rot < 2e-2).all()), (
            f"{arm}: pos {pos.max().item():.4f} rot {rot.max().item():.4f}"
        )
    # The arms interleaved, as a blocks refresh stacks them.
    perm = torch.cat([torch.arange(8, device="cuda") + 8 * b for b in (0, 2, 1, 3)])
    inter = ("left", "right", "left", "right")
    q_int = gn_project_balanced(world, q[perm], T[perm], inter, stances=world_stances(world, len(q[perm])),
                                heading=0.0)
    assert (q_int - q1[perm]).abs().max().item() <= 1e-5


def test_pose_error_resolves_sub_mrad_rotations_in_float32():
    """The checker's rotation error sees a 4e-4 rad rotation in float32."""
    from cutamp.utils.common import curobo_pose_error

    a = torch.eye(4).expand(2, 4, 4).clone()
    b = a.clone()
    b[:, :3, :3] = roma.rotvec_to_rotmat(torch.tensor([0.0, 0.0, 4e-4]))
    assert curobo_pose_error(a, b)[1].min().item() > 1e-4


def _sole_rows(world, q, arm, goals):
    """Return the sole residual, its Jacobian and ``arm``'s column mask at ``q`` against ``goals``."""
    from cutamp.optimization.ik.projection import _row_layout, _sole_residual_and_jacobian
    from cutamp.optimization.objective.balance import fk_state
    kin = world.kinematics_jac
    state = fk_state(world, q.contiguous(), kin, heading=0.0)
    col_mask, _ = _row_layout(world.model, (arm,), q.shape[0], q.shape[1], q.device, q.dtype)
    sole_idx = tuple(list(kin.tool_frames).index(frame) for frame in world.model.sole_frames)
    r, jac = _sole_residual_and_jacobian(state, sole_idx, goals, col_mask)
    return r.clone(), jac.clone(), col_mask


@needs_cuda
def test_sole_rows_match_finite_differences(world, zero_plan):
    """The sole rows are the goal minus FK, and their Jacobian matches central differences on every free column."""
    # 1 cm of base x off the stance reads -1 cm in x on both soles.
    model = world.model
    arm, _, q = first_pick(world, zero_plan)
    home = world.q_init.repeat(2, 1)
    home[1, list(model.joint_names).index("base_j_x")] += 0.01
    want = torch.zeros(2, 12, device=home.device)
    want[1, [0, 6]] = -0.01
    torch.testing.assert_close(_sole_rows(world, home, arm, world.stance_soles)[0], want, rtol=0, atol=1e-5)

    # Each posture aims at its own soles, so the differences see the Jacobian alone.
    idle = model.right_arm if arm == "left" else model.left_arm
    h = 1e-3
    assert len(q) >= 8
    for qi in q[:8]:
        own = torch.stack([poses(world, qi[None], frame)[0] for frame in model.sole_frames])
        _, jac, col_mask = _sole_rows(world, qi[None], arm, own)
        free = col_mask[0].nonzero().flatten()
        assert free.tolist() == [k for k in range(len(qi)) if not idle.start <= k < idle.stop]
        assert not bool(jac[..., idle].any())
        dq = h * torch.eye(len(qi), device=qi.device)[free]                       # one row per free column
        fd = -(_sole_rows(world, qi + dq, arm, own)[0] - _sole_rows(world, qi - dq, arm, own)[0]) / (2 * h)
        err = (jac[0][:, free] - fd.T).abs().amax(0)                              # [free]
        assert float(err.max()) <= 1e-3, model.joint_names[int(free[err.argmax()])]


def _assert_soles_held(world, q):
    pos, rot = sole_errors(world, q)
    assert float(pos.max()) <= 1e-3 and float(rot.max()) <= 0.01, (float(pos.max()), float(rot.max()))


@needs_cuda
def test_gn_holds_the_soles(world, zero_plan):
    """With its hand target moved 3 cm, the projection reaches toward it while holding both soles and the CoM."""
    from cutamp.optimization.ik.projection import gn_project_balanced
    arm, _, q0 = first_pick(world, zero_plan)
    targets, before = moved_targets(world, q0, arm)
    q = gn_project_balanced(world, q0, targets, arm, stances=world_stances(world, len(q0)), heading=0.0)
    _assert_soles_held(world, q)
    assert bool(balanced(world, q).all())
    after = hand_error(world, q, targets, arm)
    assert float(after.median()) < float(before.median()), (float(before.median()), float(after.median()))


@needs_cuda
def test_gn_holds_the_soles_out_of_reach(world, zero_plan):
    """Repeated projections toward unreachable targets keep both soles on the stance and every hand over 2 cm off."""
    from cutamp.optimization.ik.projection import gn_project_balanced
    arm, _, q = first_pick(world, zero_plan)
    targets, _ = moved_targets(world, q, arm, FAR)
    for _ in range(4):
        q = gn_project_balanced(world, q, targets, arm, stances=world_stances(world, len(q)), heading=0.0)
        hand = hand_error(world, q, targets, arm)
        assert float(hand.min()) > 0.02, float(hand.min())
        _assert_soles_held(world, q)


@needs_cuda
def test_gn_holds_the_com_in_the_stances_region(world, zero_plan, monkeypatch):
    """Every iteration passes ``_balanced_step`` the 12 sole rows and the stance's balance region."""
    import cutamp.optimization.ik.projection as projection
    arm, _, q0 = first_pick(world, zero_plan)
    targets, _ = moved_targets(world, q0, arm)
    calls, step, n = [], projection._balanced_step, len(q0)

    def spy(*args, **kwargs):
        jac_sole, r_sole, (normals, bounds, centre) = args[8:11]
        calls.append((tuple(jac_sole.shape[:2]), tuple(r_sole.shape), len(normals) == len(bounds) == n,
                      tuple(centre.shape)))
        return step(*args, **kwargs)

    monkeypatch.setattr(projection, "_balanced_step", spy)
    projection.gn_project_balanced(world, q0, targets, arm, stances=world_stances(world, n), heading=0.0)
    assert calls == [((n, 12), (n, 12), True, (n, 2))] * projection.GN_ITERS


@needs_cuda
def test_gn_without_sole_rows_slides_the_soles(world, zero_plan, monkeypatch):
    """With the sole rows zeroed, the same reach slides the soles off the stance."""
    import cutamp.optimization.ik.projection as projection
    arm, _, q0 = first_pick(world, zero_plan)
    targets, _ = moved_targets(world, q0, arm)

    def zeros(state, sole_idx, goals, col_mask):
        return col_mask.new_zeros(col_mask.shape[0], 12), col_mask.new_zeros(col_mask.shape[0], 12, col_mask.shape[1])

    monkeypatch.setattr(projection, "_sole_residual_and_jacobian", zeros)
    q = projection.gn_project_balanced(world, q0, targets, arm, stances=world_stances(world, len(q0)), heading=0.0)
    pos, _ = sole_errors(world, q)
    assert float(pos.max()) > 0.005, float(pos.max())


@needs_cuda
def test_noisy_starts_stand_on_the_stance(world):
    """Noisy starts stand on the stance, and a row whose base would leave a lowered box keeps home's base and body."""
    m, n = world.model, 256
    names, home = list(m.joint_names), world.q_init.clone()
    torch.manual_seed(0)
    q = noisy_start(world, n, "left", 0.3)
    pos, rot = sole_errors(world, q)
    assert float(pos.max()) <= 1e-5 and float(rot.max()) <= 1e-4, (float(pos.max()), float(rot.max()))
    lo, hi = world.joint_limits
    assert bool(((lo <= q) & (q <= hi)).all())
    held = [names.index(f"{side}_{joint}_joint") for side in ("left", "right") for joint in HELD_LEG_JOINTS]
    held += list(range(m.right_arm.start, m.right_arm.stop))
    assert torch.equal(q[:, held], home[held].expand(n, -1))
    for joint in MIRRORED_LEG_JOINTS:
        assert torch.equal(q[:, names.index(f"right_{joint}_joint")], q[:, names.index(f"left_{joint}_joint")]), joint
    idle = world.tool_frame_for_arm("right")
    moved = (poses(world, q, idle)[:, :3, 3] - poses(world, home.view(1, -1), idle)[:, :3, 3]).norm(dim=-1)
    assert float(moved.median()) >= 0.05, float(moved.median())
    assert not bool((q[:, m.base] == home[m.base]).all(-1).any())
    z = names.index("base_j_z")
    cut = hi.clone()
    cut[z] = q[:, z].median()
    out = stand_on_the_stance(world, q, lo, cut)
    fell_back = (out[:, m.base] == home[m.base]).all(-1)
    assert 0 < int(fell_back.sum()) < n, int(fell_back.sum())
    assert torch.equal(out[fell_back][:, m.body], home[m.body].expand(int(fell_back.sum()), -1))


def _spheres(world, q):
    """Return the robot's collision spheres at ``q``, cloned."""
    from cutamp.optimization.objective.balance import fk_state
    return fk_state(world, q, heading=0.0).robot_spheres.reshape(len(q), -1, 4).clone()


def _self_collision(world, q):
    """Return cuRobo's self-collision cost at ``q``, built as the cost function's."""
    from cutamp.robots.curobo import self_collision_cost
    cost = self_collision_cost(world.kinematics)
    cost.setup_batch_tensors(len(q), 1)
    return cost.forward(_spheres(world, q).unsqueeze(1).contiguous()).reshape(-1)


@needs_cuda
def test_collision_penetration_has_the_checkers_zero_set(world):
    """The collision penetration is positive exactly where the scene check or cuRobo's self-collision kernel is."""
    from cutamp.optimization.ik.projection import collision_penetration
    torch.manual_seed(0)
    q = torch.cat([noisy_start(world, 512, arm, s) for arm in ("left", "right") for s in (0.3, 0.6, 1.0)])
    spheres = _spheres(world, q)
    scene = world.collision_fn(spheres.unsqueeze(1).contiguous()).reshape(-1)
    hit = (scene > 0) | (_self_collision(world, q) > 0)
    assert 0.05 < float(hit.float().mean()) < 0.95, float(hit.float().mean())  # not vacuous
    assert torch.equal(collision_penetration(world, spheres) > 0, hit)


@needs_cuda
def test_collision_row_clears_contact_holding_the_hand(world, zero_plan, monkeypatch):
    """The collision row takes balanced self-contact postures out of contact with the hand, soles and CoM held."""
    import cutamp.optimization.ik.projection as projection
    from cutamp.optimization.ik.projection import gn_project_balanced
    from cutamp.utils.common import curobo_pose_error
    arm = first_pick(world, zero_plan)[0]
    torch.manual_seed(0)
    q = noisy_start(world, 1024, arm, 0.3)
    standing = (sole_errors(world, q)[0].amax(-1) <= 1e-4) & balanced(world, q)
    q0 = q[standing & (_self_collision(world, q) > 0)][:64]
    assert len(q0) >= 32, len(q0)
    targets = poses(world, q0, world.tool_frame_for_arm(arm))
    q = gn_project_balanced(world, q0, targets, arm, stances=world_stances(world, len(q0)), iters=10, heading=0.0)
    clear = _self_collision(world, q) == 0
    assert int((~clear).sum()) <= 1, int((~clear).sum())
    pos, rot = curobo_pose_error(poses(world, q, world.tool_frame_for_arm(arm)), targets)
    assert float(pos[clear].max()) <= POS_TOL and float(rot[clear].max()) <= ROT_TOL
    _assert_soles_held(world, q)
    assert bool(balanced(world, q).all())
    # Without the row, and with the lean limit lifted so the lean alone clears nothing, every posture stays in contact.
    monkeypatch.setattr(projection, "GN_LEAN_BACK", 10.0)
    blind = gn_project_balanced(world, q0, targets, arm, stances=world_stances(world, len(q0)), iters=10,
                                collision=False, heading=0.0)
    assert bool((_self_collision(world, blind) > 0).all())


@needs_cuda
def test_self_overlap_is_signed_and_has_its_gradient(world):
    from cutamp.optimization.ik.projection import self_sphere_overlaps
    from cutamp.optimization.objective.balance import fk_state

    kin = world.kinematics
    home, crossed = world.q_init.flatten(), hips_crossed(world)

    def self_overlap(postures):
        spheres = fk_state(world, postures, heading=0.0).robot_spheres.reshape(len(postures), 1, -1, 4)
        return self_sphere_overlaps(kin, spheres).amax(-1)[:, 0]

    q = torch.stack([home, crossed]).requires_grad_()
    overlap = self_overlap(q)
    assert overlap[0] < 0 < overlap[1]
    grad = torch.autograd.grad(overlap[1], q)[0][1]
    joint = grad.abs().argmax()
    assert abs(grad[joint]) > 1e-3
    delta = torch.zeros_like(home)
    delta[joint] = 1e-4
    plus, minus = self_overlap(torch.stack([crossed + delta, crossed - delta]))
    torch.testing.assert_close((plus - minus) / 2e-4, grad[joint], rtol=0.02, atol=2e-4)


@needs_cuda
def test_movable_spheres_are_where_the_rollout_puts_the_objects(world, zero_plan, monkeypatch):
    """The movables the projection checks at each pick and place posture are the cost function's movable spheres."""
    # TF32 off, since it rounds the two transforms differently.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    from cutamp.optimization.loop.rollout import RolloutFunction, movable_spheres_fn
    from cutamp.utils.common import transform_spheres
    skeleton, particles = zero_plan
    rollout = RolloutFunction(skeleton, world)(particles)
    spheres = torch.cat([transform_spheres(world.get_collision_spheres(obj), rollout["obj_to_pose"][obj.name])
                         for obj in world.movables], dim=2)
    ops = [(idx, op) for idx, op in enumerate(skeleton) if op.operator.metadata.action_type not in (None, "retract")]
    assert any(op.operator.metadata.action_type == "place" for _, op in ops)
    for ts, (idx, _) in enumerate(ops):
        torch.testing.assert_close(movable_spheres_fn(world, skeleton, idx)(particles),
                                   spheres[:, rollout["ts_to_pose_ts"][ts]], rtol=0, atol=1e-6)


@needs_cuda
def test_the_ik_ends_nearer_a_given_reference_and_stays_valid(world):
    q, target, stances = near_reaches(world, "right")
    ref = posture_reference(world, q, target, "right", stances, heading=0.0)
    out = settled_posture(world, ref.posture.float(), target, "right", stances, heading=0.0, reference=ref)
    far = PostureReference(standing_posture(world.model, stances, heading=0.0), ref.spread, torch.zeros_like(ref.lean),
                           physical_support_centroid(stances, world.model.sole_box).to(ref.com))
    other = settled_posture(world, ref.posture.float(), target, "right", stances, heading=0.0, reference=far)
    assert (likeness_cost(out, ref, world.model, "right") < likeness_cost(other, ref, world.model, "right")).all()
    pos, rot = curobo_pose_error(hand_poses(world, out, "right", heading=0.0), target)
    assert (pos < 0.005).all() and (rot < 0.05).all()
    planes = functional_region_planes(stances, world.model.sole_box, hip_height_percent(world.model, out))
    com = fk_state(world, out, heading=0.0).robot_com[..., :2].reshape(len(out), 2)
    assert (margin_from_support_planes(com, *planes) >= 0).all()


@needs_cuda
def test_a_call_without_a_reference_looks_one_up(world, monkeypatch):
    q, target, stances = near_reaches(world, "right"); seen = []
    real = projection.posture_reference
    monkeypatch.setattr(projection, "posture_reference", lambda *a, **k: seen.append(1) or real(*a, **k))
    gn_project_balanced(world, q, target, "right", stances, heading=0.0)
    gn_project_balanced(world, q, None, (), stances, heading=0.0)
    assert len(seen) == 1


@needs_cuda
def test_settled_posture_runs_its_staged_start_then_its_refreshes_on_one_lookup(world, monkeypatch):
    """The start's eight stages of five iterations each look their own reference up, one lookup after the start serves
    the twelve refreshes of three, and a given reference is never looked up."""
    q, target, stances = near_reaches(world, "right"); log = []
    solve, lookup = projection.gn_project_balanced, projection.posture_reference

    def spied_solve(*a, **k):
        log.append(("solve", k["iters"], k["reference"]))
        return solve(*a, **k)

    def spied_lookup(*a, **k):
        log.append(("lookup", lookup(*a, **k)))
        return log[-1][1]

    def schedule():
        return [(e[0], e[1], e[2] is not None) if e[0] == "solve" else (e[0],) for e in log]

    monkeypatch.setattr(projection, "gn_project_balanced", spied_solve)
    monkeypatch.setattr(projection, "posture_reference", spied_lookup)
    settled_posture(world, q, target, "right", stances, heading=0.0)
    assert schedule() == [("solve", 5, False), ("lookup",)] * 8 + [("lookup",)] + [("solve", 3, True)] * 12
    assert all(e[2] is log[16][1] for e in log[17:])  # every refresh aims at the one lookup after the start
    ref, log[:] = log[16][1], []
    settled_posture(world, q, target, "right", stances, heading=0.0, reference=ref)
    assert schedule() == [("solve", 5, True)] * 8 + [("solve", 3, True)] * 12
    assert all(e[2] is ref for e in log)


@needs_cuda
@pytest.mark.parametrize("shift", [0.12, -0.15])
def test_the_ik_balances_under_a_reference_whose_own_mass_centre_is_outside_the_region(world, shift):
    """Tables moved along the base's x give references whose own mass centres lie outside the functional region; the
    IK aimed at them still ends with its mass centre inside the region and the hand on target."""
    model, device = world.model, world.q_init.device
    along_x = torch.arange(len(model.joint_names), device=device) == model.base_index("x")
    moved = {s: t._replace(posture=t.posture + shift * along_x) for s, t in reach_tables(model, device).items()}
    for arm in ("left", "right"):
        q, target, stances = near_reaches(world, arm)
        ref = posture_reference(world, q, target, arm, stances, heading=0.0, tables=moved)
        out = settled_posture(world, q, target, arm, stances, heading=0.0, reference=ref)
        for posture, inside in ((ref.posture, False), (out, True)):
            planes = functional_region_planes(stances.double(), model.sole_box, hip_height_percent(model, posture))
            com = fk_state(world, posture.float(), heading=0.0).robot_com[..., :2].reshape(len(q), 2).double()
            margin = margin_from_support_planes(com, *planes)
            assert ((margin >= 0) if inside else (margin < 0)).all(), (arm, inside, margin)
        pos, rot = curobo_pose_error(hand_poses(world, out, arm, heading=0.0), target)
        assert (pos < 0.005).all() and (rot < 0.05).all(), (arm, pos, rot)
