"""The hierarchical Gauss–Newton projection (paper §III-C b, Eq. 9): batched IK, balance first, the planner's only IK.
Eq. 9 writes its first two levels; the levels below them are the plan's preferences.

Each covered Conf (a pick's or a place's) is the IK of a pose target that Adam moves. Damped Gauss-Newton
projects q onto that target's constraint manifold; on the 6-DOF pose residual alone, its step is

    dq = J^T (J J^T + lambda I)^-1 [t* - t(q); rotvec(R* R(q)^T)]

``gn_project_balanced`` puts that residual at level 2 of a hierarchy whose level 1 holds the CoM in the stance's
functional stability region, both soles on the stance (12 rows: the base columns are free), the robot out of
collision with the scene, the objects and itself (one row) and the trunk's lean back within ``GN_LEAN_BACK`` (one
row); below it, beside the collision row, come a plan's preferences in the order of its rank: the side lean toward 0,
the CoM toward the support's centre, and last the least human posture cost, or, in the plan's refreshes, little trunk
bow and turn (``upright_last``) on a posture that bows deeper than people do (``RobotModel.deepest_bow``; without that
number, on every posture). Every level weighs the joints by the model's human posture weights.

Its main caller: the plan's IK projection (``plan_optimization.PlanOptimization.project``, with stances), the collision
row on in every iteration, through :func:`gn_project_staged`: at the plan's start ``GN_START_ITERS`` iterations shared
among ``GN_START_STAGES`` calls, each aimed a step further along the way to the hand target, and at every refresh
inside the Adam loop ``GN_ITERS`` iterations from the stored q. :func:`settled_posture`, the two in a row, serves the
grasp choice (``sampling.grasp_choice``) and the posture weights' fit (``builders/posture_weights/fit.py``). Three more:
the approach check (``motion.step_preview``, ``preferences`` off, so levels 3 to 5 never run there), the step set's
stance postures (``builders/step_set``, no hand target) and the hand reach map's builder (``builders/reach_map``).
Its solves are the unchecked ``*_ex`` kernels, which wait on nothing (the Adam loop is host-launch-bound). Strictly
local: a row that doesn't converge resumes at the next refresh. On a world with the planner's CUDA graphs on
(``world.cuda_graphs``), each iteration's balanced step is replayed from a recording (:func:`_replayed_step`).
"""

import math
from collections import OrderedDict
from functools import lru_cache
from typing import Optional, Sequence, Tuple

import roma
import torch


from cutamp._curobo_internals import sphere_position_vjp
from cutamp.optimization.objective.posture_cost import posture_offset, posture_scale, standing_posture

# ponytail: fixed schedule tuned for mm-scale drift; revisit only if the
# refreshes leave a fat non-converged band.
GN_ITERS = 3
#: The iterations at a plan's start, where each pick and place posture begins as the posture the robot stands in and
#: the projection takes its hand to the target. 40: on the six scenes over six seeds, 60 gave the same count of
#: valid candidates at the start; a refresh, whose postures already reach, takes ``GN_ITERS``.
GN_START_ITERS = 40
#: The stages the starting projection leads each hand to its target in (``GN_START_ITERS`` shared among them): on the
#: two stepping scenes over six seeds, 8 stages planned in 8.4 and 7.0 s (median), 4 in 9.8 and 9.4 s, one in 11.9 and
#: 10.0 s.
GN_START_STAGES = 8
# Levenberg damping on JJ^T. Units mix metres/radians; at mm/mrad residuals
# the conditioning effect dominates and the bias is negligible.
GN_DAMPING = 1e-4
# Per-iteration |dq_i| cap (rad, or metre on the base's translation columns).
# Acts as a crude trust region: measured on a 0.45 rad lean
# (18 cm pose error), UNclamped steps overshoot to 45+ cm while clamped
# descent converges linearly at ~0.7x error/iter. mm-scale refresh drift
# never saturates it, so warm-start convergence stays effectively quadratic;
# corrections big enough to ride the clamp take more iterations (the start's GN_START_ITERS) or a later refresh.
GN_STEP_CLAMP = 0.15
# A CoM past a side of its balance region (or that a step
# would push past one) is driven this far inside that side, absorbing ~2-4 mm of
# linearization error. A CoM already inside is left alone: optimized confs
# cluster within 1 cm of the edge, and a 1 cm activation band knocked 27/240
# of them off their pose on the captured rows.
GN_COM_MARGIN = 0.005
# A conf in collision (summed penetration c > 0, :func:`collision_penetration`) is driven this far past contact,
# as the CoM is driven GN_COM_MARGIN inside its edge: a solver margin that absorbs the linearization error, not
# a clearance a plan must keep. No band ahead of contact: a pick's palm sits 2-3 mm from its own block.
GN_COLL_MARGIN = 0.005
#: The furthest a posture's trunk may lean back (:func:`cutamp.optimization.objective.plan_costs.forward_lean`,
#: negative), radians: a limit, held at level 1 and read by the checker (``NoLeanBack``). 10 degrees: of 3,796 human
#: reaches to targets in front with the feet planted (BONES-SEED), 99 % lean back under 5.1 degrees and 2 exceed 10;
#: the backward leans in that data reach targets behind, which the planner steps to. Without it, 27 to 45 % of a T2
#: floor plan's postures folded back over 30 degrees where the part lay to the side, and passed every check.
GN_LEAN_BACK = math.radians(10)
# A trunk past GN_LEAN_BACK (or that a step would take past it) is driven this far inside it, as the CoM and the
# penetration are inside theirs: a solver margin for the linearization, radians.
GN_LEAN_MARGIN = 0.005


@lru_cache(maxsize=None)
def _self_pairs(kin):
    """``(i [P], j [P], pad [S])``: the sphere pairs cuRobo's self-collision kernel checks on ``kin`` (long
    indices), kept where both spheres are real (the kernel skips a pair with a negative padded radius; a
    disabled sphere's radius is -100), and the per-sphere padding the kernel adds to each radius. FK moves only
    the centres, and objects attach to the motion planner's own kinematics, never to the world's, so the filter
    holds. Cached, since building it reads the host; never evict it: a captured CUDA graph keeps reading it."""
    cfg = kin.get_self_collision_config()
    pad = cfg.sphere_padding
    radius = kin.robot_spheres[:, 3].to(pad.device) + pad
    pairs = cfg.collision_pairs.long()
    pairs = pairs[(radius[pairs] >= 0).all(-1)]
    return pairs[:, 0].contiguous(), pairs[:, 1].contiguous(), pad


def self_sphere_overlaps(kin, spheres):
    """Signed overlap in metres per active cuRobo pair; negative values give separation."""
    i, j, pad = _self_pairs(kin)
    centers, radii = spheres[..., :3], spheres[..., 3] + pad
    return radii[..., i] + radii[..., j] - (centers[..., i, :] - centers[..., j, :]).norm(dim=-1)


def collision_penetration(world, spheres: torch.Tensor, movables: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``[N]``: the summed linear penetration depth (m) of the robot's ``spheres`` ``[N, S, 4]`` (an FK of
    ``world.kinematics`` or one of its sites; differentiable) with the static scene (``world.collision_fn``),
    with ``movables`` ``[N, M, 4]`` (world-frame object spheres,
    :func:`cutamp.optimization.loop.rollout.movable_spheres_fn`) and with itself. Zero exactly where the constraint
    checker's terms on the robot are (``robot_to_world``, the robot's sphere overlap in ``{t}_movables`` and
    ``self_collision``): the self term sums
    ``relu(r_i + r_j - d)`` over the kernel's pairs, which is positive where the kernel's ``(r_i + r_j)^2 - d^2``
    is, and has a gradient on every penetrating pair, not only the deepest."""
    spheres = spheres.reshape(spheres.shape[0], -1, 4)
    pen = world.collision_fn(spheres.unsqueeze(1).contiguous()).reshape(-1)
    if movables is not None:
        from cutamp.utils.collision import sphere_to_sphere_overlap
        pen = pen + sphere_to_sphere_overlap(spheres, movables)
    return pen + self_sphere_overlaps(world.kinematics, spheres).relu().sum(-1)


@lru_cache(maxsize=None)
def _row_layout(model, arms: tuple[str, ...], n: int, dof: int, device, dtype):
    """``(col_mask [n, dof], is_left [n])`` for ``n`` rows in ``len(arms)`` equal
    dep-major blocks, block ``i`` on ``arms[i]``: the columns GN may move in
    ``model``'s cspace (the inactive arm stays frozen, so that hand rides with
    the trunk) and each row's tool frame. Cached, since building it is a host-to-device
    copy; never mutate or evict it: a captured CUDA graph keeps reading its
    addresses. No arms (``()``): no hand task, only the base and leg columns move (the arms and waist held)."""
    if not arms:
        col_mask = torch.zeros(n, dof, dtype=dtype)
        col_mask[:, model.base] = col_mask[:, model.legs] = 1.0
        return col_mask.to(device), torch.zeros(n, dtype=torch.bool, device=device)
    if n % len(arms) or not set(arms) <= {"left", "right"}:
        raise ValueError(f"{n} rows over arms {arms}: need equal dep blocks, each 'left' or 'right'")
    col_mask = torch.ones(len(arms), dof, dtype=dtype)
    for i, arm in enumerate(arms):
        col_mask[i, model.right_arm if arm == "left" else model.left_arm] = 0.0
    is_left = torch.tensor([arm == "left" for arm in arms])
    return (
        col_mask.repeat_interleave(n // len(arms), dim=0).to(device),
        is_left.repeat_interleave(n // len(arms)).to(device),
    )


def _setup(world, q_full: torch.Tensor, arms: tuple[str, ...]):
    """Kinematics handles, joint limits, both tool frames as ``((left, jac
    index), (right, jac index))``, and the :func:`_row_layout` of ``arms``."""
    kin = world.kinematics_jac
    frames = tuple(
        (frame, list(kin.tool_frames).index(frame))
        for frame in (world.tool_frame_for_arm("left"), world.tool_frame_for_arm("right"))
    )
    joint_names = list(world.model.joint_names)
    q = q_full.detach().clone()

    lower, upper = world.joint_limits.to(q.device, q.dtype)
    col_mask, is_left = _row_layout(world.model, arms, q.shape[0], q.shape[1], q.device, q.dtype)
    return kin, frames, joint_names, q, lower, upper, col_mask, is_left


def _rotmat_to_rotvec(R: torch.Tensor) -> torch.Tensor:
    """``roma.rotmat_to_rotvec`` (roma 1.5.4), bit for bit, without the host syncs
    of its ``nonzero`` row splits: every candidate is built, then gathered."""
    m = R.reshape(-1, 3, 3)
    diag = m.diagonal(dim1=-2, dim2=-1)
    tr = diag.sum(-1)
    choice = torch.cat([diag, tr[:, None]], dim=-1).argmax(-1)
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = m.reshape(-1, 9).unbind(-1)
    cand = torch.stack([                                            # [n, choice, xyzw]
        torch.stack([1 - tr + 2 * m00, m10 + m01, m20 + m02, m21 - m12], -1),
        torch.stack([m01 + m10, 1 - tr + 2 * m11, m21 + m12, m02 - m20], -1),
        torch.stack([m02 + m20, m12 + m21, 1 - tr + 2 * m22, m10 - m01], -1),
        torch.stack([m21 - m12, m02 - m20, m10 - m01, 1 + tr], -1),
    ], dim=1)
    quat = cand.gather(1, choice.view(-1, 1, 1).expand(-1, 1, 4)).squeeze(1)
    quat = quat / torch.norm(quat, dim=1)[:, None]

    quat = torch.where(quat[:, 3:] < 0, -quat, quat)  # w >= 0: angle in [0, pi]
    half_angle = torch.atan2(torch.norm(quat[:, :3], dim=1), quat[:, 3])
    angle = 2 * half_angle
    scale = torch.where(
        torch.abs(angle) <= 1e-3,
        2 + angle ** 2 / 12 + 7 * angle ** 4 / 2880,
        angle / torch.sin(half_angle),  # 0/0 at angle 0, but that row takes the series
    )
    return (scale[:, None] * quat[:, :3]).reshape(R.shape[:-2] + (3,))


def _row_tool_pose(state, left: str, right: str, is_left):
    """Each row's own arm's tool pose ``(position [N, 3], quaternion [N, 4]
    wxyz)``: frame ``left`` where ``is_left``, else ``right``."""
    N = is_left.shape[0]
    pose_l = state.tool_poses.get_link_pose(left)
    pose_r = state.tool_poses.get_link_pose(right)
    row = is_left.view(N, 1)
    return (
        torch.where(row, pose_l.position.reshape(N, 3), pose_r.position.reshape(N, 3)),
        torch.where(row, pose_l.quaternion.reshape(N, 4), pose_r.quaternion.reshape(N, 4)),
    )


def _pose_residual_and_jacobian(state, frames, world_from_ee, col_mask, is_left):
    """World-frame residual ``[Δpos; rotvec(R* R^T)]`` ``[N, 6]`` and the
    column-masked tool Jacobian ``[N, 6, dof]``, each row on its own arm's frame."""
    (left, left_idx), (right, right_idx) = frames
    pos, quat = _row_tool_pose(state, left, right, is_left)
    # cuRobo quaternions are wxyz; roma expects xyzw.
    rot = roma.unitquat_to_rotmat(quat.roll(-1, dims=-1))
    r_pos = world_from_ee[:, :3, 3] - pos
    r_rot = _rotmat_to_rotvec(world_from_ee[:, :3, :3] @ rot.transpose(-1, -2))
    return torch.cat([r_pos, r_rot], dim=-1), _row_tool_jacobian(state, frames, col_mask, is_left)


def _model_columns(jacs, col_mask):
    """The kinematics' tool Jacobians ``[..., joints]`` on the model's joints (``col_mask``'s ``[N, dof]``): without
    the heading joint's column, which is the first where the kinematics have it free
    (:func:`cutamp.robots.curobo.heading_index`). The heading is the chart a posture is written in, not a freedom."""
    return jacs if jacs.shape[-1] == col_mask.shape[-1] else jacs[..., 1:]


def _row_tool_jacobian(state, frames, col_mask, is_left):
    """Each row's own arm's column-masked tool Jacobian ``[N, 6, dof]``: rows 0-2
    linear, 3-5 angular, world frame (finite-diff verified; see test_projection.py)."""
    (_, left_idx), (_, right_idx) = frames
    jacs = _model_columns(state.tool_jacobians[:, 0], col_mask)
    jac = torch.where(is_left.view(-1, 1, 1), jacs[:, left_idx], jacs[:, right_idx])
    return jac * col_mask.unsqueeze(1)


def _sole_residual_and_jacobian(state, sole_idx: Tuple[int, int], goals: torch.Tensor, col_mask: torch.Tensor):
    """Both soles' world-frame residual ``[N, 12]`` against ``goals``, ``[2, 4, 4]`` (one stance for every row) or
    ``[N, 2, 4, 4]`` (a stance per row), rows [left Δpos, left rotvec, right Δpos, right rotvec]
    (:func:`_pose_residual_and_jacobian`'s metric), and their column-masked Jacobian ``[N, 12, dof]``. ``sole_idx``
    holds the soles' indices among the tool frames."""
    N = col_mask.shape[0]
    poses = state.tool_poses
    pos = torch.stack([poses.position[:, 0, i] for i in sole_idx], dim=1)        # [N, 2, 3]
    quat = torch.stack([poses.quaternion[:, 0, i] for i in sole_idx], dim=1)     # [N, 2, 4], wxyz
    rot = roma.unitquat_to_rotmat(quat.roll(-1, dims=-1))
    r_pos = goals[..., :3, 3] - pos
    r_rot = _rotmat_to_rotvec(goals[..., :3, :3] @ rot.transpose(-1, -2))
    jacs = _model_columns(state.tool_jacobians[:, 0], col_mask)
    jac = torch.stack([jacs[:, i] for i in sole_idx], dim=1).reshape(N, 12, -1)
    return torch.cat([r_pos, r_rot], dim=-1).reshape(N, 12), jac * col_mask.unsqueeze(1)


def _prioritized_step(jac_com, com, active, com_target, jac, r, damping, jac_sole, r_sole, jac_coll=None,
                      r_coll=None):
    """One two-level step (Siciliano-Slotine form). Level 1 moves the active
    CoM axes to ``com_target`` with minimum norm, closes the soles' residual
    (``jac_sole`` ``[B, 12, dof]`` and ``r_sole`` ``[B, 12]``), whose rows are
    always active, and, given the collision row and the lean limit's ``jac_coll`` ``[B, 1-2, dof]`` and ``r_coll``
    ``[B, 1-2]`` (zeroed by the caller where inactive), moves the penetration and the lean by ``r_coll``; level 2 is
    damped GN on the pose residual inside the null space of level 1. Inactive
    CoM rows are zeroed, so they drop out of both levels.

    Both levels run in float64: cuRobo turns TF32 matmuls on, and level 1's
    Gram (up to 16 rows, condition number ~1e3) amplified their ~1e-3 relative error into
    level 2's null space. On 64 balanced blocks pick confs reaching 3 cm,
    float32 left 3 with a sole 1.5-12 mm off the stance after a call, float64
    none over 0.35 mm.

    Returns ``(dq1, dq2, ja)``: ``ja`` is level 1's rows ``[B, 14-16, dof]`` (float64), for the levels below
    (:func:`_null_space_step`, :func:`_posture_step`)."""
    dtype = jac.dtype
    a = active.to(dtype)
    ja = jac_com * a.unsqueeze(-1)                                  # [B, 2, dof]
    t1 = (com_target - com) * a
    extra = [(j, t) for j, t in ((jac_sole, r_sole), (jac_coll, r_coll)) if j is not None]
    f64 = torch.float64
    ja = torch.cat([ja, *(j for j, _ in extra)], dim=1).to(f64)      # [B, 14-16, dof]
    t1 = torch.cat([t1, *(t for _, t in extra)], dim=1).to(f64)
    jac, r, damping = jac.to(f64), r.to(f64), damping.to(f64)
    # Batched LU stays in cuBLAS's sync-free kernels up to 16 x 16, so these inverses capture.
    gram = ja @ ja.transpose(-1, -2) + 1e-6 * torch.eye(ja.shape[1], device=jac.device, dtype=jac.dtype)
    ja_pinv = ja.transpose(-1, -2) @ torch.linalg.inv_ex(gram)[0]   # [B, dof, 14-16]
    dq1 = (ja_pinv @ t1.unsqueeze(-1)).squeeze(-1)
    eye_dof = torch.eye(jac.shape[-1], device=jac.device, dtype=jac.dtype)
    jn = jac @ (eye_dof - ja_pinv @ ja)                             # [B, 6, dof]
    eye6 = torch.eye(6, device=jac.device, dtype=jac.dtype)
    rhs = r - (jac @ dq1.unsqueeze(-1)).squeeze(-1)
    y = torch.linalg.solve_ex(jn @ jn.transpose(-1, -2) + damping * eye6, rhs.unsqueeze(-1))[0]
    dq2 = (jn.transpose(-1, -2) @ y).squeeze(-1)
    return dq1.to(dtype), dq2.to(dtype), ja


def _null_space_off(ja, jac, extra=None):
    """``x [B, m, dof] -> x N`` float64: rows ``x`` projected into the null space ``N`` of level 1's rows ``ja``
    ``[B, k, dof]``, of the hand rows ``jac`` ``[B, 6, dof]`` and, given, of ``extra`` ``[B, e, dof]``, a level's
    between the hand and the one that projects, every Jacobian on that level's columns.

    The null space is the stacked rows ``A = [ja; jac; extra]``'s, ``I - A^T (A A^T + eps I)^-1 A``, by block
    inversion: ``N1 = I - ja^+ ja``, then each further block ``b`` projected off the ones above it (``b N``) and its
    Schur complement ``b N b^T + eps I``, so no inverse is over 16 x 16 and the call captures, and no
    ``[B, dof, dof]`` projector is formed. Taking level 2's ``jn jn^T`` (``jac N1^2 jac^T``) for the hand's complement
    instead is right only where the regularized ``N1`` is idempotent: on the blocks scene's floor picks, where
    level 1 is near-singular (a singular value ~2e-4) and level 3 has no exact freedom left, that step moved the hand
    up to 0.4 m per step. Float64, as levels 1-2, with ``eps`` 1e-9: the leak into any row of ``A`` is at most
    ``sqrt(eps) / 2`` per unit step; there it was under 1.5e-5 against 1.3e-3 at levels 1-2's 1e-6, and at 1e-12 the
    16-row inverse lost 1.5e-2 to rounding."""
    f64, eps = torch.float64, 1e-9

    def eye(n):
        return torch.eye(n, device=jac.device, dtype=f64)

    ja, jac = ja.to(f64), jac.to(f64)
    ja_pinv = ja.mT @ torch.linalg.inv_ex(ja @ ja.mT + eps * eye(ja.shape[1]))[0]   # [B, dof, k]
    jn = jac - (jac @ ja_pinv) @ ja                                                 # jac N1
    s_inv = torch.linalg.inv_ex(jn @ jac.mT + eps * eye(6))[0]                      # (jac N1 jac^T + eps I)^-1

    def off12(x):                                                                   # x N, off levels 1 and 2
        x = x - (x @ ja_pinv) @ ja
        return x - ((x @ jac.mT) @ s_inv) @ jn

    if extra is None:
        return off12
    extra = extra.to(f64)
    en = off12(extra)
    e_inv = torch.linalg.inv_ex(en @ extra.mT + eps * eye(extra.shape[1]))[0]

    def off(x):                                                                     # and off ``extra``
        x = off12(x)
        return x - ((x @ extra.mT) @ e_inv) @ en

    return off


def _null_space_step(ja, jac, rows, target, extra=None, damping=None):
    """``[B, dof]`` float64: damped least squares of ``rows`` ``[B, m, dof]`` toward ``target`` ``[B, m]`` in the null
    space of level 1's rows ``ja`` ``[B, k, dof]``, of the hand rows ``jac`` ``[B, 6, dof]`` and, given, of
    ``extra`` ``[B, e, dof]``, a level's between the hand and this one (:func:`_null_space_off`), every Jacobian on
    this level's columns: the step of GN's preference levels 3 and 4 (:func:`_side_lean_row`, :func:`_centring_step`)
    and of level 5's upright form (:func:`_upright_rows`); its other form, the least human posture cost, takes its own
    closed form (:func:`_posture_step`). The damping grows with the target's residual, as level 2's does, or is held at
    ``damping``.

    With it held the rows are projected twice. Where a row has almost no freedom left, the trace that the projection's
    ``eps`` lets through is not small beside so small a damping: one projection moved the soles up to 1 mm and the CoM
    up to 2.4 mm in a step, two 1e-6 or less on all but 2 of 1,536 random rows (the worst 1.2e-4 rad of side
    lean).

    The level's own solve is on its Schur complement too, ``M = rows N rows^T`` (``N`` twice with the damping held): its
    rows then move by ``M (M + damping)^-1`` of ``target``, whose eigenvalues are below 1, so they never pass it."""
    f64 = torch.float64
    rows0, target = rows.to(f64), target.to(f64)
    off = _null_space_off(ja, jac, extra)
    rows = off(rows0)
    if damping is None:
        damping = (GN_DAMPING + (target * target).sum(-1)).view(-1, 1, 1)
    else:
        rows = off(rows)
    eye = torch.eye(rows.shape[1], device=jac.device, dtype=f64)
    y = torch.linalg.solve_ex(rows @ rows0.mT + damping * eye, target.unsqueeze(-1))[0]
    return (rows.mT @ y).squeeze(-1)


def _posture_step(ja, jac, target, extra=None):
    """Level 5's first form, the least human posture cost, in scaled columns: N t / (1 + d), d = GN_DAMPING + |t|^2,
    with N the projector off level 1, the hand and ``extra`` (:func:`_null_space_off`). It is :func:`_null_space_step`
    with identity rows wherever N is an exact projector (its eigenvalues 1 and 0 give 1/(1+d) and 0), with no dof x dof
    solve. With eps 1e-9 a direction level 1 holds at singular value s differs by about eps/(s^2 d), and there this
    step moves less, not more."""
    t = target.to(torch.float64)
    d = GN_DAMPING + (t * t).sum(-1, keepdim=True)
    return _null_space_off(ja, jac, extra)(t.unsqueeze(1)).squeeze(1) / (1 + d)


def _centring_step(ja, jac, jac_com, com_lin, extra):
    """The CoM toward the support's centre from ``com_lin`` ``[B, 2]``, the CoM about that centre (metres) after the
    levels above, linear on every column, in the null space of level 1's rows ``ja`` ``[B, k, dof]`` and of the hand
    rows ``jac`` ``[B, 6, dof]`` (:func:`_null_space_step`), every Jacobian on this level's columns. The step lowers
    the CoM's squared distance from the centre.

    Without the level, GN's minimum-norm steps leave the CoM wherever level 1 stops it, at the region's edge: GN IK's
    blocks first picks sat at a median 0.95 (x) and 0.96 (|y|) of the way out, with the base slid 0.12-0.18 m
    sideways onto one leg, and trajopt's move there from home needed 1.06-1.37 of the Left_Ankle_Roll's
    effort.

    ``extra`` ``[B, e, dof]`` puts the level below another one, whose rows those are: the step is then in their null
    space too (:func:`_null_space_step`)."""
    f64 = torch.float64
    return _null_space_step(ja, jac, jac_com.to(f64), -com_lin.to(f64), extra=extra).to(jac_com.dtype)


def _side_lean_row(q, cols, free, heading, home=(0.0, 0.0)):
    """``(rows [B, 1, dof], target [B, 1])``, float64: the side lean a stepped plan's preferences read
    (:func:`cutamp.optimization.objective.plan_costs.side_lean`, the trunk's up axis along the left of the stance
    heading ``heading`` ``[B]``), linear in the base's pitch and roll (``cols``) at ``q`` ``[B, dof]`` on the columns
    ``free`` leaves, and minus its value there. The lean is measured from home's up axis turned to ``heading``, as the
    plan's is: ``home`` is home's pitch and roll (the model's ``home_lean``), and its roll's part is a constant. The
    forward bow has no row: those preferences leave it free."""
    f64 = torch.float64
    pitch, roll = cols
    p, r, h = q[:, pitch].to(f64), q[:, roll].to(f64), heading.to(f64)
    rows = torch.zeros(free.shape[0], 1, free.shape[1], device=free.device, dtype=f64)
    rows[:, 0, pitch] = -h.sin() * r.cos() * p.cos() * free[:, pitch].to(f64)
    rows[:, 0, roll] = (h.sin() * r.sin() * p.sin() - h.cos() * r.cos()) * free[:, roll].to(f64)
    return rows, (h.sin() * r.cos() * p.sin() + h.cos() * r.sin() - math.sin(home[1])).unsqueeze(-1)


def _upright_rows(q, free, heading, standing, model):
    """``(rows [B, 2, dof], target [B, 2])``, float64: level 5's upright form, the trunk's bow and its turn, linear at
    ``q`` ``[B, dof]`` on the columns ``free`` leaves, and minus their values there. Row 0 is the forward lean
    (:func:`cutamp.optimization.objective.plan_costs.forward_lean`, the angle ``atan2(a, z)`` of the trunk's up axis
    along ``heading`` ``[B]`` over its vertical part, less home's pitch) in the base's pitch and roll: an angle's slope
    points back to upright from any tilt, where a sine's turns past 90 degrees. Row 1 is the base's yaw from
    ``standing`` ``[B, dof]``'s, the stance's heading plus home's yaw, the short way round
    (:func:`~cutamp.optimization.objective.posture_cost.posture_offset`)."""
    yaw = model.joint_names.index("base_j_yaw")
    bow, lean = _forward_lean_row(q, free, heading, model)
    turn = torch.zeros_like(bow)
    turn[:, 0, yaw] = free[:, yaw].to(turn)
    return torch.cat([bow, turn], 1), -torch.stack([lean, posture_offset(q, standing, model)[:, yaw]], -1)


def _forward_lean_row(q, free, heading, model):
    """``(row [B, 1, dof], lean [B])``, float64: the forward lean of ``q`` ``[B, dof]`` on the stance heading
    ``heading`` ``[B]`` (:func:`cutamp.optimization.objective.plan_costs.forward_lean`) and its slope in the base's
    pitch and roll on the columns ``free`` leaves: :func:`_upright_rows`' row 0, and the row level 1 holds the lean's
    limit with (``GN_LEAN_BACK``)."""
    f64 = torch.float64
    pitch, roll = (model.joint_names.index(f"base_j_{axis}") for axis in ("pitch", "roll"))
    p, r, h = q[:, pitch].to(f64), q[:, roll].to(f64), heading.to(f64)
    a, z = h.cos() * r.cos() * p.sin() - h.sin() * r.sin(), r.cos() * p.cos()
    da = (h.cos() * r.cos() * p.cos(), -h.cos() * r.sin() * p.sin() - h.sin() * r.cos())       # d/dpitch, d/droll
    dz = (-r.cos() * p.sin(), -r.sin() * p.cos())
    n = a * a + z * z
    row = torch.zeros(free.shape[0], 1, free.shape[1], device=free.device, dtype=f64)
    for k, col in enumerate((pitch, roll)):
        row[:, 0, col] = (z * da[k] - a * dz[k]) / n * free[:, col].to(f64)
    return row, torch.atan2(a, z) - model.home_lean[0]


def _fraction_that_fits(base, extra):
    """Largest ``f`` in [0, 1] with ``|base + f * extra| <= GN_STEP_CLAMP`` per joint."""
    room = (GN_STEP_CLAMP - base * extra.sign()) / extra.abs().clamp_min(1e-12)
    return room.amin(-1, keepdim=True).clamp(0.0, 1.0)


def _fraction_in_limits(pos, extra, lower, upper):
    """Largest ``f`` in [0, 1] with ``lower <= pos + f * extra <= upper`` on every joint that ``extra`` moves,
    ``[B, 1]``: 0 where it pushes a joint already at a limit further."""
    room = torch.where(extra > 0, upper - pos, pos - lower).clamp_min(0.0)
    frac = torch.where(extra == 0, 1.0, room / extra.abs().clamp_min(1e-12))
    return frac.amin(-1, keepdim=True).clamp(0.0, 1.0)


def _add_scaled(q, step, dq, lower, upper):
    """``step`` plus the largest fraction of ``dq`` that keeps it in the ``GN_STEP_CLAMP`` box and every joint of
    ``q + step`` inside [``lower``, ``upper``]."""
    f = torch.minimum(_fraction_that_fits(step, dq), _fraction_in_limits(q + step, dq, lower, upper))
    return step + f * dq


def _scaled_step(q, dq1, dq2, lower, upper, *below):
    """Levels 1-2's step (and, given, those of the levels ``below`` them, in order), trust region in priority order:
    ``dq1`` scaled into the ``GN_STEP_CLAMP`` box, plus the largest fraction of ``dq2`` that still fits, then of each
    level below. Each fraction also keeps every joint inside [``lower``, ``upper``]: the caller's final clamp would
    cut a crossing joint's motion, and that cut moves the soles by the joint's column of the sole Jacobian. Scaling a
    level keeps it in the null space of the levels above it; cutting one joint's motion does not."""
    f1 = torch.minimum(_fraction_that_fits(torch.zeros_like(dq1), dq1), _fraction_in_limits(q, dq1, lower, upper))
    step = f1 * dq1
    for dq in (dq2, *below):
        step = _add_scaled(q, step, dq, lower, upper)
    return step


def _crossing_joints(q, dq1, dq2, lower, upper):
    """``[B, dof]`` bool: the joints that levels 1-2's box-scaled step (as :func:`_balanced_step` scales it) would
    carry past a limit, either level pushing them outward."""
    s1 = _fraction_that_fits(torch.zeros_like(dq1), dq1) * dq1
    s2 = _fraction_that_fits(s1, dq2) * dq2
    p1, p2 = q + s1, q + s1 + s2
    return ((p1 > upper) & (s1 > 0)) | ((p1 < lower) & (s1 < 0)) | ((p2 > upper) & (s2 > 0)) | ((p2 < lower) & (s2 < 0))


def _lower_level_blocked(q, above, dq, lower, upper):
    """``[B, dof]`` bool: the joints that a lower level's step ``dq`` (level 3's, 4's or 5's) pushes outward from where
    the box-scaled steps of the levels ``above`` it (in priority order, as :func:`_crossing_joints` scales levels
    1-2's) leave them: at a limit already, or carried past one."""
    s = _fraction_that_fits(torch.zeros_like(above[0]), above[0]) * above[0]
    for d in above[1:]:
        s = s + _fraction_that_fits(s, d) * d
    p = q + s
    p_new = p + _fraction_that_fits(s, dq) * dq
    up = ((p >= upper - 1e-5) | (p_new > upper)) & (dq > 0)
    return up | (((p <= lower + 1e-5) | (p_new < lower)) & (dq < 0))


def _sole_closing_step(state, frames, sole_idx, goals, q, lower, upper, col_mask, is_left):
    """The step that ends a call, from a pose-only FK ``state`` at ``q``: the 12 sole rows
    against ``goals`` (:func:`_sole_residual_and_jacobian`'s, one stance or a stance per row, with ``lower`` and
    ``upper`` ``[dof]`` or ``[N, dof]``) as level 1, and the hand rows, held where they are, as level 2 in their null
    space, so the hand does not ride the correction (``frames`` ``None``: no hand rows). Each iteration's level 1 holds
    the soles only to first order, so a saturated last step leaves a second-order drift that nothing else in the call
    would correct.

    No CoM rows (so no autograd). Joints at a limit are frozen, and one re-solve freezes the
    joints the first solve would carry past one; then the step is scaled into the box and the limits as levels
    1-2 are (:func:`_scaled_step`). Without the re-solve, a joint near its limit capped the correction on some
    out-of-reach rows, leaving 2.9 mm. Float64, as :func:`_prioritized_step`, but it projects the hand
    rows off level 1 as ``h - (h a^+) a``, without that function's ``[N, dof, dof]`` projector: 0.6 ms against
    0.95 ms per solve at 2048 rows, captured."""
    f64 = torch.float64
    r_sole, jac_sole = _sole_residual_and_jacobian(state, sole_idx, goals, col_mask)
    a0 = jac_sole.to(f64)
    h0 = (_row_tool_jacobian(state, frames, col_mask, is_left).to(f64) if frames is not None
          else torch.zeros(a0.shape[0], 6, a0.shape[-1], device=q.device, dtype=f64))
    t1 = r_sole.to(f64).unsqueeze(-1)
    eye12 = 1e-6 * torch.eye(12, device=q.device, dtype=f64)
    eye6 = GN_DAMPING * torch.eye(6, device=q.device, dtype=f64)
    free = col_mask * ((q < upper - 1e-5) & (q > lower + 1e-5))
    for _ in range(2):
        fc = free.to(f64).unsqueeze(1)
        a, h = a0 * fc, h0 * fc
        a_pinv = a.mT @ torch.linalg.inv_ex(a @ a.mT + eye12)[0]          # [N, dof, 12]
        dq1 = a_pinv @ t1
        jn = h - (h @ a_pinv) @ a                                         # [N, 6, dof]
        dq2 = jn.mT @ torch.linalg.solve_ex(jn @ jn.mT + eye6, -(h @ dq1))[0]
        dq1, dq2 = dq1.squeeze(-1).to(q.dtype), dq2.squeeze(-1).to(q.dtype)
        free = free * ~_crossing_joints(q, dq1, dq2, lower, upper)
    return _scaled_step(q, dq1, dq2, lower, upper)


def _plane_violations(normals, bounds, p):
    """``[N, K]``: how far ``p`` ``[N, 2]`` is past each plane ``normal . p <= bound`` of a region (``normals``
    ``[N, K, 2]``, ``bounds`` ``[N, K]``), positive outside; ``-inf`` on a plane with an infinite bound."""
    return (normals * p.unsqueeze(-2)).sum(-1) - bounds


def _region_balance_rows(normals, bounds, seen, at_com, jac_com):
    """Level 1's two balance rows on a region (:func:`_balanced_step` with ``region``), ``(rows [N, 2, dof], v
    [N, 2], held [N, 2])``: each a plane's ``normal . jac_com``, its violation at the CoM (``at_com`` ``[N, K]``) and
    whether level 1 holds it. ``seen`` ``[N, K]`` is each plane's largest violation so far in the call; a plane is
    held while it is above 0. The first row is the plane most violated, the second the most violated of the others
    once the CoM sits ``GN_COM_MARGIN`` inside the first (every violation moved by that shift along the first's
    normal): two held sides fix the CoM in the plane, as the rectangle's two axes do. Planes are picked by index, so
    a plane with an infinite bound (``seen`` ``-inf``) is never held and never displaces a finite plane's pick; a row
    not held has ``v`` 0, as :func:`_prioritized_step` zeroes its target."""
    k1 = seen.argmax(-1, keepdim=True)                                                       # [N, 1]
    n1 = normals.gather(1, k1.unsqueeze(-1).expand(-1, -1, 2))                               # [N, 1, 2]
    shift = (seen.gather(1, k1) + GN_COM_MARGIN).clamp_min(0)                                # [N, 1]
    rest = (seen - shift * (normals * n1).sum(-1)).scatter(1, k1, float("-inf"))
    k = torch.cat([k1, rest.argmax(-1, keepdim=True)], 1)                                    # [N, 2]
    held = seen.gather(1, k) > 0
    rows = normals.gather(1, k.unsqueeze(-1).expand(-1, -1, 2)) @ jac_com                    # [N, 2, dof]
    return rows, torch.where(held, at_com.gather(1, k), 0.0), held


def _balanced_step(q, r, jac, jac_com, com, lower, upper, col_mask, jac_sole, r_sole, region, coll=None, centre=False,
                   upright=None, heading=None, lean_home=(0.0, 0.0), scale=None, standing=None, model=None,
                   upright_last=False):
    """``(step, step3, step12)``, each ``[N, dof]``: one balance-first step of :func:`gn_project_balanced`, its
    levels 1-2 always and, with ``centre`` (which needs ``coll``, ``upright`` and ``heading``), the preference levels
    below them (the last one only given ``standing``); the step without the last two of those, and levels 1-2's alone.
    It runs on ``jac``, ``jac_com``, ``jac_sole`` and ``coll``'s Jacobian already masked by ``col_mask``. Every op is
    row-wise, so a row's step doesn't depend on which deps share the call.

    ``scale`` ``[dof]``, or ``[N, dof]`` with a row's own (float64; ``None``: ones), weighs the joints in every level's
    least squares: each Jacobian's columns are multiplied by it (a joint of weight ``w`` has scale ``1 / sqrt(w)``,
    :func:`~cutamp.optimization.objective.posture_cost.posture_scale`) and each level's step by it on the way back, so
    a level's minimum-norm step is the one of least ``sum w dq^2``. Level 1's rows stay in the scaled columns, where
    the levels below read them.

    ``region``, ``(normals [N, K, 2], bounds [N, K], centre [N, 2])``, is the convex region level 1 holds the CoM
    ``com`` ``[N, 2]`` in, the planes ``normal . p <= bound``, with ``com``, ``jac_com`` and ``centre`` in the planes'
    frame; ``lower`` and ``upper`` may be ``[N, dof]``. The normals must be unit length: only then are a plane's
    violations, and ``GN_COM_MARGIN``, distances. Every plane with a finite bound must be a side of the region (it
    touches the region along a segment of positive length), and a plane that is not one carries a ``+inf`` bound
    (:func:`~cutamp.optimization.objective.balance.support_region_sides`): level 1 holds a plane as an equality, and
    on a plane outside the region that drags the CoM out through a side. Level 1 holds two of its planes
    (:func:`_region_balance_rows`), and the levels below read the CoM about ``centre``, both axes alike, in metres.
    ``jac_sole`` and ``r_sole`` are the 12 sole rows
    (:func:`_sole_residual_and_jacobian`): level 1 closes them beside the
    held planes, and level 2 moves in their null space. ``coll`` is
    ``(c [N, 1], jac [N, 1, dof])``, the summed penetration
    (:func:`collision_penetration`) and its Jacobian: level 1 drives a row in collision to ``-GN_COLL_MARGIN``.
    A row out of collision has a zero gradient there, so its row stays off for the call's step: the next
    iteration catches a step that ends in contact.
    ``upright`` holds the base's pitch and roll columns (``None``, which needs ``standing`` ``None`` too: no level 3,
    so level 4 is the only preference) and ``heading`` ``[N]`` each row's stance heading: the
    preferences are a plan's, in the order of its rank: level 3 the side lean across that heading
    (:func:`_side_lean_row`, measured from ``lean_home``, home's base pitch and roll, the model's ``home_lean``) and
    level 4 the CoM toward the centre, below it. Level 5, below both, is the least human posture cost
    (:func:`_posture_step`): every free joint toward ``standing`` ``[N, dof]``, the standing posture on the row's
    stance (:func:`~cutamp.optimization.objective.posture_cost.standing_posture`), each by its weight, the offset
    measured as :func:`~cutamp.optimization.objective.posture_cost.posture_offset` does on ``model``. With
    ``upright_last`` level 5 is the trunk's bow and turn toward 0 instead (:func:`_upright_rows`), its damping held at
    ``GN_DAMPING``: a damping that grows with the residual divides the step by about 1 plus the squared angles, and left
    the T2's saved floor postures at a median bow of 117 degrees, against 91 with it held. On a model with people's
    deepest bow (``model.deepest_bow``) that form acts only on a row bowing deeper than it where levels 1-4 leave the
    row, and any other row takes the least human posture cost: the upright form counts the chest alone, and at a table
    pick it wound the T2's waist 100 degrees to straighten a 20 degree bow."""
    damping = (GN_DAMPING + (r * r).sum(-1)).view(-1, 1, 1)

    # Two active sets, re-solved three times: the region's planes the CoM is past
    # or that the step's linearization would push it past (held, below),
    # and joints at a limit that the step pushes further (columns frozen, as
    # in clamping-loop / SNS IK). Without the second, the final limit clamp
    # discards the CoM-correcting part of the step and the pose part walks
    # the CoM out. The rounds always run in full: a round whose sets didn't
    # change recomputes the same step, and stopping early needs a host read.
    # A joint the box-scaled step would carry past a limit is frozen too, and
    # the step is then scaled inside the limits: scaling alone stalls a level
    # whenever its step pushes a joint at a limit (on the blocks scene's pick confs
    # it left the CoM outside on 16 of 46 rows).
    # A plane is active where the CoM or the CoM a round's step would give (linear) is past it, and stays so for the
    # call: ``seen`` keeps each plane's largest violation over ``com`` and the earlier rounds' ``com_lin``. Level 1's
    # two rows drive their violation at ``com`` to ``-GN_COM_MARGIN``. The lower levels read the CoM and the planes
    # about ``centre``, so the centring's rows are ``jac_com`` unweighted toward ``centre``: a held plane's direction
    # is among level 1's rows, whose null space they move in.
    normals, bounds, centroid = region
    bounds = bounds - (normals * centroid.unsqueeze(-2)).sum(-1)
    com = com - centroid
    seen = at_com = _plane_violations(normals, bounds, com)
    if coll is not None:
        pen, jac_pen = coll
        in_contact = pen > 0
        coll_target = (-GN_COLL_MARGIN - pen) * in_contact
        jac_pen = jac_pen * in_contact.unsqueeze(-1)
    # The lean's limit, one more level-1 row where the call knows the stance's heading: held where the trunk leans
    # back past GN_LEAN_BACK or a round's step carries it there (linear), and driven GN_LEAN_MARGIN inside. Off, the
    # row is zero. The step tested is the one the row would take and the whole one, preferences included
    # (``steps``): held, the row clips a step at the limit, and every level still moves the other joints. Refusing a
    # preference step that crosses (``leaves``) is not enough: a T1 near reach that passes 10.5 degrees back on its
    # way upright had every preference step refused and stalled 8.8 degrees back. So the lean's row is
    # the one part of level 1's active set the preferences can change.
    limit_lean = heading is not None and model is not None
    if limit_lean:
        lean_row, lean = _forward_lean_row(q, torch.ones_like(q), heading, model)
        lean_row, lean = (lean_row * col_mask.unsqueeze(1)).to(jac.dtype), lean.to(jac.dtype).unsqueeze(-1)
        lean_held = lean < -GN_LEAN_BACK

        def lean_after(s):
            return lean + (lean_row @ s.unsqueeze(-1)).squeeze(-1)
    # The preference levels (with ``centre``) change none of levels 1-2's planes or frozen sets, so with the lean's
    # row off ``step12`` is bitwise the step levels 1-2 take without them: the CoM's pushes and the frozen joints are
    # all tested on levels 1-2's step. A preference's own step can still carry the CoM past a side, so a row takes
    # the levels above alone where it would (``leaves``, linear, as the pushes are tested), as the caller's contact
    # test does where the step would end in contact (:func:`gn_project_balanced`), and where the row is in contact:
    # there the collision row pushes the hand off its target to clear it, and a preference builds on a posture the
    # hand then has to leave. On a noisy self-contact conf the two alternated for a whole 10-iteration call, the
    # clearing step 18-23 mm off the hand target and level 2's step back into the contact, ending 7.5 mm off, where
    # without the lower levels it converged. Each lower level's own frozen set (``free3`` inside ``free``, ``free4``
    # inside ``free3``, ``free5`` inside ``free4``) is the joints its step pushes past a limit; freezing them in a
    # level above would let a lower level take a joint from it.
    def cols(x):
        """``x diag(scale)`` in ``x``'s dtype: a Jacobian onto the scaled columns, or a level's step in them back onto
        the joints'. Levels 1-2 scale in their inputs' float32 and the levels below in float64, each level's own
        precision. A ``scale`` of ``[N, dof]`` gives each row its own."""
        if scale is None:
            return x
        s = scale.to(x.dtype)
        return x * (s.unsqueeze(1) if s.dim() == 2 and x.dim() == 3 else s)

    def com_after(s):
        return com + (jac_com @ s.unsqueeze(-1)).squeeze(-1)

    def steps():
        """``(step, step3, step12, whole)`` of the round's levels: the step a row takes, the one without the last two
        preference levels, levels 1-2's alone, and every level's whether or not the row takes it."""
        step12 = _scaled_step(q, dq1, dq2, lower, upper)
        if not centre:
            return step12, step12, step12, step12
        step = _scaled_step(q, dq1, dq2, lower, upper, dq3)

        def leaves(s):
            """``[N, 1]`` bool: ``s`` carries the CoM past a bound, or the trunk back past its limit, that levels
            1-2's step leaves it inside (linear)."""
            past = _plane_violations(normals, bounds, com_after(s)) > 0
            past &= _plane_violations(normals, bounds, com_after(step12)) <= 0
            past = past.any(-1, keepdim=True)
            if limit_lean:
                past = past | ((lean_after(s) < -GN_LEAN_BACK) & (lean_after(step12) >= -GN_LEAN_BACK))
            return past

        skip = in_contact | leaves(step)
        step3 = torch.where(skip, step12, step)
        # The CoM's level and the posture's below it are the last ones, so the whole step is the one tested: a row
        # whose side lean alone would carry the CoM out still takes it together with the pull back, and a row whose
        # whole step would takes ``step3``. The posture's level has no contact test of its own: where the whole step
        # ends in contact, the caller's test takes ``step3`` too.
        step4 = _add_scaled(q, _add_scaled(q, step, dq4, lower, upper), dq5, lower, upper)
        skip = in_contact | leaves(step4)
        return torch.where(skip, step3, step4), step3, step12, step4

    f64 = torch.float64
    free = torch.ones_like(q)
    free3 = free4 = free5 = free
    for _ in range(3):
        fc = free.unsqueeze(1)
        row_coll = (None, None) if coll is None else (cols(jac_pen * fc), coll_target)
        if limit_lean:
            lean_j = cols(lean_row * fc) * lean_held.unsqueeze(-1)
            lean_t = (GN_LEAN_MARGIN - GN_LEAN_BACK - lean) * lean_held
            row_coll = (lean_j, lean_t) if coll is None else (torch.cat([row_coll[0], lean_j], 1),
                                                              torch.cat([row_coll[1], lean_t], 1))
        rows, v, held = _region_balance_rows(normals, bounds, seen, at_com, jac_com)
        dq1, dq2, ja = _prioritized_step(cols(rows * fc), v, held, -GN_COM_MARGIN, cols(jac * fc), r, damping,
                                         cols(jac_sole * fc), r_sole, *row_coll)
        dq1, dq2 = cols(dq1), cols(dq2)
        dq = dq1 + dq2
        com_lin = com + (jac_com @ dq.unsqueeze(-1)).squeeze(-1)
        if centre:
            # The plan's preferences: first its rank's two in order (plan_rank), then level 5's.
            # Level 3 is the side lean, aimed from levels 1-2's box-scaled step as level 4 aims from levels 1-3's in
            # the other order; level 4 is the CoM toward the centre from where levels 1-3 leave it (linear), in the
            # side lean's null space too.
            f3c, f4c = free3.unsqueeze(1), free4.unsqueeze(1)
            q12 = q + _scaled_step(q, dq1, dq2, lower, upper)
            if upright is None:  # level 4 alone (:func:`gn_project_balanced`'s ``com_goal``): no side lean above it
                dq3, lean4 = torch.zeros_like(dq), None
            else:
                lean3, aim3 = _side_lean_row(q12, upright, free3, heading, home=lean_home)
                dq3 = cols(_null_space_step(ja * f3c, cols((jac * f3c).to(f64)), cols(lean3), aim3)).to(jac.dtype)
                lean4 = cols(_side_lean_row(q12, upright, free4, heading, home=lean_home)[0])
            dq4 = cols(_centring_step(ja * f4c, cols((jac * f4c).to(f64)), cols((jac_com * f4c).to(f64)),
                                      com_lin + (jac_com @ dq3.unsqueeze(-1)).squeeze(-1), extra=lean4))
            dq4 = dq4.to(jac.dtype)
            # Level 5, the last preference, from where levels 1-4 leave the row, in the null space of the side lean and
            # the CoM rows too. Without ``standing``, no level 5. With ``upright_last`` the trunk's bow and turn toward
            # 0; otherwise the least human posture cost, every free joint toward the standing posture (its offset in
            # the scaled columns).
            dq5 = torch.zeros_like(dq4)
            if standing is not None:
                f5c = free5.unsqueeze(1)
                q4 = q + _scaled_step(q, dq1, dq2, lower, upper, dq3, dq4)
                above = torch.cat([_side_lean_row(q12, upright, free5, heading, home=lean_home)[0],
                                   (jac_com * f5c).to(f64)], 1)
                above5 = ja * f5c, cols((jac * f5c).to(f64))
                if upright_last:
                    rows5, aim5 = _upright_rows(q4, free5, heading, standing, model)
                    dq5 = _null_space_step(*above5, cols(rows5), aim5, extra=cols(above), damping=GN_DAMPING)
                if not upright_last or model.deepest_bow is not None:
                    aim = -posture_offset(q4, standing, model) * (free5 * col_mask)
                    if scale is not None:
                        aim = aim / scale
                    posture = _posture_step(*above5, aim, extra=cols(above))
                    # Upright only past people's deepest bow (``aim5``'s first entry is minus the row's bow): the
                    # upright form counts the chest's bow and turn alone, and on a shallower row it straightens the
                    # chest by winding the waist and the hips.
                    dq5 = torch.where(-aim5[:, :1] > model.deepest_bow, dq5, posture) if upright_last else posture
                dq5 = cols(dq5).to(jac.dtype)
        blocked = ((q >= upper - 1e-5) & (dq > 0)) | ((q <= lower + 1e-5) & (dq < 0))
        blocked |= _crossing_joints(q, dq1, dq2, lower, upper)
        blocked &= free.bool()
        seen = torch.maximum(seen, _plane_violations(normals, bounds, com_lin))
        if limit_lean:
            taken, _, _, whole = steps()
            lean_held = lean_held | (torch.minimum(lean_after(taken), lean_after(whole)) < -GN_LEAN_BACK)
        free = free * ~blocked
        if centre:
            free3 = free3 * free * ~_lower_level_blocked(q, (dq1, dq2), dq3, lower, upper)
            free4 = free4 * free3 * ~_lower_level_blocked(q, (dq1, dq2, dq3), dq4, lower, upper)
            free5 = free5 * free4 * ~_lower_level_blocked(q, (dq1, dq2, dq3, dq4), dq5, lower, upper)

    return steps()[:3]


#: The recordings :func:`_replayed_step` keeps, the least recently used dropped first. A plan uses about eight: the
#: grasp costing's, the start's and the refreshes' batch sizes, each with and without the preference levels.
STEP_GRAPHS = 16
_STEP_GRAPHS: OrderedDict = OrderedDict()  # key -> (the static inputs, the recording)


def _replayed_step(q, r, jac, jac_com, com, lower, upper, col_mask, jac_sole, r_sole, region, coll=None, centre=False,
                   upright=None, heading=None, lean_home=(0.0, 0.0), scale=None, standing=None, model=None,
                   upright_last=False):
    """:func:`_balanced_step`, replayed as a CUDA graph: the same operations, so the same steps to the bit. Eager, a
    step is about 2,000 small launches, 13 ms of an iteration's 18 at any batch size; replayed, an iteration takes 6
    ms at 128 rows and 12 at 600. The step is tensor maths on its arguments alone, no scene in it, so one recording
    serves every plan of the process with the same batch size, levels and robot: its inputs are copied into the
    recording's own buffers, and a first use costs four eager steps (about 0.06 s). A recording that fails ends the
    run (:class:`~cutamp.optimization.loop.cuda_graphs.CapturedGraph`); ``--no_cuda_graphs`` solves eagerly."""
    from cutamp.optimization.loop.cuda_graphs import CapturedGraph

    args = [q, r, jac, jac_com, com, lower, upper, col_mask, jac_sole, r_sole, *region, *(coll or (None, None)),
            heading, scale, standing]
    key = (tuple(None if t is None else (t.shape, t.dtype) for t in args), centre, upright, tuple(lean_home), model,
           upright_last and centre,  # without the preference levels the two forms of the last one are one step
           torch.backends.cuda.matmul.allow_tf32)  # a recording keeps the float32 products' kernels
    if key not in _STEP_GRAPHS:
        s = [None if t is None else t.detach().clone() for t in args]

        def body():
            return _balanced_step(*s[:10], tuple(s[10:13]), coll=None if s[13] is None else (s[13], s[14]),
                                  centre=centre, upright=upright, heading=s[15], lean_home=lean_home, scale=s[16],
                                  standing=s[17], model=model, upright_last=upright_last)

        _STEP_GRAPHS[key] = s, CapturedGraph("the IK's balanced step", body, body, ptrs=tuple)
        while len(_STEP_GRAPHS) > STEP_GRAPHS:
            _STEP_GRAPHS.popitem(last=False)[1][1].release()
    _STEP_GRAPHS.move_to_end(key)
    static, graph = _STEP_GRAPHS[key]
    for buffer, value in zip(static, args):
        if buffer is not None:
            buffer.copy_(value)
    graph.replay()
    return tuple(out.clone() for out in graph.outputs)  # the next replay rewrites the recording's own


def stance_sole_goals(stances: torch.Tensor) -> torch.Tensor:
    """``[..., 2, 4, 4]``: each sole of ``stances`` ``[..., 2, 3]`` (left then right, (x, y, yaw) in the world) as its
    planted sole frame, at height 0 with a pure yaw rotation: the convention of the feet requirement
    (:meth:`~cutamp.optimization.objective.cost_function.CostFunction.kinematic_costs`)."""
    from cutamp.utils.common import action_4dof_to_mat4x4

    x, y, yaw = stances.unbind(-1)
    return action_4dof_to_mat4x4(torch.stack((x, y, torch.zeros_like(x), yaw), dim=-1))


def gn_project_balanced(
    world,
    q_full: torch.Tensor,
    world_from_ee: torch.Tensor | None,
    arms: str | Sequence[str],
    stances: torch.Tensor,
    iters: int = GN_ITERS,
    movables: Optional[torch.Tensor] = None,
    collision: bool = True,
    sole_goals: torch.Tensor | None = None,
    balance: bool = True,
    position_only: bool = False,
    weights: torch.Tensor | None = None,
    upright_last: bool = False,
    preferences: bool = True,
    com_goal: torch.Tensor | None = None,
    *,
    heading: torch.Tensor,
) -> torch.Tensor:
    """Project ``q_full`` (``[N, dof]`` full-cspace joint positions, not modified) toward
    ``FK(q) == world_from_ee`` (``[N, 4, 4]`` target tool poses), balance first, on ``world.kinematics_jac``, each
    row on its own stance ``stances`` ``[N, 2, 3]`` (the left then the right sole as (x, y, yaw) in the world).
    Each posture is read and returned in the chart of ``heading`` ``[N]`` (``cutamp.stepping.chart``).
    Returns ``[N, dof]`` projected joint positions, clamped to the joint limits. Convergence is NOT guaranteed.

    Each step is a hierarchy (Kanoun et al. T-RO 2011; Escande et al. IJRR 2014), each level in whatever freedom the
    levels above it leave:

    1. Balance, feet, contact and lean. The CoM (world x, y) inside the row's functional stability region
       (:func:`~cutamp.optimization.objective.balance.functional_region_planes` at the row's present hip height,
       rebuilt at every iteration without gradient; its sides by
       :func:`~cutamp.optimization.objective.balance.support_region_sides`), ``GN_COM_MARGIN`` inside a side it
       holds; both soles on the stance (:func:`stance_sole_goals`), since the free base and leg columns would
       otherwise slide them; the robot out of collision with the static scene, with ``movables`` (``[N, M, 4]``
       world-frame object spheres per row, the objects where the rollout puts them at that conf; ``None``: none)
       and with itself (one row on :func:`collision_penetration`, active where it is positive and driven
       ``GN_COLL_MARGIN`` past contact), since Adam's collision costs never move a covered conf (``collision=False``
       drops the row); and the trunk leaning back no further than ``GN_LEAN_BACK`` along the stance heading (one
       row, held where the lean or the row's step, preferences included, would pass the limit, and driven
       ``GN_LEAN_MARGIN`` inside it: a step is clipped at the limit).
    2. Least squares on the pose residual (``position_only``: on its position alone, the hand's turn free).
    3. to 5. With the collision row on and ``preferences``, on every iteration but the last, a plan's preferences in
       the order of its rank (:func:`~cutamp.optimization.objective.plan_costs.plan_rank`): the side lean toward 0
       across the stance heading (the mean of the soles' yaws; :func:`_side_lean_row`, measured from home's trunk
       angle ``world.model.home_lean``, as the plan's is); the CoM toward the support's centre
       (:func:`_centring_step`), so a conf doesn't stay at the edge where level 1 stopped its CoM; and last the
       least human posture cost (:func:`_posture_step`), every free joint toward the standing posture on the row's
       stance, or, with ``upright_last``, the trunk's bow and turn toward 0 (:func:`_upright_rows`). The call serves
       these in place of Adam's small moves. A row in contact, or whose step would end in contact or (linearly) with
       the CoM past a side, or the trunk past its limit, that levels 1-2 left it inside, takes the levels above alone
       (an FK of each step's end, every iteration, tests the contact): the collision row is blind outside contact, so
       a preference would take a conf back into a contact the row had just cleared.

    ``com_goal`` ``[N, 2]`` (world x, y) gives the call one preference in place of those three, whatever
    ``preferences`` says: level 4 alone, the CoM toward that place rather than the support's centre, below balance and
    the hand as it always is, and under the same tests (the motion stage's pre and post postures keep the pick or
    place posture's CoM with it, :meth:`~cutamp.motion.step_preview.PredictedSteppedMotion.approach`).

    No lower level changes the active or frozen sets of the levels above it, and the last iteration's level 2 closes
    the hand's second-order drift from their last step. An unreachable target therefore returns the closest balanced
    pose, not an unbalanced exact one.

    Every level weighs the joints by the model's human posture weights
    (:func:`~cutamp.optimization.objective.posture_cost.posture_scale`), so its step is the one of least weighted norm
    and a reach is shared among the joints as people share it; ``weights`` ``[N, dof]`` gives each row its own (the
    weights' fit settles many weight sets in one call), the standing posture staying the model's.

    Steps are scaled into the ``GN_STEP_CLAMP`` box (level 1 first, then the largest fraction of each level below
    that fits), not clipped per joint, so they keep their direction, and inside the joint limits
    (:func:`~cutamp.stepping.stance.stance_joint_limits`, the base box from the row's own soles; crossing joints
    frozen, then each level scaled), so the final clamp cuts nothing that would move the soles. The damping grows
    with the squared residual (Levenberg-Marquardt), which keeps steps sane where the levels conflict. The call ends
    with the unweighted :func:`_sole_closing_step`, which closes the soles' second-order drift of a saturated last
    step without moving the hand. Together they hold the soles within 0.1 mm after each call on the blocks scene's
    pick confs, out-of-reach targets included. The CoM's and the penetration's Jacobians come from autograd through
    cuRobo's FK, so an iteration costs about three on the pose residual alone.

    ``arms`` holds one arm per IK dep (a bare ``str`` is one): rows are ``len(arms)`` equal dep-major blocks, block
    ``i`` on ``arms[i]``'s tool frame, with the other arm's columns frozen, so that hand rides with the trunk.

    For the step set's builder (``builders/step_set/step_set.py``), which solves stances alone: ``world_from_ee``
    ``None`` with ``arms`` ``()`` is no hand target (level 2 empty; only the base and leg columns move),
    ``sole_goals`` (``[N, 2, 4, 4]``) puts the soles on these frames instead of the stance's planted ones (its lifted
    sole), and ``balance=False`` drops the CoM rows (its sets without a balance test).
    """
    from cutamp.optimization.objective.balance import functional_region_planes, physical_support_centroid, support_region_sides
    from cutamp.robots.model import hip_height_percent
    from cutamp.stepping.stance import stance_heading, stance_joint_limits

    N = q_full.shape[0]
    arms = (arms,) if isinstance(arms, str) else tuple(arms)
    hand = world_from_ee is not None
    kin, frames, joint_names, q, lower, upper, col_mask, is_left = _setup(world, q_full, arms)
    sole_idx = tuple(list(kin.tool_frames).index(frame) for frame in world.model.sole_frames)
    upright = (joint_names.index("base_j_pitch"), joint_names.index("base_j_roll"))
    balanced_step = _replayed_step if getattr(world, "cuda_graphs", False) and q.is_cuda else _balanced_step
    chart = torch.as_tensor(heading, dtype=q.dtype, device=q.device).expand(N)  # each posture's chart heading
    with torch.no_grad():
        heading = stance_heading(stances[..., 2]) - chart  # the stance's heading as each posture's chart sees it
        goals = stance_sole_goals(stances) if sole_goals is None else sole_goals
        lower, upper = stance_joint_limits(stances, lower, upper, model=world.model, heading=chart)
        centroid = physical_support_centroid(stances, world.model.sole_box)
        hold = com_goal is not None
        if hold:  # the place level 4 pulls the CoM toward; the planes are read about it too
            centroid = com_goal.to(centroid)
        scale, standing = posture_scale(world.model, q.device), standing_posture(world.model, stances, heading=chart)
        if weights is not None:
            scale = weights.to(device=q.device, dtype=torch.float64).rsqrt()
        if not hand:
            r = torch.zeros(N, 6, device=q.device, dtype=q.dtype)
            jac = torch.zeros(N, 6, q.shape[1], device=q.device, dtype=q.dtype)
        if not balance:  # one plane with no bound: level 1 never holds a CoM row
            no_region = (torch.zeros(N, 1, 2, device=q.device, dtype=q.dtype),
                         torch.full((N, 1), float("inf"), device=q.device, dtype=q.dtype), centroid)

    def region_at(q_now):
        """The functional stability region of each row at its present hip height: its planes, with +inf on the
        ones that are not sides, and its centre."""
        if not balance:
            return no_region
        with torch.no_grad():
            normals, bounds = functional_region_planes(stances, world.model.sole_box,
                                                       hip_height_percent(world.model, q_now))
            return normals, support_region_sides(normals, bounds), centroid

    def in_contact_at(q_end):
        spheres = kin.compute_kinematics(world.joint_state(q_end, heading=chart, kin=kin)).robot_spheres
        return (collision_penetration(world, spheres, movables) > 0).unsqueeze(-1)

    for it in range(iters):
        q_g = q.detach().requires_grad_(True)
        with torch.enable_grad():
            state = kin.compute_kinematics(world.joint_state(q_g, heading=chart, kin=kin))
            com_g = state.robot_com[..., :2].reshape(N, 2)                      # world x, y: the region's frame
            # Clone: cuRobo's backward writes into a reused buffer, so without
            # it the next grad call overwrites the x row with the y row.
            jcx = torch.autograd.grad(com_g[:, 0].sum(), q_g, retain_graph=True)[0].clone()
            jcy = torch.autograd.grad(com_g[:, 1].sum(), q_g, retain_graph=collision)[0].clone()
            if collision:
                pen_g = collision_penetration(world, state.robot_spheres, movables)
                forces = torch.autograd.grad(pen_g.sum(), state.robot_spheres)[0]
                jpen = world.strip_heading(sphere_position_vjp(kin, forces), kin).reshape_as(q_g)
        with torch.no_grad():
            region = region_at(q)
            jac_com = torch.stack([jcx, jcy], dim=1) * col_mask.unsqueeze(1)    # [N, 2, dof]
            com = com_g.detach()
            if hand:
                r, jac = _pose_residual_and_jacobian(state, frames, world_from_ee, col_mask, is_left)
                if position_only:  # the hand's turn is free: its residual's rows 3 to 5 and their Jacobian are zero
                    r[:, 3:] = 0.0
                    jac[:, 3:] = 0.0
            r_sole, jac_sole = _sole_residual_and_jacobian(state, sole_idx, goals, col_mask)
            coll = (pen_g.detach().unsqueeze(-1), (jpen * col_mask).unsqueeze(1)) if collision else None
            # Levels 3 to 5 run beside the collision row, whose contact tests below them need, and not on the last
            # iteration: a lower level's second-order drift moves the hand (about 3 mm per 0.3 rad step on noisy
            # self-contact confs, measured on the centring level), which the next iteration's level 2 closes and the
            # last would leave.
            centre = collision and (preferences or hold) and it < iters - 1
            step, step3, step12 = balanced_step(q, r, jac, jac_com, com, lower, upper, col_mask, jac_sole, r_sole,
                                                region, coll=coll, centre=centre, upright=None if hold else upright,
                                                heading=heading, lean_home=world.model.home_lean, scale=scale,
                                                standing=None if hold else standing, model=world.model,
                                                upright_last=upright_last and not hold)
            if centre:
                # Levels 3 to 5 never take a row into contact: where levels 1-3's step ends in contact, levels 1-2's
                # alone, and where only the full step (levels 1-5) does, levels 1-3's. Each test is its own FK, read
                # before the next one reuses cuRobo's buffers.
                hit3 = in_contact_at((q + step3).clamp(lower, upper))
                hit = hit3 | in_contact_at((q + step).clamp(lower, upper))
                step = torch.where(hit, torch.where(hit3, step12, step3), step)
            q = (q + step).clamp(lower, upper)

    with torch.no_grad():
        state = kin.compute_kinematics(world.joint_state(q, heading=chart, kin=kin))
        q = (q + _sole_closing_step(state, frames if hand else None, sole_idx, goals, q, lower, upper, col_mask,
                                    is_left)).clamp(lower, upper)
    return q.detach()


#: The calls of ``GN_ITERS`` iterations after the staged start that settle a posture (:func:`settled_posture`): the
#: choice of the T2 human-reach what-if study (``refreshes=12``), not derived.
POSTURE_REFRESHES = 12


def between(start, target, fraction):
    """``[N, 4, 4]``: the pose ``fraction`` of the way from ``start`` to ``target``, the position along the straight
    line and the rotation about the one axis that takes ``start`` to ``target``."""
    turn = roma.rotmat_to_rotvec(start[:, :3, :3].mT @ target[:, :3, :3])
    pose = target.clone()
    pose[:, :3, 3] = torch.lerp(start[:, :3, 3], target[:, :3, 3], fraction)
    pose[:, :3, :3] = start[:, :3, :3] @ roma.rotvec_to_rotmat(turn * fraction)
    return pose


@torch.no_grad()
def gn_project_staged(world, q, target, arms, stances, iters, stages, movables=None, position_only=False,
                      weights=None, *, heading):
    """:func:`gn_project_balanced` from ``q`` toward ``target`` in ``stages`` calls of ``iters // stages`` iterations,
    the target of each a step further along the way from where the hand is (:func:`between`), the last on ``target``
    itself; one call of ``iters`` with ``stages`` 1, a refresh, the only one whose last preference is little trunk bow
    and turn (``upright_last``; past people's deepest bow only, on a model that has it): in the lead too, it folded T2
    standing floor picks backward. A hand far from its
    target is led there in stages: aimed straight at a target half a metre away, the projection stalled with the hand
    12 to 45 cm short on a third of a stepped plan's starting postures. Returns ``[N, dof]`` in ``q``'s dtype."""
    from cutamp.optimization.objective.balance import hand_poses

    start, new = hand_poses(world, q, arms, heading=heading).to(target) if stages > 1 else None, q
    for stage in range(1, stages + 1):
        goal = target if stage == stages else between(start, target, stage / stages)
        new = gn_project_balanced(world, new, goal, arms, stances=stances, iters=iters // stages, movables=movables,
                                  position_only=position_only, weights=weights, upright_last=stages == 1,
                                  heading=heading).to(q)
    return new


@torch.no_grad()
def settled_posture(world, q, target, arms, stances, movables=None, position_only=False, weights=None, *,
                    heading):
    """The posture the planner settles on for ``target`` from ``q``: the plan's staged start
    (:func:`gn_project_staged`, ``GN_START_ITERS`` in ``GN_START_STAGES`` stages), then ``POSTURE_REFRESHES`` refreshes
    of ``GN_ITERS``, as the Adam loop's take it further; the arguments are :func:`gn_project_balanced`'s."""
    q = gn_project_staged(world, q, target, arms, stances, GN_START_ITERS, GN_START_STAGES, movables=movables,
                          position_only=position_only, weights=weights, heading=heading)
    for _ in range(POSTURE_REFRESHES):
        q = gn_project_staged(world, q, target, arms, stances, GN_ITERS, 1, movables=movables,
                              position_only=position_only, weights=weights, heading=heading)
    return q
