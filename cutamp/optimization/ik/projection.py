"""Balance-first hierarchical Gauss-Newton IK that takes postures to hand targets with both soles on a stance."""

import math
from collections import OrderedDict
from functools import lru_cache
from typing import Optional, Sequence, Tuple

import roma
import torch


from cutamp._curobo_internals import sphere_position_vjp
from cutamp.optimization.objective.balance import plane_violations
from cutamp.optimization.objective.plan_costs import side_lean_at, trunk_up
from cutamp.optimization.objective.posture_cost import posture_offset, posture_scale, standing_posture

# ponytail: a fixed schedule for mm-scale drift, to revisit if refreshes leave many rows unconverged.
GN_ITERS = 3
#: The iterations of a plan's starting projection.
GN_START_ITERS = 40
#: The stages the starting projection leads each hand to its target in.
GN_START_STAGES = 8
# Levenberg damping on J J^T.
GN_DAMPING = 1e-4
# The largest joint move of one iteration, in radians or metres on the base's translation.
GN_STEP_CLAMP = 0.15
# How far inside a held side of its balance region the CoM is driven, in metres.
GN_COM_MARGIN = 0.005
# How far past contact a posture in collision is driven, in metres.
GN_COLL_MARGIN = 0.005
#: The furthest the trunk may lean back, in radians.
GN_LEAN_BACK = math.radians(10)
# How far inside GN_LEAN_BACK a trunk past it is driven, in radians.
GN_LEAN_MARGIN = 0.005


@lru_cache(maxsize=None)
def _self_pairs(kin):
    """Return the sphere pairs cuRobo's self-collision kernel checks on ``kin`` where both spheres are real, and each
    sphere's padding."""
    cfg = kin.get_self_collision_config()
    pad = cfg.sphere_padding
    radius = kin.robot_spheres[:, 3].to(pad.device) + pad
    pairs = cfg.collision_pairs.long()
    pairs = pairs[(radius[pairs] >= 0).all(-1)]
    return pairs[:, 0].contiguous(), pairs[:, 1].contiguous(), pad


def self_sphere_overlaps(kin, spheres):
    """Return each active self-collision pair's sphere overlap in metres, negative where the spheres are apart."""
    i, j, pad = _self_pairs(kin)
    centers, radii = spheres[..., :3], spheres[..., 3] + pad
    return radii[..., i] + radii[..., j] - (centers[..., i, :] - centers[..., j, :]).norm(dim=-1)


def collision_penetration(world, spheres: torch.Tensor, movables: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Return each posture's summed penetration depth in metres of the robot ``spheres`` with the scene, the
    ``movables`` and itself."""
    spheres = spheres.reshape(spheres.shape[0], -1, 4)
    pen = world.collision_fn(spheres.unsqueeze(1).contiguous()).reshape(-1)
    if movables is not None:
        from cutamp.utils.collision import sphere_to_sphere_overlap
        pen = pen + sphere_to_sphere_overlap(spheres, movables)
    return pen + self_sphere_overlaps(world.kinematics, spheres).relu().sum(-1)


@lru_cache(maxsize=None)
def _row_layout(model, arms: tuple[str, ...], n: int, dof: int, device, dtype):
    """Return the columns GN may move and whether each row's tool frame is the left one, for ``n`` rows in equal
    blocks over ``arms``."""
    if not arms:
        col_mask = torch.zeros(n, dof, dtype=dtype)
        col_mask[:, model.base] = col_mask[:, model.legs] = 1.0
        return col_mask.to(device), torch.zeros(n, dtype=torch.bool, device=device)
    if n % len(arms) or not set(arms) <= {"left", "right"}:
        raise ValueError(f"{n} rows over arms {arms}: need equal dep blocks, each 'left' or 'right'")
    col_mask = torch.ones(len(arms), dof, dtype=dtype)
    for i, arm in enumerate(arms):
        col_mask[i, model.other_arm(arm)] = 0.0
    is_left = torch.tensor([arm == "left" for arm in arms])
    return (
        col_mask.repeat_interleave(n // len(arms), dim=0).to(device),
        is_left.repeat_interleave(n // len(arms)).to(device),
    )


def sole_indices(kin, model) -> Tuple[int, int]:
    """The indices of ``model``'s soles among ``kin``'s tool frames."""
    tools = list(kin.tool_frames)
    return tuple(tools.index(frame) for frame in model.sole_frames)


def _tool_indices(world, kin):
    """Return both tool frames with their Jacobian indices, and the soles' indices among ``kin``'s tool frames."""
    tools = list(kin.tool_frames)
    frames = tuple((frame, tools.index(frame))
                   for frame in (world.tool_frame_for_arm("left"), world.tool_frame_for_arm("right")))
    return frames, sole_indices(kin, world.model)


def _setup(world, q_full: torch.Tensor, arms: tuple[str, ...]):
    """Return the kinematics, the tool and sole indices, a copy of ``q_full``, the joint limits and the row layout."""
    kin = world.kinematics_jac
    frames, sole_idx = _tool_indices(world, kin)
    q = q_full.detach().clone()

    lower, upper = world.joint_limits.to(q.device, q.dtype)
    col_mask, is_left = _row_layout(world.model, arms, q.shape[0], q.shape[1], q.device, q.dtype)
    return kin, frames, sole_idx, q, lower, upper, col_mask, is_left


def _rotmat_to_rotvec(R: torch.Tensor) -> torch.Tensor:
    """Return ``roma.rotmat_to_rotvec`` of ``R`` bit for bit, without its host syncs."""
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
        angle / torch.sin(half_angle),  # 0/0 at angle 0, where the series is used instead
    )
    return (scale[:, None] * quat[:, :3]).reshape(R.shape[:-2] + (3,))


def _row_tool_pose(state, left: str, right: str, is_left):
    """Return each row's own arm's tool position and wxyz quaternion, from ``left`` where ``is_left`` and else
    ``right``."""
    N = is_left.shape[0]
    pose_l = state.tool_poses.get_link_pose(left)
    pose_r = state.tool_poses.get_link_pose(right)
    row = is_left.view(N, 1)
    return (
        torch.where(row, pose_l.position.reshape(N, 3), pose_r.position.reshape(N, 3)),
        torch.where(row, pose_l.quaternion.reshape(N, 4), pose_r.quaternion.reshape(N, 4)),
    )


def _pose_residual(pos, quat, goal):
    """Return the world-frame residual ``[Δpos; rotvec(R* R^T)]`` of the tool poses ``pos``, ``quat`` against
    ``goal``."""
    # cuRobo's wxyz quaternions rolled to roma's xyzw.
    rot = roma.unitquat_to_rotmat(quat.roll(-1, dims=-1))
    r_pos = goal[..., :3, 3] - pos
    r_rot = _rotmat_to_rotvec(goal[..., :3, :3] @ rot.transpose(-1, -2))
    return torch.cat([r_pos, r_rot], dim=-1)


def _pose_residual_and_jacobian(state, frames, world_from_ee, col_mask, is_left):
    """Return the world-frame pose residual ``[N, 6]`` and column-masked tool Jacobian ``[N, 6, dof]`` of each row's
    arm."""
    (left, _), (right, _) = frames
    pos, quat = _row_tool_pose(state, left, right, is_left)
    return _pose_residual(pos, quat, world_from_ee), _row_tool_jacobian(state, frames, col_mask, is_left)


def _model_columns(jacs, col_mask):
    """Return the tool Jacobians ``jacs`` without the heading joint's column, where the kinematics have one."""
    return jacs if jacs.shape[-1] == col_mask.shape[-1] else jacs[..., 1:]


def _row_tool_jacobian(state, frames, col_mask, is_left):
    """Return each row's own arm's column-masked world-frame tool Jacobian ``[N, 6, dof]``, linear rows first."""
    (_, left_idx), (_, right_idx) = frames
    jacs = _model_columns(state.tool_jacobians[:, 0], col_mask)
    jac = torch.where(is_left.view(-1, 1, 1), jacs[:, left_idx], jacs[:, right_idx])
    return jac * col_mask.unsqueeze(1)


def _sole_residual_and_jacobian(state, sole_idx: Tuple[int, int], goals: torch.Tensor, col_mask: torch.Tensor):
    """Return both soles' world-frame residual ``[N, 12]`` against ``goals`` and its column-masked Jacobian."""
    N = col_mask.shape[0]
    poses = state.tool_poses
    pos = torch.stack([poses.position[:, 0, i] for i in sole_idx], dim=1)        # [N, 2, 3]
    quat = torch.stack([poses.quaternion[:, 0, i] for i in sole_idx], dim=1)     # [N, 2, 4], wxyz
    jacs = _model_columns(state.tool_jacobians[:, 0], col_mask)
    jac = torch.stack([jacs[:, i] for i in sole_idx], dim=1).reshape(N, 12, -1)
    return _pose_residual(pos, quat, goals).reshape(N, 12), jac * col_mask.unsqueeze(1)


def _damped_pinv(a, eps):
    """``[B, n, k]``: the damped pseudo-inverse ``a^T (a a^T + eps I)^-1`` of rows ``a`` ``[B, k, n]``."""
    return a.mT @ torch.linalg.inv_ex(a @ a.mT + eps * torch.eye(a.shape[-2], device=a.device, dtype=a.dtype))[0]


def _prioritized_step(jac_com, com, active, com_target, jac, r, damping, jac_sole, r_sole, jac_coll=None,
                      r_coll=None):
    """Return level 1's step on the CoM, sole, collision and lean rows, level 2's step on the hand pose in level 1's
    null space, and level 1's float64 rows."""
    dtype = jac.dtype
    a = active.to(dtype)
    ja = jac_com * a.unsqueeze(-1)                                  # [B, 2, dof]
    t1 = (com_target - com) * a
    extra = [(j, t) for j, t in ((jac_sole, r_sole), (jac_coll, r_coll)) if j is not None]
    f64 = torch.float64
    ja = torch.cat([ja, *(j for j, _ in extra)], dim=1).to(f64)      # [B, 14-16, dof]
    t1 = torch.cat([t1, *(t for _, t in extra)], dim=1).to(f64)
    jac, r, damping = jac.to(f64), r.to(f64), damping.to(f64)
    ja_pinv = _damped_pinv(ja, 1e-6)                                # [B, dof, 14-16]
    dq1 = (ja_pinv @ t1.unsqueeze(-1)).squeeze(-1)
    eye_dof = torch.eye(jac.shape[-1], device=jac.device, dtype=jac.dtype)
    jn = jac @ (eye_dof - ja_pinv @ ja)                             # [B, 6, dof]
    eye6 = torch.eye(6, device=jac.device, dtype=jac.dtype)
    rhs = r - (jac @ dq1.unsqueeze(-1)).squeeze(-1)
    y = torch.linalg.solve_ex(jn @ jn.transpose(-1, -2) + damping * eye6, rhs.unsqueeze(-1))[0]
    dq2 = (jn.transpose(-1, -2) @ y).squeeze(-1)
    return dq1.to(dtype), dq2.to(dtype), ja


def _null_space_off(ja, jac, extra=None):
    """Return a function that projects rows into the float64 null space of level 1's rows ``ja``, the hand rows ``jac``
    and, if given, ``extra``."""
    f64, eps = torch.float64, 1e-9

    def eye(n):
        return torch.eye(n, device=jac.device, dtype=f64)

    ja, jac = ja.to(f64), jac.to(f64)
    ja_pinv = _damped_pinv(ja, eps)                                                 # [B, dof, k]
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
    """Return the float64 damped least-squares step of ``rows`` toward ``target`` in the null space of ``ja``, ``jac``
    and, if given, ``extra``."""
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


def _posture_step(ja, jac, target, extra):
    """Return level 5's least-posture-cost step toward ``target``, projected off level 1, the hand and ``extra``."""
    t = target.to(torch.float64)
    d = GN_DAMPING + (t * t).sum(-1, keepdim=True)
    return _null_space_off(ja, jac, extra)(t.unsqueeze(1)).squeeze(1) / (1 + d)


def _centring_step(ja, jac, jac_com, com_lin, extra):
    """Return the step of the CoM toward the support's centre in the null space of level 1, the hand and, if given,
    ``extra``."""
    f64 = torch.float64
    return _null_space_step(ja, jac, jac_com.to(f64), -com_lin.to(f64), extra=extra).to(jac_com.dtype)


def _side_lean_row(q, free, heading, model):
    """Return the side lean's float64 row in the base's pitch and roll at ``q``, and minus the lean as its target."""
    f64 = torch.float64
    pitch, roll = (model.base_index(axis) for axis in ("pitch", "roll"))
    p, r, h = q[:, pitch].to(f64), q[:, roll].to(f64), heading.to(f64)
    rows = torch.zeros(free.shape[0], 1, free.shape[1], device=free.device, dtype=f64)
    rows[:, 0, pitch] = -h.sin() * r.cos() * p.cos() * free[:, pitch].to(f64)
    rows[:, 0, roll] = (h.sin() * r.sin() * p.sin() - h.cos() * r.cos()) * free[:, roll].to(f64)
    return rows, -side_lean_at(p, r, h, model).unsqueeze(-1)


def _upright_rows(q, free, heading, standing, model):
    """Return the float64 rows and targets that turn the trunk's forward bow and its yaw from ``standing`` toward 0."""
    yaw = model.base_index("yaw")
    bow, lean = _forward_lean_row(q, free, heading, model)
    turn = torch.zeros_like(bow)
    turn[:, 0, yaw] = free[:, yaw].to(turn)
    return torch.cat([bow, turn], 1), -torch.stack([lean, posture_offset(q, standing, model)[:, yaw]], -1)


def _forward_lean_row(q, free, heading, model):
    """Return the float64 row of the trunk's forward lean in the base's pitch and roll at ``q``, and that lean."""
    f64 = torch.float64
    pitch, roll = (model.base_index(axis) for axis in ("pitch", "roll"))
    p, r, h = q[:, pitch].to(f64), q[:, roll].to(f64), heading.to(f64)
    a, z = trunk_up(p, r, h)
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
    """Largest ``f`` in [0, 1] with ``lower <= pos + f * extra <= upper`` on every joint that ``extra`` moves."""
    room = torch.where(extra > 0, upper - pos, pos - lower).clamp_min(0.0)
    frac = torch.where(extra == 0, 1.0, room / extra.abs().clamp_min(1e-12))
    return frac.amin(-1, keepdim=True).clamp(0.0, 1.0)


def _add_scaled(q, step, dq, lower, upper):
    """``step`` plus the largest fraction of ``dq`` that keeps it in the ``GN_STEP_CLAMP`` box and every joint of
    ``q + step`` inside [``lower``, ``upper``]."""
    f = torch.minimum(_fraction_that_fits(step, dq), _fraction_in_limits(q + step, dq, lower, upper))
    return step + f * dq


def _scaled_step(q, dq1, dq2, lower, upper, *below):
    """Return levels 1-2's step and those of the levels ``below``, each in priority order the largest fraction that
    fits the ``GN_STEP_CLAMP`` box and the joint limits."""
    f1 = torch.minimum(_fraction_that_fits(torch.zeros_like(dq1), dq1), _fraction_in_limits(q, dq1, lower, upper))
    step = f1 * dq1
    for dq in (dq2, *below):
        step = _add_scaled(q, step, dq, lower, upper)
    return step


def _crossing_joints(q, dq1, dq2, lower, upper):
    """Return the joints that levels 1-2's box-scaled step would carry past a limit."""
    s1 = _fraction_that_fits(torch.zeros_like(dq1), dq1) * dq1
    s2 = _fraction_that_fits(s1, dq2) * dq2
    p1, p2 = q + s1, q + s1 + s2
    return ((p1 > upper) & (s1 > 0)) | ((p1 < lower) & (s1 < 0)) | ((p2 > upper) & (s2 > 0)) | ((p2 < lower) & (s2 < 0))


def _lower_level_blocked(q, above, dq, lower, upper):
    """Return the joints that a lower level's step ``dq`` pushes outward at or past a limit, after the box-scaled steps
    of the levels ``above``."""
    s = _fraction_that_fits(torch.zeros_like(above[0]), above[0]) * above[0]
    for d in above[1:]:
        s = s + _fraction_that_fits(s, d) * d
    p = q + s
    p_new = p + _fraction_that_fits(s, dq) * dq
    up = ((p >= upper - 1e-5) | (p_new > upper)) & (dq > 0)
    return up | (((p <= lower + 1e-5) | (p_new < lower)) & (dq < 0))


def _sole_closing_step(state, frames, sole_idx, goals, q, lower, upper, col_mask, is_left):
    """Return the call's final step, which closes the sole rows at level 1 and holds the hand at level 2, inside the
    box and the joint limits."""
    f64 = torch.float64
    r_sole, jac_sole = _sole_residual_and_jacobian(state, sole_idx, goals, col_mask)
    a0 = jac_sole.to(f64)
    h0 = (_row_tool_jacobian(state, frames, col_mask, is_left).to(f64) if frames is not None
          else torch.zeros(a0.shape[0], 6, a0.shape[-1], device=q.device, dtype=f64))
    t1 = r_sole.to(f64).unsqueeze(-1)
    eye6 = GN_DAMPING * torch.eye(6, device=q.device, dtype=f64)
    free = col_mask * ((q < upper - 1e-5) & (q > lower + 1e-5))
    for _ in range(2):
        fc = free.to(f64).unsqueeze(1)
        a, h = a0 * fc, h0 * fc
        a_pinv = _damped_pinv(a, 1e-6)                                    # [N, dof, 12]
        dq1 = a_pinv @ t1
        jn = h - (h @ a_pinv) @ a                                         # [N, 6, dof]
        dq2 = jn.mT @ torch.linalg.solve_ex(jn @ jn.mT + eye6, -(h @ dq1))[0]
        dq1, dq2 = dq1.squeeze(-1).to(q.dtype), dq2.squeeze(-1).to(q.dtype)
        free = free * ~_crossing_joints(q, dq1, dq2, lower, upper)
    return _scaled_step(q, dq1, dq2, lower, upper)


def _region_balance_rows(normals, bounds, seen, at_com, jac_com):
    """Return level 1's two balance rows on the region's two most violated planes, their violations at the CoM and
    whether each is held."""
    k1 = seen.argmax(-1, keepdim=True)                                                       # [N, 1]
    n1 = normals.gather(1, k1.unsqueeze(-1).expand(-1, -1, 2))                               # [N, 1, 2]
    shift = (seen.gather(1, k1) + GN_COM_MARGIN).clamp_min(0)                                # [N, 1]
    rest = (seen - shift * (normals * n1).sum(-1)).scatter(1, k1, float("-inf"))
    k = torch.cat([k1, rest.argmax(-1, keepdim=True)], 1)                                    # [N, 2]
    held = seen.gather(1, k) > 0
    rows = normals.gather(1, k.unsqueeze(-1).expand(-1, -1, 2)) @ jac_com                    # [N, 2, dof]
    return rows, torch.where(held, at_com.gather(1, k), 0.0), held


def _balanced_step(q, r, jac, jac_com, com, lower, upper, col_mask, jac_sole, r_sole, region, coll=None, centre=False,
                   *, heading, scale, standing, model, upright_last=False):
    """Return one balance-first step of :func:`gn_project_balanced`, that step without its last two preference levels,
    and levels 1-2's step alone."""
    damping = (GN_DAMPING + (r * r).sum(-1)).view(-1, 1, 1)

    # The region's planes and the CoM, both about the region's centre.
    normals, bounds, centroid = region
    bounds = bounds - (normals * centroid.unsqueeze(-2)).sum(-1)
    com = com - centroid
    # Each plane's largest violation so far, and its violation at the CoM.
    seen = at_com = plane_violations(normals, bounds, com)
    if coll is not None:
        pen, jac_pen = coll
        in_contact = pen > 0
        coll_target = (-GN_COLL_MARGIN - pen) * in_contact
        jac_pen = jac_pen * in_contact.unsqueeze(-1)
    # The lean-back limit's level-1 row, held where the trunk is or would step past ``GN_LEAN_BACK``.
    lean_row, lean = _forward_lean_row(q, torch.ones_like(q), heading, model)
    lean_row, lean = (lean_row * col_mask.unsqueeze(1)).to(jac.dtype), lean.to(jac.dtype).unsqueeze(-1)
    lean_held = lean < -GN_LEAN_BACK

    def lean_after(s):
        return lean + (lean_row @ s.unsqueeze(-1)).squeeze(-1)

    def cols(x):
        """Return ``x`` with its joint axis multiplied by ``scale``, in ``x``'s dtype."""
        s = scale.to(x.dtype)
        return x * (s.unsqueeze(1) if s.dim() == 2 and x.dim() == 3 else s)

    def com_after(s):
        return com + (jac_com @ s.unsqueeze(-1)).squeeze(-1)

    def steps():
        """Return the step a row takes, that step without the last two preference levels, levels 1-2's step and every
        level's step."""
        step12 = _scaled_step(q, dq1, dq2, lower, upper)
        if not centre:
            return step12, step12, step12, step12
        step = _scaled_step(q, dq1, dq2, lower, upper, dq3)

        def leaves(s):
            """Return whether ``s`` carries the CoM past a plane, or the trunk past its lean limit, where levels 1-2's
            step does not."""
            past = plane_violations(normals, bounds, com_after(s)) > 0
            past &= plane_violations(normals, bounds, com_after(step12)) <= 0
            past = past.any(-1, keepdim=True)
            return past | ((lean_after(s) < -GN_LEAN_BACK) & (lean_after(step12) >= -GN_LEAN_BACK))

        skip = in_contact | leaves(step)
        step3 = torch.where(skip, step12, step)
        step4 = _add_scaled(q, _add_scaled(q, step, dq4, lower, upper), dq5, lower, upper)
        skip = in_contact | leaves(step4)
        return torch.where(skip, step3, step4), step3, step12, step4

    f64 = torch.float64
    # The joints levels 1-2, 3, 4 and 5 may move.
    free = torch.ones_like(q)
    free3 = free4 = free5 = free
    # Three rounds that grow the held planes, the lean row and the frozen joints.
    for _ in range(3):
        fc = free.unsqueeze(1)
        lean_j = cols(lean_row * fc) * lean_held.unsqueeze(-1)
        lean_t = (GN_LEAN_MARGIN - GN_LEAN_BACK - lean) * lean_held
        row_coll = (lean_j, lean_t) if coll is None else (torch.cat([cols(jac_pen * fc), lean_j], 1),
                                                          torch.cat([coll_target, lean_t], 1))
        rows, v, held = _region_balance_rows(normals, bounds, seen, at_com, jac_com)
        dq1, dq2, ja = _prioritized_step(cols(rows * fc), v, held, -GN_COM_MARGIN, cols(jac * fc), r, damping,
                                         cols(jac_sole * fc), r_sole, *row_coll)
        dq1, dq2 = cols(dq1), cols(dq2)
        dq = dq1 + dq2
        com_lin = com + (jac_com @ dq.unsqueeze(-1)).squeeze(-1)
        if centre:
            # Level 3 is the side lean and level 4 the CoM toward the centre.
            f3c, f4c = free3.unsqueeze(1), free4.unsqueeze(1)
            q12 = q + _scaled_step(q, dq1, dq2, lower, upper)
            if standing is None:  # Level 4 alone, toward ``com_goal``.
                dq3, lean4 = torch.zeros_like(dq), None
            else:
                lean3, aim3 = _side_lean_row(q12, free3, heading, model)
                dq3 = cols(_null_space_step(ja * f3c, cols((jac * f3c).to(f64)), cols(lean3), aim3)).to(jac.dtype)
                lean4 = cols(_side_lean_row(q12, free4, heading, model)[0])
            dq4 = cols(_centring_step(ja * f4c, cols((jac * f4c).to(f64)), cols((jac_com * f4c).to(f64)),
                                      com_lin + (jac_com @ dq3.unsqueeze(-1)).squeeze(-1), extra=lean4))
            dq4 = dq4.to(jac.dtype)
            # Level 5 is the trunk's bow and turn with ``upright_last``, else the least human posture cost.
            dq5 = torch.zeros_like(dq4)
            if standing is not None:
                f5c = free5.unsqueeze(1)
                q4 = q + _scaled_step(q, dq1, dq2, lower, upper, dq3, dq4)
                above = torch.cat([_side_lean_row(q12, free5, heading, model)[0], (jac_com * f5c).to(f64)], 1)
                above5 = ja * f5c, cols((jac * f5c).to(f64))
                if upright_last:
                    rows5, aim5 = _upright_rows(q4, free5, heading, standing, model)
                    dq5 = _null_space_step(*above5, cols(rows5), aim5, extra=cols(above), damping=GN_DAMPING)
                aim = -posture_offset(q4, standing, model) * (free5 * col_mask) / scale
                posture = _posture_step(*above5, aim, extra=cols(above))
                # The upright form only on rows that bow deeper than ``model.deepest_bow``.
                dq5 = torch.where(-aim5[:, :1] > model.deepest_bow, dq5, posture) if upright_last else posture
                dq5 = cols(dq5).to(jac.dtype)
        blocked = ((q >= upper - 1e-5) & (dq > 0)) | ((q <= lower + 1e-5) & (dq < 0))
        blocked |= _crossing_joints(q, dq1, dq2, lower, upper)
        blocked &= free.bool()
        seen = torch.maximum(seen, plane_violations(normals, bounds, com_lin))
        taken, _, _, whole = steps()
        lean_held = lean_held | (torch.minimum(lean_after(taken), lean_after(whole)) < -GN_LEAN_BACK)
        free = free * ~blocked
        if centre:
            free3 = free3 * free * ~_lower_level_blocked(q, (dq1, dq2), dq3, lower, upper)
            free4 = free4 * free3 * ~_lower_level_blocked(q, (dq1, dq2, dq3), dq4, lower, upper)
            free5 = free5 * free4 * ~_lower_level_blocked(q, (dq1, dq2, dq3, dq4), dq5, lower, upper)

    return steps()[:3]


#: The most recordings :func:`_replayed_step` keeps, the least recently used dropped first.
STEP_GRAPHS = 16
_STEP_GRAPHS: OrderedDict = OrderedDict()  # key -> (the static inputs, the recording)


def _replayed_step(q, r, jac, jac_com, com, lower, upper, col_mask, jac_sole, r_sole, region, coll=None, centre=False,
                   *, heading, scale, standing, model, upright_last=False):
    """Return :func:`_balanced_step`'s result by replaying a CUDA graph recorded once per input shape, levels and
    robot."""
    from cutamp.optimization.loop.cuda_graphs import CapturedGraph

    args = [q, r, jac, jac_com, com, lower, upper, col_mask, jac_sole, r_sole, *region, *(coll or (None, None)),
            heading, scale, standing]
    key = (tuple(None if t is None else (t.shape, t.dtype) for t in args), centre, model,
           upright_last and centre,  # The upright form only differs with the preference levels.
           torch.backends.cuda.matmul.allow_tf32)  # A recording keeps its float32 matmul kernels.
    if key not in _STEP_GRAPHS:
        s = [None if t is None else t.detach().clone() for t in args]

        def body():
            return _balanced_step(*s[:10], tuple(s[10:13]), coll=None if s[13] is None else (s[13], s[14]),
                                  centre=centre, heading=s[15], scale=s[16], standing=s[17], model=model,
                                  upright_last=upright_last)

        _STEP_GRAPHS[key] = s, CapturedGraph("the IK's balanced step", body, body, ptrs=tuple)
        while len(_STEP_GRAPHS) > STEP_GRAPHS:
            _STEP_GRAPHS.popitem(last=False)[1][1].release()
    _STEP_GRAPHS.move_to_end(key)
    static, graph = _STEP_GRAPHS[key]
    for buffer, value in zip(static, args):
        if buffer is not None:
            buffer.copy_(value)
    graph.replay()
    return tuple(out.clone() for out in graph.outputs)  # The next replay overwrites the outputs.


def com_and_jacobian(state, q: torch.Tensor, n: int, retain_graph: bool = False):
    """Return the CoM's world x, y in the FK ``state`` of the postures ``q`` and its Jacobian by autograd."""
    com = state.robot_com[..., :2].reshape(n, 2)
    # Clone, since cuRobo's backward reuses its gradient buffer.
    jx = torch.autograd.grad(com[:, 0].sum(), q, retain_graph=True)[0].clone()
    jy = torch.autograd.grad(com[:, 1].sum(), q, retain_graph=retain_graph)[0].clone()
    return com, torch.stack([jx, jy], dim=1)


def stance_sole_goals(stances: torch.Tensor) -> torch.Tensor:
    """Return each sole of ``stances`` as its planted frame, at height 0 with a pure yaw rotation."""
    from cutamp.utils.common import action_4dof_to_mat4x4

    x, y, yaw = stances.unbind(-1)
    return action_4dof_to_mat4x4(torch.stack((x, y, torch.zeros_like(x), yaw), dim=-1))


def stance_sole_errors(soles: torch.Tensor, stances: torch.Tensor):
    """Return the position and rotation errors of ``soles`` against their planted frames on ``stances``."""
    from cutamp.utils.common import curobo_pose_error

    return curobo_pose_error(soles, stance_sole_goals(stances))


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
    com_goal: torch.Tensor | None = None,
    *,
    heading: torch.Tensor,
) -> torch.Tensor:
    """Return ``q_full`` projected toward the hand targets ``world_from_ee`` by balance-first hierarchical Gauss-Newton,
    each row on its stance and inside the joint limits."""
    from cutamp.optimization.objective.balance import functional_region_planes, physical_support_centroid, support_region_sides
    from cutamp.robots.model import hip_height_percent
    from cutamp.stepping.stance import stance_heading, stance_joint_limits

    N = q_full.shape[0]
    arms = (arms,) if isinstance(arms, str) else tuple(arms)
    hand = world_from_ee is not None
    kin, frames, sole_idx, q, lower, upper, col_mask, is_left = _setup(world, q_full, arms)
    balanced_step = _replayed_step if getattr(world, "cuda_graphs", False) and q.is_cuda else _balanced_step
    chart = torch.as_tensor(heading, dtype=q.dtype, device=q.device).expand(N)  # each posture's chart heading
    with torch.no_grad():
        heading = stance_heading(stances[..., 2]) - chart  # the stance's heading as each posture's chart sees it
        goals = stance_sole_goals(stances) if sole_goals is None else sole_goals
        lower, upper = stance_joint_limits(stances, lower, upper, model=world.model, heading=chart)
        centroid = physical_support_centroid(stances, world.model.sole_box)
        hold = com_goal is not None
        if hold:  # Level 4 pulls the CoM toward ``com_goal``.
            centroid = com_goal.to(centroid)
        scale, standing = posture_scale(world.model, q.device), standing_posture(world.model, stances, heading=chart)
        if weights is not None:
            scale = weights.to(device=q.device, dtype=torch.float64).rsqrt()
        if not hand:
            r = torch.zeros(N, 6, device=q.device, dtype=q.dtype)
            jac = torch.zeros(N, 6, q.shape[1], device=q.device, dtype=q.dtype)
        if not balance:  # One unbounded plane, so level 1 holds no CoM row.
            no_region = (torch.zeros(N, 1, 2, device=q.device, dtype=q.dtype),
                         torch.full((N, 1), float("inf"), device=q.device, dtype=q.dtype), centroid)

    def region_at(q_now):
        """Return each row's functional stability region at its present hip height, and its centre."""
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
            com_g, jcom = com_and_jacobian(state, q_g, N, retain_graph=collision)  # world x, y: the region's frame
            if collision:
                pen_g = collision_penetration(world, state.robot_spheres, movables)
                forces = torch.autograd.grad(pen_g.sum(), state.robot_spheres)[0]
                jpen = world.strip_heading(sphere_position_vjp(kin, forces), kin).reshape_as(q_g)
        with torch.no_grad():
            region = region_at(q)
            jac_com = jcom * col_mask.unsqueeze(1)    # [N, 2, dof]
            com = com_g.detach()
            if hand:
                r, jac = _pose_residual_and_jacobian(state, frames, world_from_ee, col_mask, is_left)
                if position_only:  # Free the hand's turn by zeroing its rotation rows.
                    r[:, 3:] = 0.0
                    jac[:, 3:] = 0.0
            r_sole, jac_sole = _sole_residual_and_jacobian(state, sole_idx, goals, col_mask)
            coll = (pen_g.detach().unsqueeze(-1), (jpen * col_mask).unsqueeze(1)) if collision else None
            # Whether this iteration adds the preference levels 3 to 5.
            centre = collision and it < iters - 1
            step, step3, step12 = balanced_step(q, r, jac, jac_com, com, lower, upper, col_mask, jac_sole, r_sole,
                                                region, coll=coll, centre=centre, heading=heading, scale=scale,
                                                standing=None if hold else standing, model=world.model,
                                                upright_last=upright_last and not hold)
            if centre:
                # Fall back to a higher level's step where a lower level's step ends in contact.
                hit3 = in_contact_at((q + step3).clamp(lower, upper))
                hit = hit3 | in_contact_at((q + step).clamp(lower, upper))
                step = torch.where(hit, torch.where(hit3, step12, step3), step)
            q = (q + step).clamp(lower, upper)

    with torch.no_grad():
        state = kin.compute_kinematics(world.joint_state(q, heading=chart, kin=kin))
        q = (q + _sole_closing_step(state, frames if hand else None, sole_idx, goals, q, lower, upper, col_mask,
                                    is_left)).clamp(lower, upper)
    return q.detach()


#: The refreshes after the staged start that settle a posture in :func:`settled_posture`.
POSTURE_REFRESHES = 12


def between(start, target, fraction):
    """Return the pose ``fraction`` of the way from ``start`` to ``target``, the position on a line and the rotation
    about one axis."""
    turn = roma.rotmat_to_rotvec(start[..., :3, :3].mT @ target[..., :3, :3])
    position = torch.lerp(start[..., :3, 3], target[..., :3, 3], fraction)
    pose = target.expand(*position.shape[:-1], 4, 4).clone()
    pose[..., :3, 3] = position
    pose[..., :3, :3] = start[..., :3, :3] @ roma.rotvec_to_rotmat(turn * fraction)
    return pose


@torch.no_grad()
def gn_project_staged(world, q, target, arms, stances, iters, stages, movables=None, position_only=False,
                      weights=None, *, heading):
    """Return :func:`gn_project_balanced` from ``q`` in ``stages`` calls, each aimed a step further toward ``target``
    and the last on it."""
    from cutamp.optimization.objective.balance import hand_poses

    start, new = hand_poses(world, q, arms, heading=heading).to(target) if stages > 1 else None, q
    for stage in range(1, stages + 1):
        goal = target if stage == stages else between(start, target, stage / stages)
        new = gn_project_balanced(world, new, goal, arms, stances=stances, iters=iters // stages, movables=movables,
                                  position_only=position_only, weights=weights, upright_last=stages == 1,
                                  heading=heading).to(q)
    return new


@torch.no_grad()
def settled_posture(world, q, target, arms, stances, position_only=False, weights=None, *, heading):
    """Return the posture the planner settles on for ``target`` from ``q``, the staged start and then
    ``POSTURE_REFRESHES`` refreshes."""
    q = gn_project_staged(world, q, target, arms, stances, GN_START_ITERS, GN_START_STAGES,
                          position_only=position_only, weights=weights, heading=heading)
    for _ in range(POSTURE_REFRESHES):
        q = gn_project_staged(world, q, target, arms, stances, GN_ITERS, 1, position_only=position_only,
                              weights=weights, heading=heading)
    return q
