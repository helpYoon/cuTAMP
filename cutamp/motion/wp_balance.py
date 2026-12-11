"""The balance code cuRobo's trajopt runs in every iteration, as Warp kernels with hand-written gradients.

Three functions, each the kernel form of a plain PyTorch reference that stays in the repository (the balance gate and
the tests use it):

* the floor's push on the planted soles (:class:`FloorWrench`; reference ``floor_wrench.make_floor_wrench_fn``);
* the mass centre's cost over the functional stability region (:func:`com_cost`; reference
  ``balance.ComOverAchievedStanceCost.forward_reference``);
* the ZMP's cost over that region (:func:`zmp_cost`; reference ``ZmpOverAchievedStanceCost.forward_reference``).
  Both costs also return the distance outside the region, which the success test's balance constraint reads.

They are written as cuRobo v0.9.0 writes its own costs (``curobo/_src/cost/wp_tool_velocity_limit.py``,
``wp_cspace_state.py``): a kernel with Warp's own differentiation off computes the value and, by hand, its gradient
into buffers made ahead; a ``torch.autograd.Function`` launches it on the caller's stream (cuRobo's
``get_warp_device_stream``, the capture's stream inside a CUDA graph) with the buffers among its inputs, and its
backward hands those gradients to autograd. The floor's push has a vector output, so its gradient is a second kernel
that takes the output's cotangent. Warp builds the module once and loads it from its cache on disk in every later
process (``~/.cache/warp/<version>/wp_cutamp.motion.wp_balance_<hash>``); nothing is traced or compiled by PyTorch.

What is written by hand ends at the tensors cuRobo hands over: the joint positions, RNEA's first-pass torques, FK's
tool poses and mass centre. Their own gradients (the B-spline, FK, both RNEA passes) stay cuRobo's.

A kernel writes into buffers its next call of the same shape overwrites, as cuRobo's own do: each backward must run
before that call, which a rollout's does; one that does not raises (:func:`_latest`). Inputs are float32
``[batch, horizon, ...]``.
"""

from __future__ import annotations

import functools
from typing import Sequence

import torch
import warp as wp
from curobo._src.util.warp import get_warp_device_stream, init_warp

from cutamp.motion.floor_wrench import turn, turn_quaternion

wp.set_module_options({"enable_backward": False})  # every gradient below is written by hand

HIP_CHAIN_MAX = 4
"""The most joints between the trunk and the hip point the kernels carry (the T2's waist has 3, the T1 none): the
width of :class:`Hip`'s fixed-size fields."""

ivec6 = wp.types.vector(length=6, dtype=wp.int32)
chain_rows = wp.types.matrix(shape=(HIP_CHAIN_MAX, 3), dtype=wp.float32)
limit_table = wp.types.matrix(shape=(11, 3), dtype=wp.float32)


@wp.struct
class Hip:
    """What a posture's hip height reads (``robots.model.hip_height_percent``), passed to a kernel by value."""

    joint: wp.vec4i         # the base's z, pitch, roll and yaw joints
    chain_joint: wp.vec4i   # the joints between the trunk and the hip point, trunk first
    chain_origin: chain_rows
    chain_axis: chain_rows
    n_chain: wp.int32
    point: wp.vec3          # the hip point in the frame the chain's last joint moves
    deepest: wp.float32     # its height in the deepest squat, metres
    scale: wp.float32       # 100 / (upright - deepest)


# ----------------------------------------------------------------------------------------------------------------
# Shared pieces: each returns its value and what its gradient needs.
# ----------------------------------------------------------------------------------------------------------------

@wp.func
def quat_to_matrix(q: wp.vec4) -> wp.mat33:
    """cuRobo's ``torch_quaternion_to_matrix``: real part first, of any length."""
    r = q[0]
    i = q[1]
    j = q[2]
    k = q[3]
    s = 2.0 / wp.dot(q, q)
    return wp.mat33(
        1.0 - s * (j * j + k * k), s * (i * j - k * r), s * (i * k + j * r),
        s * (i * j + k * r), 1.0 - s * (i * i + k * k), s * (j * k - i * r),
        s * (i * k - j * r), s * (j * k + i * r), 1.0 - s * (i * i + j * j),
    )


@wp.func
def quat_to_matrix_vjp(q: wp.vec4, g: wp.mat33) -> wp.vec4:
    """The gradient in ``q`` of ``sum(g * quat_to_matrix(q))``. With R = I + s A, s = 2 / |q|^2 and a = sum(g * A):
    ``s (da/dq - s a q)``."""
    r = q[0]
    i = q[1]
    j = q[2]
    k = q[3]
    s = 2.0 / wp.dot(q, q)
    a = (
        (i * j - k * r) * g[0, 1] + (i * k + j * r) * g[0, 2] + (i * j + k * r) * g[1, 0]
        + (j * k - i * r) * g[1, 2] + (i * k - j * r) * g[2, 0] + (j * k + i * r) * g[2, 1]
        - (j * j + k * k) * g[0, 0] - (i * i + k * k) * g[1, 1] - (i * i + j * j) * g[2, 2]
    )
    da = wp.vec4(
        k * (g[1, 0] - g[0, 1]) + j * (g[0, 2] - g[2, 0]) + i * (g[2, 1] - g[1, 2]),
        j * (g[0, 1] + g[1, 0]) + k * (g[0, 2] + g[2, 0]) + r * (g[2, 1] - g[1, 2]) - 2.0 * i * (g[1, 1] + g[2, 2]),
        i * (g[0, 1] + g[1, 0]) + k * (g[1, 2] + g[2, 1]) + r * (g[0, 2] - g[2, 0]) - 2.0 * j * (g[0, 0] + g[2, 2]),
        i * (g[0, 2] + g[2, 0]) + j * (g[1, 2] + g[2, 1]) + r * (g[1, 0] - g[0, 1]) - 2.0 * k * (g[0, 0] + g[1, 1]),
    )
    return s * (da - (s * a) * q)


@wp.func
def base_moment(pitch: wp.float32, roll: wp.float32, t: wp.vec3) -> wp.vec3:
    """``floor_wrench.base_wrench``'s moment about the pelvis point from the base's three turning joints' torques
    ``t`` (pitch about y, roll about x, yaw about z, in series): ``[a b c]^T M = t`` solved in closed form, with the
    axes' cross products written out (b x c = (-sp sr, -cr, -cp sr), c x a = (-cr cp, 0, cr sp), a x b = (-sp, 0,
    -cp)) and divided by a . (b x c) = -cr."""
    sp = wp.sin(pitch)
    cp = wp.cos(pitch)
    sr = wp.sin(roll)
    ic = 1.0 / wp.cos(roll)
    return wp.vec3(
        (t[0] * sp * sr + t[2] * sp) * ic + t[1] * cp,
        t[0],
        (t[0] * cp * sr + t[2] * cp) * ic - t[1] * sp,
    )


@wp.func
def base_moment_vjp(pitch: wp.float32, roll: wp.float32, t: wp.vec3, g: wp.vec3):
    """:func:`base_moment`'s cotangent ``g`` carried to ``(t, pitch, roll)``."""
    sp = wp.sin(pitch)
    cp = wp.cos(pitch)
    sr = wp.sin(roll)
    ic = 1.0 / wp.cos(roll)
    m = base_moment(pitch, roll, t)
    across = (g[0] * sp + g[2] * cp) * ic
    g_t = wp.vec3(across * sr + g[1], g[0] * cp - g[2] * sp, across)
    return g_t, g[0] * m[2] - g[2] * m[0], across * ic * (t[0] + t[2] * sr)


@wp.func
def chain_point(position: wp.array(dtype=wp.float32), row: wp.int32, hip: Hip, first: wp.int32) -> wp.vec3:
    """The hip point carried out through the chain's joints from the last to joint ``first``
    (``robots.model._hip_point_in_trunk`` at ``first`` 0): each joint moves its child by its origin's offset then a
    turn of its angle about its axis."""
    p = hip.point
    for n in range(hip.n_chain - first):
        j = hip.n_chain - 1 - n
        a = hip.chain_axis[j]
        angle = position[row + hip.chain_joint[j]]
        c = wp.cos(angle)
        s = wp.sin(angle)
        p = hip.chain_origin[j] + p * c + wp.cross(a, p) * s + a * (wp.dot(a, p) * (1.0 - c))
    return p


@wp.func
def hip_height_percent(position: wp.array(dtype=wp.float32), row: wp.int32, hip: Hip):
    """``robots.model.hip_height_percent`` of the frame at ``row``, its slope in the base's z, pitch, roll and yaw,
    and its slope in each chain joint."""
    pitch = position[row + hip.joint[1]]
    roll = position[row + hip.joint[2]]
    yaw = position[row + hip.joint[3]]
    sp = wp.sin(pitch)
    cp = wp.cos(pitch)
    sr = wp.sin(roll)
    cr = wp.cos(roll)
    sy = wp.sin(yaw)
    cy = wp.cos(yaw)
    up = wp.vec3(cp * sr * sy - sp * cy, sp * sy + cp * sr * cy, cp * cr)  # the third row of Ry(pitch) Rx(roll) Rz(yaw)
    p = chain_point(position, row, hip, 0)
    percent = hip.scale * (position[row + hip.joint[0]] + wp.dot(up, p) - hip.deepest)
    d_base = hip.scale * wp.vec4(
        1.0,
        wp.dot(wp.vec3(-sp * sr * sy - cp * cy, cp * sy - sp * sr * cy, -sp * cr), p),
        wp.dot(wp.vec3(cp * cr * sy, cp * cr * cy, -cp * sr), p),
        wp.dot(wp.vec3(cp * sr * cy + sp * sy, sp * cy - cp * sr * sy, 0.0), p),
    )
    d_chain = wp.vec4(0.0, 0.0, 0.0, 0.0)
    g = up  # the height's slope in the point as joint j left it, carried inward joint by joint
    for j in range(hip.n_chain):
        a = hip.chain_axis[j]
        angle = position[row + hip.chain_joint[j]]
        c = wp.cos(angle)
        s = wp.sin(angle)
        inner = chain_point(position, row, hip, j + 1)
        d_chain[j] = hip.scale * wp.dot(g, wp.cross(a, inner) * c - inner * s + a * (wp.dot(a, inner) * s))
        g = g * c - wp.cross(a, g) * s + a * (wp.dot(a, g) * (1.0 - c))
    return percent, d_base, d_chain


@wp.func
def functional_limits(percent: wp.float32, table: limit_table):
    """``balance.functional_limits`` at hip height ``percent`` (forward, sideways, backward), and their slope in it:
    linear between the table's heights, flat outside 0 to 100; a hip height that is not a number reads as upright."""
    x = percent / 10.0
    slope = wp.float32(0.1)
    if not wp.isfinite(percent):
        x = 10.0
        slope = 0.0
    if x < 0.0 or x > 10.0:
        slope = 0.0
    x = wp.clamp(x, 0.0, 10.0)
    low = wp.min(wp.int32(wp.floor(x)), 9)
    t = x - wp.float32(low)
    return table[low] * (1.0 - t) + table[low + 1] * t, (table[low + 1] - table[low]) * slope


@wp.func
def side_bound(
    k: wp.int32,
    limits: wp.vec3,
    d_limits: wp.vec3,
    bounds: wp.array(dtype=wp.float32),
    at_centre: wp.array(dtype=wp.float32),
    reach: wp.array(dtype=wp.float32),
    front: wp.array(dtype=wp.bool),
    to_side: wp.array(dtype=wp.float32),
    to_back: wp.array(dtype=wp.float32),
):
    """``balance.functional_region_bounds`` on slot ``k`` of the stance's sides, and its slope in the hip height: the
    side its limit's share of the way from the centroid; a slot that is not a side keeps its own bound (+inf)."""
    if not wp.isfinite(bounds[k]):
        return bounds[k], wp.float32(0.0)
    share = limits[1] + to_back[k] * (limits[2] - limits[1])
    d_share = d_limits[1] + to_back[k] * (d_limits[2] - d_limits[1])
    if front[k]:
        share = limits[0] + to_side[k] * (limits[1] - limits[0])
        d_share = d_limits[0] + to_side[k] * (d_limits[1] - d_limits[0])
    return at_centre[k] + share * reach[k], d_share * reach[k]


@wp.func
def barrier(outside: wp.float32, margin: wp.float32, inside_weight: wp.float32):
    """``balance.com_barrier`` and its slope. A distance that is not a number costs that."""
    cost = wp.float32(0.0)
    slope = wp.float32(0.0)
    if outside > 0.0:
        cost = outside * outside
        slope = 2.0 * outside
    band = outside + margin
    if band > 0.0:
        cost += inside_weight * band * band
        slope += 2.0 * inside_weight * band
    if wp.isnan(outside):
        cost = outside
    return cost, slope


# ----------------------------------------------------------------------------------------------------------------
# The floor's push
# ----------------------------------------------------------------------------------------------------------------

@wp.kernel
def floor_wrench_kernel(
    position: wp.array(dtype=wp.float32),
    tau: wp.array(dtype=wp.float32),
    tool_position: wp.array(dtype=wp.vec3),
    tool_quaternion: wp.array(dtype=wp.vec4),
    com: wp.array(dtype=wp.vec4),
    base: ivec6,
    sole_tool: wp.vec2i,
    sole_link: wp.vec2i,
    dof: wp.int32,
    n_tools: wp.int32,
    n_links: wp.int32,
    out_f_ext: wp.array(dtype=wp.float32),
):
    """One frame per thread: ``floor_wrench.base_wrench`` then ``split_between_soles``, each sole's wrench turned
    into its frame as ``[torque, force]`` on its link's row of ``out_f_ext`` (the other rows stay zero)."""
    f = wp.tid()
    row = f * dof
    pelvis = wp.vec3(position[row + base[0]], position[row + base[1]], position[row + base[2]])
    force = wp.vec3(tau[row + base[0]], tau[row + base[1]], tau[row + base[2]])
    moment = base_moment(position[row + base[3]], position[row + base[4]],
                         wp.vec3(tau[row + base[3]], tau[row + base[4]], tau[row + base[5]]))
    left = tool_position[f * n_tools + sole_tool[0]]
    right = tool_position[f * n_tools + sole_tool[1]]
    d = wp.vec2(right[0] - left[0], right[1] - left[1])
    e = wp.vec2(com[f][0] - left[0], com[f][1] - left[1])
    share_right = wp.clamp(wp.dot(e, d) / wp.dot(d, d), 0.0, 1.0)
    share_left = 1.0 - share_right
    about_soles = moment + wp.cross(pelvis - (share_left * left + share_right * right), force)
    for i in range(2):
        share = share_left
        if i == 1:
            share = share_right
        to_sole = wp.transpose(quat_to_matrix(tool_quaternion[f * n_tools + sole_tool[i]]))
        torque = to_sole * (share * about_soles)
        push = to_sole * (share * force)
        o = (f * n_links + sole_link[i]) * 6
        for a in range(3):
            out_f_ext[o + a] = torque[a]
            out_f_ext[o + 3 + a] = push[a]


@wp.kernel
def floor_wrench_backward_kernel(
    position: wp.array(dtype=wp.float32),
    tau: wp.array(dtype=wp.float32),
    tool_position: wp.array(dtype=wp.vec3),
    tool_quaternion: wp.array(dtype=wp.vec4),
    com: wp.array(dtype=wp.vec4),
    grad_f_ext: wp.array(dtype=wp.float32),
    base: ivec6,
    sole_tool: wp.vec2i,
    sole_link: wp.vec2i,
    dof: wp.int32,
    n_tools: wp.int32,
    n_links: wp.int32,
    out_g_position: wp.array(dtype=wp.float32),
    out_g_tau: wp.array(dtype=wp.float32),
    out_g_tool_position: wp.array(dtype=wp.vec3),
    out_g_tool_quaternion: wp.array(dtype=wp.vec4),
    out_g_com: wp.array(dtype=wp.vec4),
):
    """:func:`floor_wrench_kernel`'s cotangent ``grad_f_ext`` carried to its five inputs: the base joints' columns
    of the positions and torques, the two soles' rows of the tool poses, and the mass centre's x and y."""
    f = wp.tid()
    row = f * dof
    pelvis = wp.vec3(position[row + base[0]], position[row + base[1]], position[row + base[2]])
    force = wp.vec3(tau[row + base[0]], tau[row + base[1]], tau[row + base[2]])
    pitch = position[row + base[3]]
    roll = position[row + base[4]]
    turning = wp.vec3(tau[row + base[3]], tau[row + base[4]], tau[row + base[5]])
    left = tool_position[f * n_tools + sole_tool[0]]
    right = tool_position[f * n_tools + sole_tool[1]]
    d = wp.vec2(right[0] - left[0], right[1] - left[1])
    e = wp.vec2(com[f][0] - left[0], com[f][1] - left[1])
    along = wp.dot(e, d)
    span = wp.dot(d, d)
    u = along / span
    share_right = wp.clamp(u, 0.0, 1.0)
    share_left = 1.0 - share_right
    lever = pelvis - (share_left * left + share_right * right)
    about_soles = base_moment(pitch, roll, turning) + wp.cross(lever, force)

    g_force = wp.vec3(0.0, 0.0, 0.0)
    g_about = wp.vec3(0.0, 0.0, 0.0)
    g_share = wp.vec2(0.0, 0.0)
    for i in range(2):
        share = share_left
        if i == 1:
            share = share_right
        quat = tool_quaternion[f * n_tools + sole_tool[i]]
        from_sole = quat_to_matrix(quat)
        o = (f * n_links + sole_link[i]) * 6
        g_torque = wp.vec3(grad_f_ext[o], grad_f_ext[o + 1], grad_f_ext[o + 2])
        g_push = wp.vec3(grad_f_ext[o + 3], grad_f_ext[o + 4], grad_f_ext[o + 5])
        # The row is R^T (share w): its slope in R is w's outer product with the cotangent, in w it is R times it.
        out_g_tool_quaternion[f * n_tools + sole_tool[i]] = quat_to_matrix_vjp(
            quat, wp.outer(share * about_soles, g_torque) + wp.outer(share * force, g_push))
        g_torque = from_sole * g_torque
        g_push = from_sole * g_push
        g_about += share * g_torque
        g_force += share * g_push
        g_share[i] = wp.dot(about_soles, g_torque) + wp.dot(force, g_push)
    # about_soles = moment + lever x force
    g_lever = wp.cross(force, g_about)
    g_force += wp.cross(g_about, lever)
    # lever = pelvis - (share_left left + share_right right)
    g_left = -share_left * g_lever
    g_right = -share_right * g_lever
    g_share[0] -= wp.dot(left, g_lever)
    g_share[1] -= wp.dot(right, g_lever)
    # The shares are 1 - u and u, u = (e . d) / (d . d) clamped to [0, 1] (its slope kept on the ends, as torch's).
    g_u = wp.float32(0.0)
    if u >= 0.0 and u <= 1.0:
        g_u = g_share[1] - g_share[0]
    g_e = (g_u / span) * d
    g_d = (g_u / span) * e - (2.0 * g_u * along / (span * span)) * d
    g_left += wp.vec3(-g_e[0] - g_d[0], -g_e[1] - g_d[1], 0.0)
    g_right += wp.vec3(g_d[0], g_d[1], 0.0)
    g_turning, g_pitch, g_roll = base_moment_vjp(pitch, roll, turning, g_about)

    for a in range(3):
        out_g_position[row + base[a]] = g_lever[a]
        out_g_tau[row + base[a]] = g_force[a]
        out_g_tau[row + base[3 + a]] = g_turning[a]
    out_g_position[row + base[3]] = g_pitch
    out_g_position[row + base[4]] = g_roll
    out_g_position[row + base[5]] = 0.0
    out_g_tool_position[f * n_tools + sole_tool[0]] = g_left
    out_g_tool_position[f * n_tools + sole_tool[1]] = g_right
    out_g_com[f] = wp.vec4(g_e[0], g_e[1], 0.0, 0.0)


# ----------------------------------------------------------------------------------------------------------------
# The costs over the functional stability region
# ----------------------------------------------------------------------------------------------------------------

@wp.kernel
def com_cost_kernel(
    com: wp.array(dtype=wp.vec4),
    position: wp.array(dtype=wp.float32),
    weight: wp.array(dtype=wp.float32),
    normals: wp.array(dtype=wp.vec2),
    bounds: wp.array(dtype=wp.float32),
    at_centre: wp.array(dtype=wp.float32),
    reach: wp.array(dtype=wp.float32),
    front: wp.array(dtype=wp.bool),
    to_side: wp.array(dtype=wp.float32),
    to_back: wp.array(dtype=wp.float32),
    hip: Hip,
    table: limit_table,
    margin: wp.float32,
    inside_weight: wp.float32,
    dof: wp.int32,
    out_cost: wp.array(dtype=wp.float32),
    out_outside: wp.array(dtype=wp.float32),
    out_g_com: wp.array(dtype=wp.vec4),
    out_g_position: wp.array(dtype=wp.float32),
):
    """One frame per thread: how far the mass centre lies past the stance's functional region at the frame's hip
    height (the largest of ``n . xy - b`` over the sides), its barrier cost, and the cost's gradient in the mass
    centre and in the joints the hip height reads."""
    f = wp.tid()
    row = f * dof
    xy = wp.vec2(com[f][0], com[f][1])
    percent, d_base, d_chain = hip_height_percent(position, row, hip)
    limits, d_limits = functional_limits(percent, table)
    outside = wp.float32(-wp.inf)
    normal = wp.vec2(0.0, 0.0)
    d_bound = wp.float32(0.0)
    unknown = bool(False)
    for k in range(normals.shape[0]):
        bound, d = side_bound(k, limits, d_limits, bounds, at_centre, reach, front, to_side, to_back)
        past = wp.dot(normals[k], xy) - bound
        if wp.isnan(past):
            unknown = True
            outside = past
        elif past > outside and not unknown:
            outside = past
            normal = normals[k]
            d_bound = d
    cost, slope = barrier(outside, margin, inside_weight)
    out_cost[f] = weight[0] * cost
    out_outside[f] = outside
    g = weight[0] * slope  # the cost's slope in the distance; zero inside the barrier's band
    out_g_com[f] = wp.vec4(g * normal[0], g * normal[1], 0.0, 0.0)
    g_percent = -g * d_bound
    for i in range(4):
        out_g_position[row + hip.joint[i]] = g_percent * d_base[i]
    for j in range(hip.n_chain):
        out_g_position[row + hip.chain_joint[j]] = g_percent * d_chain[j]


@wp.kernel
def zmp_cost_kernel(
    position: wp.array(dtype=wp.float32),
    tau: wp.array(dtype=wp.float32),
    tool_position: wp.array(dtype=wp.vec3),
    tool_quaternion: wp.array(dtype=wp.vec4),
    weight: wp.array(dtype=wp.float32),
    normals: wp.array(dtype=wp.vec2),
    bounds: wp.array(dtype=wp.float32),
    at_centre: wp.array(dtype=wp.float32),
    reach: wp.array(dtype=wp.float32),
    front: wp.array(dtype=wp.bool),
    to_side: wp.array(dtype=wp.float32),
    to_back: wp.array(dtype=wp.float32),
    hip: Hip,
    table: limit_table,
    base: ivec6,
    support: wp.int32,
    margin: wp.float32,
    inside_weight: wp.float32,
    centre_pull: wp.float32,
    fz_floor: wp.float32,
    dof: wp.int32,
    n_tools: wp.int32,
    out_cost: wp.array(dtype=wp.float32),
    out_outside: wp.array(dtype=wp.float32),
    out_g_position: wp.array(dtype=wp.float32),
    out_g_tau: wp.array(dtype=wp.float32),
    out_g_tool_position: wp.array(dtype=wp.vec3),
    out_g_tool_quaternion: wp.array(dtype=wp.vec4),
):
    """One frame per thread: how far the exact ZMP lies past the stance's functional region at the frame's hip height
    (``balance.ZmpOverAchievedStanceCost.outside``: the floor's wrench from the base joints' first-pass torques, its
    moment about the support frame, each side's ``g = n . F_z (zmp - o) - (b - n . o) F_z``, the largest over
    ``max(F_z, fz_floor)``), its cost (the barrier plus ``centre_pull`` times the square of the metres the ZMP lies
    nearer the side than the stance's centroid does), and the cost's gradient in the base joints' positions and torques, the
    joints the hip height reads, and the support frame's pose."""
    f = wp.tid()
    row = f * dof
    pelvis = wp.vec3(position[row + base[0]], position[row + base[1]], position[row + base[2]])
    force = wp.vec3(tau[row + base[0]], tau[row + base[1]], tau[row + base[2]])
    pitch = position[row + base[3]]
    roll = position[row + base[4]]
    turning = wp.vec3(tau[row + base[3]], tau[row + base[4]], tau[row + base[5]])
    origin = tool_position[f * n_tools + support]
    quat = tool_quaternion[f * n_tools + support]
    from_support = quat_to_matrix(quat)
    lever = pelvis - origin
    about_origin = base_moment(pitch, roll, turning) + wp.cross(lever, force)
    fz = wp.dot(wp.vec3(from_support[0, 2], from_support[1, 2], from_support[2, 2]), force)
    local = wp.transpose(from_support) * about_origin
    flat = wp.vec2(-local[1], local[0])  # F_z (zmp - origin) on the support frame's sole plane
    p = wp.vec2(from_support[0, 0] * flat[0] + from_support[0, 1] * flat[1],
                from_support[1, 0] * flat[0] + from_support[1, 1] * flat[1])
    origin_xy = wp.vec2(origin[0], origin[1])

    percent, d_base, d_chain = hip_height_percent(position, row, hip)
    limits, d_limits = functional_limits(percent, table)
    largest = wp.float32(-wp.inf)
    normal = wp.vec2(0.0, 0.0)
    room = wp.float32(0.0)
    d_bound = wp.float32(0.0)
    centroid_depth = wp.float32(wp.inf)  # the centroid's depth inside the region at this hip height, and its slope
    d_centroid = wp.float32(0.0)
    unknown = wp.isnan(fz)
    for k in range(normals.shape[0]):
        bound, d = side_bound(k, limits, d_limits, bounds, at_centre, reach, front, to_side, to_back)
        if wp.isfinite(bound):
            if bound - at_centre[k] < centroid_depth:
                centroid_depth = bound - at_centre[k]
                d_centroid = d
            side_room = bound - wp.dot(normals[k], origin_xy)
            past = wp.dot(normals[k], p) - side_room * fz
            if wp.isnan(past):
                unknown = True
            elif past > largest:
                largest = past
                normal = normals[k]
                room = side_room
                d_bound = d
    over = wp.max(fz, fz_floor)
    outside = largest / over
    if unknown:
        outside = wp.nan
    cost, slope = barrier(outside, margin, inside_weight)
    pulled = wp.float32(0.0)  # the pull's slope: zero deeper than the centroid
    if wp.isfinite(centroid_depth) and outside + centroid_depth > 0.0:
        cost += centre_pull * (outside + centroid_depth) * (outside + centroid_depth)
        pulled = 2.0 * centre_pull * (outside + centroid_depth)
        slope += pulled
    out_cost[f] = weight[0] * cost
    out_outside[f] = outside

    g_force = wp.vec3(0.0, 0.0, 0.0)
    g_turning = wp.vec3(0.0, 0.0, 0.0)
    g_pelvis = wp.vec3(0.0, 0.0, 0.0)
    g_origin = wp.vec3(0.0, 0.0, 0.0)
    g_quat = wp.vec4(0.0, 0.0, 0.0, 0.0)
    g_pitch = wp.float32(0.0)
    g_roll = wp.float32(0.0)
    g_percent = wp.float32(0.0)
    g = weight[0] * slope / over  # the cost's slope in the largest g; zero deeper than the centroid
    if g != 0.0 and not unknown:
        g_fz = -g * room
        if fz >= fz_floor:  # the divisor's slope, kept on the floor itself as torch's clamp_min does
            g_fz -= g * outside
        g_percent = -g * fz * d_bound + weight[0] * pulled * d_centroid
        # p = R[:2, :2] flat, flat = (-local_y, local_x), local = R^T about_origin, fz = (R^T force)_z
        g_flat = wp.vec2(from_support[0, 0] * normal[0] + from_support[1, 0] * normal[1],
                         from_support[0, 1] * normal[0] + from_support[1, 1] * normal[1]) * g
        g_local = wp.vec3(g_flat[1], -g_flat[0], 0.0)
        g_matrix = wp.outer(about_origin, g_local) + wp.outer(force, wp.vec3(0.0, 0.0, g_fz))
        g_matrix[0, 0] += g * normal[0] * flat[0]
        g_matrix[0, 1] += g * normal[0] * flat[1]
        g_matrix[1, 0] += g * normal[1] * flat[0]
        g_matrix[1, 1] += g * normal[1] * flat[1]
        g_quat = quat_to_matrix_vjp(quat, g_matrix)
        g_about = from_support * g_local
        g_force = from_support * wp.vec3(0.0, 0.0, g_fz) + wp.cross(g_about, lever)
        g_pelvis = wp.cross(force, g_about)
        # The origin also moves each side's room: room = b - n . origin, and g falls by room F_z.
        g_origin = wp.vec3(g * fz * normal[0], g * fz * normal[1], 0.0) - g_pelvis
        g_turning, g_pitch, g_roll = base_moment_vjp(pitch, roll, turning, g_about)

    for i in range(4):
        out_g_position[row + hip.joint[i]] = 0.0
    for a in range(3):
        out_g_position[row + base[a]] = g_pelvis[a]
        out_g_tau[row + base[a]] = g_force[a]
        out_g_tau[row + base[3 + a]] = g_turning[a]
    out_g_position[row + base[3]] = g_pitch
    out_g_position[row + base[4]] = g_roll
    out_g_position[row + base[5]] = 0.0
    for i in range(4):
        out_g_position[row + hip.joint[i]] += g_percent * d_base[i]
    for j in range(hip.n_chain):
        out_g_position[row + hip.chain_joint[j]] = g_percent * d_chain[j]
    out_g_tool_position[f * n_tools + support] = g_origin
    out_g_tool_quaternion[f * n_tools + support] = g_quat


# ----------------------------------------------------------------------------------------------------------------
# PyTorch's side
# ----------------------------------------------------------------------------------------------------------------

_WIDTH = {wp.vec2: 2, wp.vec3: 3, wp.vec4: 4}


def _array(tensor: torch.Tensor, dtype=wp.float32):
    """``tensor``'s memory as a flat Warp array of ``dtype`` (a vector type takes the last axis), without a gradient."""
    width = _WIDTH.get(dtype)
    flat = tensor.detach().reshape(-1) if width is None else tensor.detach().reshape(-1, width)
    return wp.from_torch(flat, dtype=dtype, requires_grad=False)


def _launch(kernel, frames: int, inputs: list, like: torch.Tensor) -> None:
    device, stream = get_warp_device_stream(like)
    wp.launch(kernel, dim=frames, inputs=inputs, device=device, stream=stream)


class _Scratch:
    """One kernel's output and gradient buffers at one ``[batch, horizon]``, zero wherever the kernel never writes
    (it writes the same entries on every call), and ``calls``, how many forwards have written them."""

    def __init__(self, like: torch.Tensor, **shapes):
        self.calls = 0
        for name, shape in shapes.items():
            setattr(self, name, torch.zeros(shape, device=like.device, dtype=torch.float32))


def _scratch(store: dict, key, like: torch.Tensor, **shapes) -> _Scratch:
    """``store``'s buffers for ``key``, made on the first call of that shape: before a capture, in the warm-up runs
    cuRobo's ``GraphExecutor`` makes. Never freed: a captured graph keeps writing them."""
    key = (key, like.device)
    if key not in store:
        store[key] = _Scratch(like, **shapes)
    return store[key]


def _called(ctx, scratch: _Scratch) -> None:
    scratch.calls += 1
    ctx.scratch, ctx.call = scratch, scratch.calls
    ctx.set_materialize_grads(False)


def _latest(ctx) -> _Scratch:
    """``ctx``'s buffers, if its forward is still the last to have written them."""
    if ctx.scratch.calls != ctx.call:
        raise RuntimeError("a balance kernel's gradient buffers were overwritten by a later call of the same shape "
                           "before this backward ran")
    return ctx.scratch


def hip_constants(model) -> Hip:
    """``model``'s :class:`Hip`, for a cost's constructor (it also starts Warp, as cuRobo's Warp costs do in theirs).
    Raises ``ValueError`` on a chain longer than ``HIP_CHAIN_MAX``."""
    init_warp()
    names, chain = list(model.joint_names), model.hip_chain
    if len(chain) > HIP_CHAIN_MAX:
        raise ValueError(f"the hip chain has {len(chain)} joints; the balance kernels carry {HIP_CHAIN_MAX}")
    pad = HIP_CHAIN_MAX - len(chain)
    upright, deepest = model.hip_heights
    hip = Hip()
    hip.joint = wp.vec4i(*(names.index(f"base_j_{axis}") for axis in ("z", "pitch", "roll", "yaw")))
    hip.chain_joint = wp.vec4i(*(names.index(name) for name, _, _ in chain), *([0] * pad))
    hip.chain_origin = chain_rows(*(x for _, origin, _ in chain for x in origin), *([0.0] * 3 * pad))
    hip.chain_axis = chain_rows(*(x for _, _, axis in chain for x in axis), *([0.0] * 3 * pad))
    hip.n_chain = len(chain)
    hip.point = wp.vec3(*model.hip_point)
    hip.deepest = deepest
    hip.scale = 100.0 / (upright - deepest)
    return hip


class _FloorWrench(torch.autograd.Function):
    @staticmethod
    def forward(ctx, position, tau, tool_position, tool_quaternion, com, out_f_ext, owner, scratch):
        batch, horizon, dof = position.shape
        ctx.shape = (dof, tool_position.shape[2])
        _launch(floor_wrench_kernel, batch * horizon,
                [_array(position), _array(tau), _array(tool_position, wp.vec3), _array(tool_quaternion, wp.vec4),
                 _array(com, wp.vec4), owner.base, owner.sole_tools, owner.sole_links, *ctx.shape, owner.n_links,
                 _array(out_f_ext)], position)
        _called(ctx, scratch)
        ctx.owner = owner
        ctx.save_for_backward(position, tau, tool_position, tool_quaternion, com)
        return out_f_ext

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_f_ext):
        if grad_f_ext is None:
            return (None,) * 8
        s, owner = _latest(ctx), ctx.owner
        position, tau, tool_position, tool_quaternion, com = ctx.saved_tensors
        _launch(floor_wrench_backward_kernel, position.shape[0] * position.shape[1],
                [_array(position), _array(tau), _array(tool_position, wp.vec3), _array(tool_quaternion, wp.vec4),
                 _array(com, wp.vec4), _array(grad_f_ext.contiguous()), owner.base, owner.sole_tools,
                 owner.sole_links, *ctx.shape, owner.n_links, _array(s.g_position), _array(s.g_tau),
                 _array(s.g_tool_position, wp.vec3), _array(s.g_tool_quaternion, wp.vec4), _array(s.g_com, wp.vec4)],
                position)
        return s.g_position, s.g_tau, s.g_tool_position, s.g_tool_quaternion, s.g_com, None, None, None


class FloorWrench:
    """``floor_wrench.make_floor_wrench_fn``'s hook as a Warp kernel, with the same arguments and the same call:
    ``(joint_state, kinematics_state, tau_free) -> f_ext [batch, horizon, n_links, 6]``, differentiable in the joint
    positions, the first-pass torques, the tool poses and the mass centre. One instance per transition: its buffers
    are that transition's."""

    def __init__(self, base_joints: Sequence[int], sole_tools: tuple[int, int], sole_links: tuple[int, int],
                 n_links: int, *, heading: float):
        init_warp()  # as cuRobo's Warp costs do in their constructors
        # The chart the base joints are along (the heading the kinematics are locked at). The kernel reads the base's
        # wrench along it, so the world's tool poses and mass centre are turned into it first; the answer, each
        # sole's wrench in that sole's own frame, is the same in any chart.
        self.heading = float(heading)
        self.base = ivec6(*base_joints)
        self.sole_tools, self.sole_links, self.n_links = wp.vec2i(*sole_tools), wp.vec2i(*sole_links), n_links
        self._scratch: dict = {}

    def __call__(self, state, kin_state, tau_free: torch.Tensor) -> torch.Tensor:
        position, pose = state.position, kin_state.tool_poses
        batch, horizon, dof = position.shape
        tools = pose.position.shape[2]
        s = _scratch(self._scratch, (batch, horizon), position, f_ext=(batch, horizon, self.n_links, 6),
                     g_position=(batch, horizon, dof), g_tau=(batch, horizon, dof),
                     g_tool_position=(batch, horizon, tools, 3), g_tool_quaternion=(batch, horizon, tools, 4),
                     g_com=(batch, horizon, 4))
        tool_position, tool_quaternion, com = pose.position, pose.quaternion, kin_state.robot_com
        if self.heading:
            tool_position, tool_quaternion = turn(tool_position, -self.heading), turn_quaternion(tool_quaternion, -self.heading)
            com = torch.cat((turn(com[..., :3], -self.heading), com[..., 3:]), -1)
        return _FloorWrench.apply(position, tau_free, tool_position, tool_quaternion, com, s.f_ext, self, s)


@functools.lru_cache(maxsize=None)
def _table() -> limit_table:
    """Sugama et al.'s limits (``balance.FUNCTIONAL_LIMIT_*``), a row per hip height, passed to a kernel by value."""
    from cutamp.optimization.objective import balance

    rows = zip(balance.FUNCTIONAL_LIMIT_FORWARD, balance.FUNCTIONAL_LIMIT_SIDEWAYS, balance.FUNCTIONAL_LIMIT_BACKWARD)
    return limit_table(*(x for row in rows for x in row))


def _sides(sides) -> list:
    """The stance's sides (``balance.functional_region_sides``) as a kernel's seven arrays."""
    normals, bounds, at_centre, reach, front, to_side, to_back = sides
    return [_array(normals, wp.vec2), _array(bounds), _array(at_centre), _array(reach), _array(front, wp.bool),
            _array(to_side), _array(to_back)]


class _ComCost(torch.autograd.Function):
    @staticmethod
    def forward(ctx, com, position, weight, out_cost, out_outside, sides, hip, scratch):
        from cutamp.optimization.objective.balance import COM_INSIDE_MARGIN, COM_INSIDE_WEIGHT

        batch, horizon, dof = position.shape
        _launch(com_cost_kernel, batch * horizon,
                [_array(com, wp.vec4), _array(position), _array(weight), *_sides(sides), hip, _table(),
                 COM_INSIDE_MARGIN, COM_INSIDE_WEIGHT, dof, _array(out_cost), _array(out_outside),
                 _array(scratch.g_com, wp.vec4), _array(scratch.g_position)], position)
        _called(ctx, scratch)
        ctx.mark_non_differentiable(out_outside)
        return out_cost, out_outside

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_cost, grad_outside):
        if grad_cost is None:
            return (None,) * 8
        s = _latest(ctx)
        return (grad_cost * s.g_com if ctx.needs_input_grad[0] else None,
                grad_cost * s.g_position if ctx.needs_input_grad[1] else None, None, None, None, None, None, None)


class _ZmpCost(torch.autograd.Function):
    @staticmethod
    def forward(ctx, position, tau, tool_position, tool_quaternion, weight, out_cost, out_outside, sides, hip, base,
                support, scratch):
        from cutamp.optimization.objective.balance import (COM_INSIDE_MARGIN, COM_INSIDE_WEIGHT, ZMP_CENTRE_PULL,
                                                           ZMP_FZ_FLOOR)

        batch, horizon, dof = position.shape
        _launch(zmp_cost_kernel, batch * horizon,
                [_array(position), _array(tau), _array(tool_position, wp.vec3), _array(tool_quaternion, wp.vec4),
                 _array(weight), *_sides(sides), hip, _table(), base, support, COM_INSIDE_MARGIN, COM_INSIDE_WEIGHT,
                 ZMP_CENTRE_PULL, ZMP_FZ_FLOOR, dof, tool_position.shape[2], _array(out_cost), _array(out_outside),
                 _array(scratch.g_position), _array(scratch.g_tau), _array(scratch.g_tool_position, wp.vec3),
                 _array(scratch.g_tool_quaternion, wp.vec4)], position)
        _called(ctx, scratch)
        ctx.mark_non_differentiable(out_outside)
        return out_cost, out_outside

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_cost, grad_outside):
        if grad_cost is None:
            return (None,) * 12
        s = _latest(ctx)
        per_tool = grad_cost.unsqueeze(-1)
        scaled = ((grad_cost, s.g_position), (grad_cost, s.g_tau), (per_tool, s.g_tool_position),
                  (per_tool, s.g_tool_quaternion))
        return (*(c * g if needed else None for (c, g), needed in zip(scaled, ctx.needs_input_grad)),
                *((None,) * 8))


def com_cost(com: torch.Tensor, position: torch.Tensor, weight: torch.Tensor, sides, hip: Hip, store: dict):
    """``(cost [batch, horizon, 1], outside [batch, horizon])``: ``weight`` times ``balance.com_barrier`` of how far
    the mass centre ``com`` ``[batch, horizon, 4]`` lies past the functional region of the stance ``sides`` at each
    frame's hip height (read from ``position`` by ``hip``), and that distance in metres, which carries no gradient.
    ``store`` keeps the buffers."""
    batch, horizon, dof = position.shape
    s = _scratch(store, ("com", batch, horizon), position, cost=(batch, horizon, 1), outside=(batch, horizon),
                 g_com=(batch, horizon, 4), g_position=(batch, horizon, dof))
    return _ComCost.apply(com, position, weight, s.cost, s.outside, sides, hip, s)


def zmp_cost(position: torch.Tensor, tau: torch.Tensor, tool_position: torch.Tensor, tool_quaternion: torch.Tensor,
             weight: torch.Tensor, sides, hip: Hip, base: Sequence[int], support: int, store: dict):
    """:func:`com_cost` on the exact ZMP: the floor's wrench from the ``base`` joints' columns of the first-pass
    torques ``tau``, its moment about tool ``support`` of the tool poses."""
    batch, horizon, dof = position.shape
    tools = tool_position.shape[2]
    s = _scratch(store, ("zmp", batch, horizon), position, cost=(batch, horizon, 1), outside=(batch, horizon),
                 g_position=(batch, horizon, dof), g_tau=(batch, horizon, dof),
                 g_tool_position=(batch, horizon, tools, 3), g_tool_quaternion=(batch, horizon, tools, 4))
    return _ZmpCost.apply(position, tau, tool_position, tool_quaternion, weight, s.cost, s.outside, sides, hip,
                          ivec6(*base), support, s)
