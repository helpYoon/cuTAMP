"""Where the centre of mass may be: the support regions of a stance and every balance check on them."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple, Type

import torch

from curobo._src.cost.cost_base import BaseCost
from curobo._src.cost.cost_base_cfg import BaseCostCfg
from curobo._src.geom.transform import torch_quaternion_to_matrix

from cutamp.motion.floor_wrench import chart_com, chart_tools, turn
from cutamp.stepping.chart import chart_key, into_chart
from cutamp.stepping.stance import UNIT_M, UNIT_RAD, stance_heading


COM_INSIDE_MARGIN = 0.02             # width in metres of the barrier's band inside the region's side
COM_TOL = COM_INSIDE_MARGIN**2  # the barrier's penalty on the region's side


def soles_planted(pos_err: torch.Tensor, rot_err: torch.Tensor) -> torch.Tensor:
    """Elementwise whether a sole's pose error against the stance is within ``UNIT_M`` and ``UNIT_RAD``, NaN failing."""
    return (pos_err <= UNIT_M) & (rot_err <= UNIT_RAD)


@dataclass
class ComOverStanceCostCfg(BaseCostCfg):
    class_type: Type = None  # set after ComOverAchievedStanceCost's definition below


def com_barrier(outside: torch.Tensor) -> torch.Tensor:
    """The balance penalty of a CoM ``outside`` metres past its region's nearest side, zero deeper than
    ``COM_INSIDE_MARGIN`` inside."""
    return outside.clamp_min(0).square() + (outside + COM_INSIDE_MARGIN).clamp_min(0).square()


class ComOverAchievedStanceCost(BaseCost):
    """cuRobo trajopt cost on each frame's CoM over the stance's functional stability region at the frame's hip height,
    by :func:`com_barrier`."""

    def __init__(self, cfg, initial_soles, model, *, heading: float):
        from cutamp.motion.wp_balance import hip_constants

        super().__init__(cfg)
        self.model, self.heading = model, float(heading)
        self.sides = functional_region_sides(into_chart(initial_soles, self.heading), model.sole_box)
        self._hip = hip_constants(model)
        # The kernels' output buffers per [batch, horizon], kept apart for the cost and the success test's constraint.
        self._buffers, self._constraint_buffers = {}, {}

    def set_stance(self, soles):
        """Moves the region to the stance ``soles``, in place since a captured CUDA graph reads these tensors."""
        soles = into_chart(soles.to(self.sides[0]), self.heading)
        for buffer, value in zip(self.sides, functional_region_sides(soles, self.model.sole_box)):
            buffer.copy_(value)

    def _com(self, state) -> torch.Tensor:
        """``[B, H, 4]``: each frame's mass centre and mass in the chart."""
        return chart_com(state.cuda_robot_model_state.robot_com, self.heading)

    def _tools(self, state):
        """``(position [B, H, T, 3], quaternion [B, H, T, 4])``: each frame's tool poses in the chart."""
        return chart_tools(state.cuda_robot_model_state.tool_poses, self.heading)

    def _joints(self, state) -> torch.Tensor:
        """``[B, H, dof]``: each frame's joints, which must be in the model's joint order."""
        q = state.joint_state.position
        if q.shape[-1] != len(self.model.joint_names):
            raise ValueError(f"trajopt's frames have {q.shape[-1]} joints, the model {len(self.model.joint_names)}")
        return q

    def outside(self, state) -> torch.Tensor:
        """``[B, H]``: how far each frame's CoM lies past the region in metres, negative inside."""
        from cutamp.robots.model import hip_height_percent

        xy = self._com(state)[..., :2]
        bounds = functional_region_bounds(self.sides, hip_height_percent(self.model, self._joints(state)))
        return (xy @ self.sides[0].T - bounds).amax(-1)

    def forward_reference(self, state):
        """``[B, H, 1]``: the cost in plain PyTorch."""
        return com_barrier(self.outside(state)).unsqueeze(-1) * self._weight

    def _kernel(self, state, buffers):
        """``(cost [B, H, 1], outside [B, H])`` by the Warp kernel on ``buffers``, the cost with its gradient."""
        from cutamp.motion.wp_balance import com_cost

        return com_cost(self._com(state), self._joints(state), self._weight, self.sides, self._hip, buffers)

    def forward(self, state):
        return self._kernel(state, self._buffers)[0]


ComOverStanceCostCfg.class_type = ComOverAchievedStanceCost

ZMP_FZ_FLOOR = 1.0
"""Newtons: the least floor force the ZMP cost divides by."""

ZMP_PULL = 1.0
"""The share of the ZMP cost's weight on its pull, relative to the barrier's."""


class ZmpOverAchievedStanceCost(ComOverAchievedStanceCost):
    """cuRobo trajopt cost on each frame's exact ZMP over the CoM cost's region, by the same barrier plus a pull
    from the plan's shallower end posture."""

    def __init__(self, cfg, initial_soles, model, support_tool: int, joint_names, *, heading: float, sides=None):
        if tuple(joint_names) != tuple(model.joint_names):
            raise ValueError("trajopt's joint order is not the model's: the ZMP cost reads the base joints at "
                             f"{model.base} and the hip height by the model's order")
        super().__init__(cfg, initial_soles, model, heading=heading)
        if sides is not None:
            self.sides = sides
        self.support = support_tool
        self.ends_depth = self.sides[0].new_zeros(1)  # the shallower end posture's depth inside the region, metres

    @torch.no_grad()
    def set_ends(self, kin, ends: torch.Tensor):
        """Sets ``ends_depth`` to the shallower end posture's depth inside the region, for ``ends`` ``[2, dof]``."""
        from types import SimpleNamespace

        from curobo.types import JointState

        ends = ends.to(self.sides[0]).reshape(2, -1).contiguous()
        com = kin.compute_kinematics(JointState.from_position(ends)).robot_com.reshape(1, 2, 4)
        state = SimpleNamespace(cuda_robot_model_state=SimpleNamespace(robot_com=com),
                                joint_state=SimpleNamespace(position=ends.reshape(1, 2, -1)))
        # The CoM kernel on a two-frame batch, written in place since a captured CUDA graph reads ``ends_depth``.
        outside = ComOverAchievedStanceCost._kernel(self, state, self._buffers)[1]
        self.ends_depth.copy_(-outside.amax().reshape(1))

    def _floor(self, state):
        """``(origin [B, H, 2], p [B, H, 2], fz [B, H, 1])``: the support frame's origin in the chart, ``F_z (zmp -
        origin)`` and ``F_z``, from RNEA's free base wrench."""
        from cutamp.motion.floor_wrench import base_wrench

        q = state.joint_state.position
        force, moment, pelvis = base_wrench(q[..., self.model.base], state.free_joint_torque[..., self.model.base])
        position, quaternion = self._tools(state)
        origin = position[..., self.support, :]
        rot = torch_quaternion_to_matrix(quaternion[..., self.support, :])
        f, m = ((rot.transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)
                for v in (force, moment + torch.linalg.cross(pelvis - origin, force)))
        p = (rot[..., :2, :2] @ torch.stack([-m[..., 1], m[..., 0]], -1).unsqueeze(-1)).squeeze(-1)
        return origin[..., :2], p, f[..., 2:]

    def zmp(self, state) -> torch.Tensor:
        """``[B, H, 2]``: each frame's ZMP in the world, meaningless where ``F_z <= 0``."""
        origin, p, fz = self._floor(state)
        zmp = origin + p / fz
        return turn(torch.cat((zmp, zmp[..., :1]), -1), self.heading)[..., :2] if self.heading else zmp

    def outside(self, state) -> torch.Tensor:
        """``[B, H]``: how far each frame's ZMP lies past the region in metres, negative inside and outside where
        ``F_z <= 0``."""
        from cutamp.robots.model import hip_height_percent

        origin, p, fz = self._floor(state)
        normals = self.sides[0]
        bounds = functional_region_bounds(self.sides, hip_height_percent(self.model, state.joint_state.position))
        finite = bounds.isfinite()
        room = torch.where(finite, bounds - origin @ normals.T, 0.0)  # 0 on an empty slot keeps the slope finite
        g = torch.where(finite, p @ normals.T - room * fz, -math.inf)
        return g.amax(-1) / fz[..., 0].clamp_min(ZMP_FZ_FLOOR)

    def forward_reference(self, state):
        """``[B, H, 1]``: the cost in plain PyTorch, the barrier plus ``ZMP_PULL`` times the squared metres the ZMP lies
        nearer the side than ``ends_depth``."""
        outside = self.outside(state)
        pull = (outside + self.ends_depth).clamp_min(0).square()
        return (com_barrier(outside) + ZMP_PULL * pull).unsqueeze(-1) * self._weight

    def _kernel(self, state, buffers):
        from cutamp.motion.wp_balance import zmp_cost

        q, (position, quaternion) = state.joint_state.position, self._tools(state)
        return zmp_cost(q, state.free_joint_torque, position, quaternion, self._weight, self.ends_depth, self.sides,
                        self._hip, range(q.shape[-1])[self.model.base], self.support, buffers)

    def violation_reference(self, state) -> torch.Tensor:
        """``[B, H]``: :meth:`violation` in plain PyTorch."""
        return torch.maximum(super().outside(state), self.outside(state)).clamp_min(0)

    def violation(self, state) -> torch.Tensor:
        """``[B, H]``: trajopt's success-test balance constraint, the larger distance in metres of the CoM and the ZMP
        outside the region, zero inside."""
        buffers = self._constraint_buffers
        return torch.maximum(super()._kernel(state, buffers)[1], self._kernel(state, buffers)[1]).clamp_min(0)


def hand_poses(world, q: torch.Tensor, arms, *, heading) -> torch.Tensor:
    """``[N, 4, 4]``: the hand's tool-frame pose at each row of ``q``, on ``arms`` or, for a sequence, on ``arms[i]``
    for the ``i``-th of ``len(arms)`` equal row blocks."""
    arms = (arms,) if isinstance(arms, str) else arms
    state = fk_state(world, q, heading=heading)
    pose = {arm: state.tool_poses.get_link_pose(world.tool_frame_for_arm(arm), make_contiguous=True)
            .get_matrix().reshape(-1, 4, 4) for arm in set(arms)}
    n = len(q) // len(arms)
    return torch.cat([pose[arm][i * n:(i + 1) * n] for i, arm in enumerate(arms)])


def fk_state(world, q_batch: torch.Tensor, kin=None, *, heading):
    """The differentiable kinematics state of ``q_batch`` in the chart of ``heading``, through ``kin`` or
    ``world.kinematics``."""
    kin = world.kinematics if kin is None else kin
    q_batch = q_batch.to(kin.device_cfg.device)
    if q_batch.ndim == 1:
        q_batch = q_batch.unsqueeze(0)
    # The state is already in kin's joint order, so it skips kin.get_active_js.
    return kin.compute_kinematics(world.joint_state(q_batch, heading=heading, kin=kin))


def physical_support_planes(soles_xyyaw: torch.Tensor, sole_box: Tuple[float, float]):
    """Outward unit normals and offsets ``n . p <= b`` of the two-sole hull, ``+inf`` on slots that are not sides."""
    corners = _sole_corners(soles_xyyaw, sole_box)[0].flatten(-3, -2)

    # A directed corner pair's left normal faces inward on a hull side when every corner lies on or left of its line.
    offsets = corners.unsqueeze(-3) - corners.unsqueeze(-2)
    length = offsets.norm(dim=-1)
    tolerance = 8 * torch.finfo(length.dtype).eps * length.amax(dim=(-2, -1), keepdim=True)
    safe_length = torch.where(length > tolerance, length, 1.0)
    inward = torch.stack((-offsets[..., 1], offsets[..., 0]), dim=-1) / safe_length.unsqueeze(-1)
    corner_clearance = (inward.unsqueeze(-2) * offsets.unsqueeze(-3)).sum(dim=-1)
    is_edge = (length > tolerance) & (corner_clearance.amin(dim=-1) >= -tolerance)
    normals = -inward
    bounds = (normals * corners.unsqueeze(-2)).sum(-1).masked_fill(~is_edge, torch.inf)
    bounds = bounds.masked_fill(~is_edge.any(dim=(-2, -1), keepdim=True), torch.nan)
    return normals.flatten(-3, -2), bounds.flatten(-2, -1)


def plane_violations(normals: torch.Tensor, bounds: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """``[N, K]``: how far ``p`` ``[N, 2]`` lies past each plane ``n . p <= b``, ``-inf`` on an infinite bound."""
    return (normals * p.unsqueeze(-2)).sum(-1) - bounds


def margin_from_support_planes(com_xy: torch.Tensor, normals: torch.Tensor, bounds: torch.Tensor):
    """The signed clearance in metres of ``com_xy`` inside the planes, positive inside."""
    return -plane_violations(normals, bounds, com_xy).amax(dim=-1)


def com_zmp_in_support(world, plan_js, *, heading):
    """``(com_xy [T, 2], zmp_xy [T, 2])`` of a plan's frames in the support frame, the ZMP ``+inf`` where the floor
    would have to pull."""
    force, moment, com = world.segment_torques.floor(plan_js, heading=heading)
    zmp = torch.stack([-moment[:, 1], moment[:, 0]], dim=-1) / force[:, 2:]
    return com[:, :2], torch.where(force[:, 2:] > 0, zmp, math.inf)


def support_pose(world) -> torch.Tensor:
    """``[4, 4]``: the support frame (``model.support_link``) in the world."""
    return (fk_state(world, world.q_init, heading=world.locked_heading).tool_poses
            .get_link_pose(world.model.support_link, make_contiguous=True).get_matrix().reshape(4, 4))


def _frame_planes(world, frames, stance):
    """``(normals [T, 64, 2], bounds [T, 64])``: the functional stability region of ``stance`` at each frame's hip
    height."""
    from cutamp.robots.model import hip_height_percent

    s = stance.reshape(2, 3).to(world.q_init)
    hip = hip_height_percent(world.model, frames.position)
    return functional_region_planes(s.expand(len(hip), 2, 3), world.model.sole_box, hip)


def functional_margins(world, frames, stance, *, heading):
    """``(com [T], zmp [T])``: how far inside the functional stability region of ``stance`` each frame's mass centre
    and ZMP lie in metres, the ZMP's ``-inf`` where the floor would have to pull."""
    to_world = support_pose(world)
    com, zmp = com_zmp_in_support(world, frames, heading=heading)
    normals, bounds = _frame_planes(world, frames, stance)

    def margin(xy):
        return margin_from_support_planes(xy @ to_world[:2, :2].T + to_world[:2, 3], normals, bounds)

    pushes = zmp.isfinite().all(-1)
    return margin(com), torch.where(pushes, margin(torch.where(pushes[:, None], zmp, 0.0)), -math.inf)


DIRECT_ZMP_SWING = 0.006
"""Metres a direct path's ZMP may come nearer the region's side than its shallower end posture's mass centre."""


def least_balanced_time_scale(world, frames, stance, *, heading) -> float:
    """The least factor ``s >= 1`` by which ``frames``' duration must grow for every frame's ZMP to lie inside the
    region and within ``DIRECT_ZMP_SWING`` of the shallower end's depth, ``inf`` if none does."""
    from curobo.types import JointState

    still = JointState(position=frames.position, velocity=torch.zeros_like(frames.velocity),
                       acceleration=torch.zeros_like(frames.acceleration), joint_names=frames.joint_names)
    (F1, M1, _), (F0, M0, _) = (world.segment_torques.floor(js, heading=heading) for js in (frames, still))
    X = support_pose(world).double()
    normals, bounds = (x.double() for x in _frame_planes(world, frames, stance))

    def rows(F, M):  # [T, sides + 1], each <= 0 inside: F_z (n . zmp - b) per side, then -F_z
        F, M = F.double(), M.double()
        pushed = torch.stack([-M[:, 1], M[:, 0]], -1) @ X[:2, :2].T  # F_z times the ZMP, turned into the world frame
        side = (normals * pushed[:, None, :]).sum(-1) - (bounds - (normals * X[:2, 3]).sum(-1)) * F[:, 2:]
        return torch.cat([torch.where(bounds.isfinite(), side, -1.0), -F[:, 2:]], -1)

    g0, g1 = rows(F0, M0), rows(F1, M1)
    past = torch.where(bounds.isfinite(), g0[:, :-1] / F0[:, 2:].double(), -math.inf)  # metres past each side
    ends = -past[[0, -1]].amax()  # the shallower end's standing depth
    inward = (ends - DIRECT_ZMP_SWING).clamp(min=0.0)
    g0[:, :-1] += torch.where(bounds.isfinite(), inward * F0[:, 2:].double(), 0.0)
    g1[:, :-1] += torch.where(bounds.isfinite(), inward * F1[:, 2:].double(), 0.0)
    if bool((g0 > 0).any()):
        return math.inf
    u = torch.where(g1 > 0, -g0 / (g1 - g0), 1.0).clamp(max=1.0)  # the root of g0 + (g1 - g0) u where g1 > 0
    return float(1.0 / u.min().sqrt())


def functional_stability_penalties(
    world,
    particles: "dict[str, torch.Tensor]",
    achieved_stances: "dict[str, torch.Tensor]",
) -> "dict[str, torch.Tensor]":
    """``{name: [B]}``: each posture's differentiable CoM barrier penalty against its stance's functional stability
    region at its hip height."""
    from cutamp.robots.model import hip_height_percent

    conf_names = [
        p for p in particles
        if p.startswith(("left_q", "right_q", "q")) and particles[p].ndim == 2
    ]
    # One FK for all confs on their own site.
    qs = [particles[name] for name in conf_names]
    q_all = torch.cat(qs)
    headings = torch.cat([particles[chart_key(name)] for name in conf_names])
    com_world = fk_state(world, q_all, world.site_kinematics("com"), heading=headings).robot_com[..., :3].reshape(-1, 3)
    soles = torch.cat([achieved_stances[name] for name in conf_names])
    n, b = functional_region_planes(soles, world.model.sole_box, hip_height_percent(world.model, q_all))
    pen = com_barrier(-margin_from_support_planes(com_world[..., :2], n, b))
    return dict(zip(conf_names, pen.split([q.shape[0] for q in qs])))


@lru_cache(maxsize=None)
def _corner_signs(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """``[4, 2]``: the signs of a rectangle's corners along its axes, cached per device and dtype for CUDA graphs."""
    return torch.tensor([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]], device=device, dtype=dtype)


def _sole_corners(soles: torch.Tensor, sole_box: Tuple[float, float]):
    """``[N, 2, 4, 2]``: each sole's ``sole_box`` corners, with the soles' forward and left axes ``[N, 2, 2]``."""
    c, s = torch.cos(soles[..., 2]), torch.sin(soles[..., 2])
    ex, ey = torch.stack([c, s], -1), torch.stack([-s, c], -1)
    sg = _corner_signs(soles.device, soles.dtype)
    return (soles[..., None, :2] + sg[:, 0, None] * (sole_box[0] / 2) * ex[..., None, :]
            + sg[:, 1, None] * (sole_box[1] / 2) * ey[..., None, :]), ex, ey


def physical_support_centroid(soles_xyyaw: torch.Tensor, sole_box: Tuple[float, float]) -> torch.Tensor:
    """The area centroid of the two soles' convex hull, in world XY."""
    vertices = _sole_corners(soles_xyyaw, sole_box)[0].flatten(-3, -2)
    origin = vertices.mean(-2)
    v = vertices - origin.unsqueeze(-2)
    a, b = v.unsqueeze(-2), v.unsqueeze(-3)
    delta = b - a
    length = delta.norm(dim=-1)
    tol = 8 * torch.finfo(v.dtype).eps * length.amax(dim=(-1, -2), keepdim=True)
    distinct = ~(length <= tol).tril(-1).any(-1)
    unit = delta / torch.where(length > tol, length, 1.0).unsqueeze(-1)
    inward = torch.stack((-unit[..., 1], unit[..., 0]), dim=-1)
    # [i,j,k] tests corner k against directed segment i→j.
    side = (inward.unsqueeze(-2) * delta.unsqueeze(-3)).sum(-1)
    along = (unit.unsqueeze(-2) * delta.unsqueeze(-3)).sum(-1)
    eps = tol.unsqueeze(-1)
    between = (side.abs() <= eps) & (along > eps) & (along < length.unsqueeze(-1) - eps)
    edges = (length > tol) & distinct.unsqueeze(-1) & distinct.unsqueeze(-2)
    edges &= (side.amin(dim=-1) >= -tol) & ~between.any(-1)
    cross = (a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]).masked_fill(~edges, 0.0)
    numerator = ((a + b) * cross.unsqueeze(-1)).sum(dim=(-2, -3))
    return origin + numerator / (3 * cross.sum(dim=(-1, -2), keepdim=False).unsqueeze(-1))


# Shares of the way to the support's edge people move their centre of pressure at 0, 10, ..., 100% hip height, from
# Sugama, Tonoike and Seo 2020 (Hum. Factors Man. 30(3):195-203), Fig. 5.
FUNCTIONAL_LIMIT_FORWARD = (0.187, 0.304, 0.363, 0.360, 0.420, 0.424, 0.451, 0.444, 0.457, 0.441, 0.407)
FUNCTIONAL_LIMIT_SIDEWAYS = (0.4485, 0.5195, 0.4965, 0.4935, 0.4995, 0.521, 0.5665, 0.6375, 0.6855, 0.6725, 0.678)
FUNCTIONAL_LIMIT_BACKWARD = (0.595, 0.565, 0.571, 0.599, 0.572, 0.570, 0.616, 0.650, 0.621, 0.628, 0.610)


_FUNCTIONAL_TABLES: dict = {}


def _functional_table(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """``[11, 3]``: the limits forward, sideways and backward at 0, 10, ..., 100% hip height, cached per device and
    dtype for captured graphs."""
    key = (device, dtype)
    if key not in _FUNCTIONAL_TABLES:
        _FUNCTIONAL_TABLES[key] = torch.tensor(
            [FUNCTIONAL_LIMIT_FORWARD, FUNCTIONAL_LIMIT_SIDEWAYS, FUNCTIONAL_LIMIT_BACKWARD], device=device,
            dtype=dtype).T.contiguous()
    return _FUNCTIONAL_TABLES[key]


def functional_limits(hip_percent: torch.Tensor) -> torch.Tensor:
    """``[..., 3]``: the functional stability limits forward, sideways and backward at hip heights ``hip_percent``,
    linear between the table's heights, with a non-finite height read as upright."""
    table = _functional_table(hip_percent.device, hip_percent.dtype)
    hip_percent = torch.nan_to_num(hip_percent, nan=100.0, posinf=100.0, neginf=100.0)
    x = (hip_percent / 10).clamp(0, 10)
    low = x.detach().floor().clamp(max=9).long()
    t = (x - low).unsqueeze(-1)
    return table[low] * (1 - t) + table[low + 1] * t


def functional_region_planes(soles: torch.Tensor, sole_box: Tuple[float, float], hip_percent: torch.Tensor):
    """``(n [..., 64, 2], b [..., 64])``: the functional stability region on ``soles`` at hip height ``hip_percent``,
    the soles' hull with each side pulled toward its centroid to the limit for the way it faces."""
    sides = functional_region_sides(soles, sole_box)
    return sides[0], functional_region_bounds(sides, hip_percent)


def functional_region_sides(soles: torch.Tensor, sole_box: Tuple[float, float]):
    """The part of :func:`functional_region_planes` that the hip height does not change: the hull's planes, each
    side's value at the centroid and reach, and which limits its direction blends."""
    normals, bounds = physical_support_planes(soles, sole_box)
    centre = physical_support_centroid(soles, sole_box)
    with torch.no_grad():  # which way a side faces, not differentiated
        heading = stance_heading(soles[..., 2])
        ahead = torch.stack((heading.cos(), heading.sin()), -1).unsqueeze(-2)
        across = torch.stack((-heading.sin(), heading.cos()), -1).unsqueeze(-2)
        degrees = torch.rad2deg(torch.atan2((normals * across).sum(-1).abs(), (normals * ahead).sum(-1)))  # 0 ahead
    to_side = ((degrees - 30) / 30).clamp(0, 1)
    to_back = ((degrees - 120) / 30).clamp(0, 1)
    at_centre = (normals * centre.unsqueeze(-2)).sum(-1)
    reach = torch.where(bounds.isfinite(), bounds, at_centre) - at_centre
    return normals, bounds, at_centre, reach, degrees <= 60, to_side, to_back


def functional_region_bounds(sides, hip_percent: torch.Tensor) -> torch.Tensor:
    """``b [..., 64]``: the functional stability region's bounds at hip heights ``hip_percent`` on the planes of
    ``sides``."""
    _, bounds, at_centre, reach, front, to_side, to_back = sides
    forward, sideways, backward = (limit.unsqueeze(-1) for limit in functional_limits(hip_percent).unbind(-1))
    share = torch.where(front, forward + to_side * (sideways - forward), sideways + to_back * (backward - sideways))
    # An empty slot's +inf is put back after the product so that the slope stays finite.
    return torch.where(bounds.isfinite(), at_centre + share * reach, bounds)


def support_region_sides(normals: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
    """``bounds`` with ``+inf`` on every plane of ``(normals, bounds)`` that does not touch the region along a segment
    of positive length."""
    finite = bounds.isfinite()
    b = torch.where(finite, bounds, 0.0)
    eps = 8 * torch.finfo(normals.dtype).eps
    tol = eps * b.abs().amax(-1, keepdim=True)                                       # [..., 1], metres
    n_k, n_j = normals.unsqueeze(-2), normals.unsqueeze(-3)                          # [..., K, 1, 2], [..., 1, K, 2]
    cross = n_k[..., 0] * n_j[..., 1] - n_k[..., 1] * n_j[..., 0]                   # [..., K, K]: d_k . n_j
    room = bounds.unsqueeze(-2) - b.unsqueeze(-1) * (n_k * n_j).sum(-1)              # +inf where plane j has no bound
    parallel = cross.abs() <= eps
    t = room / torch.where(parallel, 1.0, cross)
    hi = torch.where(cross > eps, t, torch.inf).amin(-1)
    lo = torch.where(cross < -eps, t, -torch.inf).amax(-1)
    shut = (parallel & (room < -tol.unsqueeze(-1))).any(-1)
    return torch.where(finite & ~shut & (hi - lo > tol), bounds, torch.inf)
