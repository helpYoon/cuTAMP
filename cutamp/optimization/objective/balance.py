"""Where the centre of mass may be: the support regions of a stance, and every balance check on them.

Two regions of the two soles where they stand (``soles``: left then right, (x, y, yaw) in the world):

* the physical support region (:func:`physical_support_planes`): the soles' hull;
* the functional stability region (paper §III-C a, Eq. 8; :func:`functional_region_planes`): the hull with each side
  pulled toward its centre to the human limit for the posture's hip height. It is the only region balance is held to:
  the planner's balance constraint (:func:`functional_stability_penalties`), its IK projection, the reach map, trajopt's
  costs on the CoM and the ZMP (:class:`ComOverAchievedStanceCost`, :class:`ZmpOverAchievedStanceCost`) and cuRobo's
  success test, the arm-motion check (the balance gate, :func:`functional_margins`), step validation's hold check and
  the reported margins read it, each posture or frame at its own hip height.

The constraint and the trajopt cost share one barrier (:func:`com_barrier`): zero more than ``COM_INSIDE_MARGIN``
inside the region, so an optimizer steers away from the edge instead of bouncing off it. Trajopt's ZMP cost adds a pull
that is not zero anywhere nearer the side than the plan's shallower end posture stands (``ZMP_PULL``).

Requires the runtime kinematics built with ``compute_com=True`` so ``robot_com`` is populated;
``floor_wrench.install_floor_wrench`` turns ``Kinematics.compute_com`` on in trajopt's transitions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple, Type

import torch

from curobo._src.cost.cost_base import BaseCost
from curobo._src.cost.cost_base_cfg import BaseCostCfg
from curobo._src.geom.transform import torch_quaternion_to_matrix

from cutamp.motion.floor_wrench import turn, turn_quaternion
from cutamp.stepping.chart import heading_of, into_chart
from cutamp.stepping.stance import stance_heading


# --- The CoM penalty's barrier and the balance tolerances ---
COM_INSIDE_MARGIN = 0.02             # inside-edge soft-barrier band width, meters
COM_INSIDE_WEIGHT = 1.0              # inside-barrier scale vs the outside quadratic
COM_TOL = COM_INSIDE_WEIGHT * COM_INSIDE_MARGIN**2  # on-boundary penalty, 4e-4
# How far a planted sole may leave the stance, the hand's IK tolerances: the kinematic
# constraint holds every conf to them (scripts/utils.py), and the balance gate every trajectory frame.
SOLE_POS_TOL = 0.005                 # meters
SOLE_ROT_TOL = 0.05                  # radians


def soles_planted(pos_err: torch.Tensor, rot_err: torch.Tensor, pos_tol: float = SOLE_POS_TOL,
                  rot_tol: float = SOLE_ROT_TOL) -> torch.Tensor:
    """Elementwise: a sole's pose error against the stance within ``pos_tol`` and ``rot_tol``. At the tolerance
    passes, as the constraint checker accepts a value at its tolerance; a NaN error fails."""
    return (pos_err <= pos_tol) & (rot_err <= rot_tol)


@dataclass
class ComOverStanceCostCfg(BaseCostCfg):
    class_type: Type = None  # set after ComOverAchievedStanceCost's definition below


def com_barrier(outside: torch.Tensor) -> torch.Tensor:
    """The balance penalty of a CoM ``outside`` metres past the nearest side of its region (negative inside): the
    outside quadratic plus, ``COM_INSIDE_WEIGHT`` times, the inside barrier that starts ``COM_INSIDE_MARGIN`` before
    the side. Zero deeper inside than that; ``COM_TOL`` on the side."""
    return outside.clamp_min(0).square() + COM_INSIDE_WEIGHT * (outside + COM_INSIDE_MARGIN).clamp_min(0).square()


class ComOverAchievedStanceCost(BaseCost):
    """cuRobo trajopt cost on the CoM over the functional stability region (:func:`functional_region_planes`) of the
    stance the robot stands on, each frame at its own hip height, by :func:`com_barrier`: the rule
    :func:`functional_stability_penalties` holds the planner's postures to, so a motion between two postures keeps its
    CoM pushed inside the region they are held to. ``sides`` is the stance's part of that region
    (:func:`functional_region_sides` of ``initial_soles``, ``[2, 3]`` on the rollout's device), in buffers that can
    follow each validated landing; ``forward`` adds only the hip height's part. ``model`` gives the sole box and the hip
    height of a frame's joints (``model.joint_names``' order). ``heading`` is the chart trajopt's kinematics lock their
    heading joint at (:mod:`cutamp.stepping.chart`; 0 on a robot without one): the region and the mass centre are
    read in that chart, where the base joints' own wrench is (:class:`ZmpOverAchievedStanceCost`).

    ``forward`` is what trajopt runs: a Warp kernel with a hand-written gradient
    (``cutamp.motion.wp_balance.com_cost``). ``forward_reference`` is the same cost in plain PyTorch, which the kernel
    is held to (test_wp_balance.py)."""

    def __init__(self, cfg, initial_soles, model, *, heading: float):
        from cutamp.motion.wp_balance import hip_constants

        super().__init__(cfg)
        self.model, self.heading = model, float(heading)
        self.sides = functional_region_sides(into_chart(initial_soles, self.heading), model.sole_box)
        self._hip = hip_constants(model)
        # The kernels' outputs and gradients, per [batch, horizon]: the cost's, and the success test's constraint's
        # own, so that a constraint read between a cost and its backward leaves that cost's gradient alone.
        self._buffers, self._constraint_buffers = {}, {}

    def set_stance(self, soles):
        # An already captured cuRobo CUDA graph reads these same tensor addresses.
        soles = into_chart(soles.to(self.sides[0]), self.heading)
        for buffer, value in zip(self.sides, functional_region_sides(soles, self.model.sole_box)):
            buffer.copy_(value)

    def _com(self, state) -> torch.Tensor:
        """``[B, H, 4]``: each frame's mass centre (and mass) in the chart."""
        com = state.cuda_robot_model_state.robot_com
        return torch.cat((turn(com[..., :3], -self.heading), com[..., 3:]), -1) if self.heading else com

    def _tools(self, state):
        """``(position [B, H, T, 3], quaternion [B, H, T, 4])``: each frame's tool poses in the chart."""
        pose = state.cuda_robot_model_state.tool_poses
        if not self.heading:
            return pose.position, pose.quaternion
        return turn(pose.position, -self.heading), turn_quaternion(pose.quaternion, -self.heading)

    def outside(self, state) -> torch.Tensor:
        """``[B, H]``: how far each frame's CoM lies past the region, in metres (negative inside)."""
        from cutamp.robots.model import hip_height_percent

        xy = self._com(state)[..., :2]
        q = state.joint_state.position
        if q.shape[-1] != len(self.model.joint_names):  # hip_height_percent reads q by the model's joint order
            raise ValueError(f"trajopt's frames have {q.shape[-1]} joints, the model {len(self.model.joint_names)}")
        bounds = functional_region_bounds(self.sides, hip_height_percent(self.model, q))
        return (xy @ self.sides[0].T - bounds).amax(-1)

    def forward_reference(self, state):
        """``[B, H, 1]``: the cost in plain PyTorch."""
        return com_barrier(self.outside(state)).unsqueeze(-1) * self._weight

    def _kernel(self, state, buffers):
        """``(cost [B, H, 1], outside [B, H])`` by the Warp kernel, on ``buffers``: ``forward_reference`` with its
        gradient, and ``outside`` without one."""
        from cutamp.motion.wp_balance import com_cost

        q = state.joint_state.position
        if q.shape[-1] != len(self.model.joint_names):  # the hip height is read from q by the model's joint order
            raise ValueError(f"trajopt's frames have {q.shape[-1]} joints, the model {len(self.model.joint_names)}")
        return com_cost(self._com(state), q, self._weight, self.sides, self._hip, buffers)

    def forward(self, state):
        return self._kernel(state, self._buffers)[0]


ComOverStanceCostCfg.class_type = ComOverAchievedStanceCost

ZMP_FZ_FLOOR = 1.0
"""Newtons: the least floor force the ZMP cost divides by (:meth:`ZmpOverAchievedStanceCost.outside`). A numerical
choice, not a balance limit: a standing robot's is its weight (hundreds of newtons), and below it the cost only has to
read the frame as outside, which it does at any positive divisor."""

ZMP_PULL = 1.0
"""The share of the ZMP cost's weight on its pull (:meth:`ZmpOverAchievedStanceCost.forward_reference`): 1, the
barrier's own weight. On the T2 benchmark at seed 1 (19 scenes, the same 19 plans; 18 of their 147 arm segments are
cuRobo's) the ZMP of cuRobo's motions came a median 7.9 mm and at most 15.8 mm nearer the side than either end
posture, and their shallowest frame lay 28.3 mm inside the region; under the pull this replaced (0.1 of the weight,
measured from the stance's centroid) 11.8, 41.2 and 3.2 mm, between the same postures. Measured from the centroid the
pull could not be stronger: at 0.3 and at 1.0 the T1's reach from home to the floor (test_t1_motion.py's, 8 goals whose
mass centre stands 1 to 17 mm inside) planned to none. Every frame near such a goal paid, so the optimizer reached it
late and braked harder, and the ZMP left the region in the last fifth of each motion. Measured from the shallower end
that reach plans to 4 of the 8, against 2 with no pull."""


class ZmpOverAchievedStanceCost(ComOverAchievedStanceCost):
    """cuRobo trajopt cost on the exact ZMP over the region :class:`ComOverAchievedStanceCost` holds the CoM to (the
    stance's functional stability region, each frame at its own hip height), by the same barrier plus a pull that
    acts wherever the ZMP is nearer the side than the plan's shallower end posture stands (:meth:`forward_reference`,
    :meth:`set_ends`). The ZMP is
    :func:`com_zmp_in_support`'s, the multibody one: the floor's wrench is RNEA's first-pass base wrench
    (``state.free_joint_torque``, kept with its gradient by ``_curobo_internals.set_external_wrench_fn``), its moment
    taken about the support frame (tool ``support_tool`` of trajopt's FK), and the ZMP is ``(-M_y, M_x) / F_z`` on that
    frame's sole plane. A frame whose ``F_z`` is not positive has no ZMP (the soles would lift) and is outside.
    ``joint_names`` is trajopt's joint order, which must be the model's: the wrench is read from the base joints'
    columns (``model.base``) and the hip height by the model's order.

    ``forward`` and ``violation`` are what trajopt runs, on Warp kernels (``cutamp.motion.wp_balance.zmp_cost``);
    ``forward_reference`` and ``violation_reference`` are the same in plain PyTorch."""

    def __init__(self, cfg, initial_soles, model, support_tool: int, joint_names, *, heading: float):
        if tuple(joint_names) != tuple(model.joint_names):
            raise ValueError("trajopt's joint order is not the model's: the ZMP cost reads the base joints at "
                             f"{model.base} and the hip height by the model's order")
        super().__init__(cfg, initial_soles, model, heading=heading)
        self.support = support_tool
        self.ends_depth = self.sides[0].new_zeros(1)  # metres, :meth:`set_ends`; 0 until a plan gives its ends

    @torch.no_grad()
    def set_ends(self, kin, ends: torch.Tensor):
        """Before a plan between the two postures ``ends`` ``[2, dof]`` (the model's joint order): the pull starts at
        the depth of the shallower one's mass centre inside the region, in metres (negative outside), each at its own
        hip height. ``kin`` is a kinematics in trajopt's chart that gives the mass centre (the planner's)."""
        from types import SimpleNamespace

        from curobo.types import JointState

        ends = ends.to(self.sides[0]).reshape(2, -1).contiguous()
        com = kin.compute_kinematics(JointState.from_position(ends)).robot_com.reshape(1, 2, 4)
        state = SimpleNamespace(cuda_robot_model_state=SimpleNamespace(robot_com=com),
                                joint_state=SimpleNamespace(position=ends.reshape(1, 2, -1)))
        # By the CoM cost's kernel, as one batch of two frames (its own buffers: no rollout has that shape). An already
        # captured cuRobo CUDA graph reads this same tensor address.
        outside = ComOverAchievedStanceCost._kernel(self, state, self._buffers)[1]
        self.ends_depth.copy_(-outside.amax().reshape(1))

    def _floor(self, state):
        """``(origin [B, H, 2], p [B, H, 2], fz [B, H, 1])``: the support frame's origin in the chart, ``F_z (zmp -
        origin)`` and ``F_z``, from RNEA's free base wrench, its moment about the support origin in that frame."""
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
        """``[B, H, 2]``: each frame's ZMP in the world (meaningless where ``F_z <= 0``)."""
        origin, p, fz = self._floor(state)
        zmp = origin + p / fz
        return turn(torch.cat((zmp, zmp[..., :1]), -1), self.heading)[..., :2] if self.heading else zmp

    def outside(self, state) -> torch.Tensor:
        """``[B, H]``: how far each frame's ZMP lies past the region, in metres (negative inside). Per side ``n . p <=
        b``, ``g = n . F_z (zmp - o) - (b - n . o) F_z`` (``o`` the support origin) is linear in the wrench, and the
        largest ``g`` over ``F_z`` is the distance past the region when ``F_z`` is at least ``ZMP_FZ_FLOOR``. When
        ``F_z <= 0`` some side's ``g`` is not negative (no point lies strictly outside every side of a bounded
        region), so the frame reads as outside."""
        from cutamp.robots.model import hip_height_percent

        origin, p, fz = self._floor(state)
        normals = self.sides[0]
        bounds = functional_region_bounds(self.sides, hip_height_percent(self.model, state.joint_state.position))
        finite = bounds.isfinite()
        room = torch.where(finite, bounds - origin @ normals.T, 0.0)  # 0, not inf, keeps the slope finite
        g = torch.where(finite, p @ normals.T - room * fz, -math.inf)
        return g.amax(-1) / fz[..., 0].clamp_min(ZMP_FZ_FLOOR)

    def forward_reference(self, state):
        """``[B, H, 1]``: the cost in plain PyTorch: the barrier (:func:`com_barrier`) plus, ``ZMP_PULL`` times, the
        square of the metres the ZMP lies nearer the side than the plan's shallower end posture stands
        (``ends_depth``, :meth:`set_ends`). The barrier alone is zero deeper than its band, so a motion's ZMP was free
        to swing out to the band; this term grows from that end's depth to the side and past it. Both end postures
        stand at least that deep, and the region is convex, so a motion needs no frame nearer the side: the term
        prices only what the motion adds. Standing at either end is free, so nothing is gained by reaching a shallow
        goal late (a pull measured from the stance's centre paid for every frame near such a goal: the optimizer
        reached it late, braked harder, and the ZMP left the region at the end)."""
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
        """``[B, H]``: trajopt's success test's balance constraint (``_curobo_internals.add_success_constraint``):
        zero while both the CoM and the ZMP are inside the region, else the distance, in metres, of whichever lies
        further outside; NaN on a frame whose mass centre or floor wrench is not a number, which fails the test. By
        the two costs' kernels, so it carries no gradient (the success test takes none)."""
        buffers = self._constraint_buffers
        return torch.maximum(super()._kernel(state, buffers)[1], self._kernel(state, buffers)[1]).clamp_min(0)


def hand_poses(world, q: torch.Tensor, arms, *, heading) -> torch.Tensor:
    """``[N, 4, 4]``: the hand's tool-frame pose (``*_base_link``, whose +x is the approach) at each conf of ``q``
    ``[N, dof]`` (the model's joint order, each in the chart of ``heading``), by one FK on ``world.kinematics``: every row on ``arms`` if a ``str``, else
    the rows in ``len(arms)`` equal blocks, block ``i`` on ``arms[i]``. ``get_matrix`` builds a new tensor, so the next
    FK call cannot overwrite it."""
    arms = (arms,) if isinstance(arms, str) else arms
    state = fk_state(world, q, heading=heading)
    pose = {arm: state.tool_poses.get_link_pose(world.tool_frame_for_arm(arm), make_contiguous=True)
            .get_matrix().reshape(-1, 4, 4) for arm in set(arms)}
    n = len(q) // len(arms)
    return torch.cat([pose[arm][i * n:(i + 1) * n] for i, arm in enumerate(arms)])


def fk_state(world, q_batch: torch.Tensor, kin=None, *, heading):
    """FK ``q_batch`` (``[B, full_dof]`` or ``[full_dof]``, each posture in the chart of ``heading``, ``[B]`` or a
    number) through ``kin`` (default ``world.kinematics``); return its kinematics state. Differentiable through
    cuRobo's FK chain."""
    kin = world.kinematics if kin is None else kin
    q_batch = q_batch.to(kin.device_cfg.device)
    if q_batch.ndim == 1:
        q_batch = q_batch.unsqueeze(0)
    # No kin.get_active_js(js): the state is already in kin's order, and the reorder index is a blocking H2D copy.
    return kin.compute_kinematics(world.joint_state(q_batch, heading=heading, kin=kin))


def physical_support_planes(soles_xyyaw: torch.Tensor, sole_box: Tuple[float, float]):
    """Return outward unit normals and offsets of the two-sole hull, for n·p <= b.

    All directed corner pairs occupy fixed slots. Nonfacets have infinite
    offsets so the same batched reduction works for any relative sole pose.
    """
    corners = _sole_corners(soles_xyyaw, sole_box)[0].flatten(-3, -2)

    # For each directed corner pair (i, j), its left normal is an inward
    # facet normal exactly when all eight corners lie on or left of its line.
    # Testing fixed-size tensors keeps the CUDA path batched and capture-safe.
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


def margin_from_support_planes(com_xy: torch.Tensor, normals: torch.Tensor, bounds: torch.Tensor):
    """Signed clearance in metres. A single fixed stance broadcasts over many CoM positions."""
    return (bounds - (normals * com_xy.unsqueeze(-2)).sum(-1)).amin(dim=-1)


def com_zmp_in_support(world, plan_js, *, heading):
    """``(com_xy [T, 2], zmp_xy [T, 2])`` of a plan's frames (position, velocity and acceleration, by joint name,
    in the chart of ``heading``) in the support frame, about its origin (the home mid-sole) and on the sole plane (test_t1_support.py).

    The ZMP is the multibody one, exact: the floor's wrench on the robot is RNEA's first-pass base wrench
    (``world.segment_torques.floor``), so with its moment about the origin, the ZMP is (-M_y, M_x) / F_z. That counts
    every link's acceleration and spin; a trunk swinging above the hips moves it centimetres past the CoM alone's
    cart-table ZMP.

    The floor can only push. A frame whose F_z is not positive would need it to pull: the soles would leave the floor
    and there is no ZMP, so that frame's is +inf, outside every support region."""
    force, moment, com = world.segment_torques.floor(plan_js, heading=heading)
    zmp = torch.stack([-moment[:, 1], moment[:, 0]], dim=-1) / force[:, 2:]
    return com[:, :2], torch.where(force[:, 2:] > 0, zmp, math.inf)


def support_pose(world) -> torch.Tensor:
    """``[4, 4]``: the support frame (``model.support.link``) in the world. The frame hangs from the world itself,
    above every joint, so the posture the FK is given does not matter: the start's numbers go in as a posture of
    whatever heading ``world``'s kinematics are locked at."""
    return (fk_state(world, world.q_init, heading=world.locked_heading).tool_poses
            .get_link_pose(world.model.support.link, make_contiguous=True).get_matrix().reshape(4, 4))


def functional_margins(world, frames, stance, *, heading):
    """``(com [T], zmp [T])``: how far inside the functional stability region of ``stance`` (``[2, 3]``, left then
    right sole as x, y, yaw) each frame's mass centre and exact ZMP lie, in metres (negative outside), each frame at
    its own hip height. ``frames`` is a plan's frames in the model's joint order (position, velocity, acceleration
    ``[T, n]``, ``motion_solver._model_frames``), in the chart of ``heading``; the ZMP is :func:`com_zmp_in_support`'s, and a frame whose floor
    would have to pull has none: its margin is ``-inf``."""
    from cutamp.robots.model import hip_height_percent

    s = stance.reshape(2, 3).to(world.q_init)
    to_world = support_pose(world)
    com, zmp = com_zmp_in_support(world, frames, heading=heading)
    hip = hip_height_percent(world.model, frames.position)
    normals, bounds = functional_region_planes(s.expand(len(hip), 2, 3), world.model.sole_box, hip)

    def margin(xy):
        return margin_from_support_planes(xy @ to_world[:2, :2].T + to_world[:2, 3], normals, bounds)

    pushes = zmp.isfinite().all(-1)
    return margin(com), torch.where(pushes, margin(torch.where(pushes[:, None], zmp, 0.0)), -math.inf)


DIRECT_ZMP_SWING = 0.006
"""Metres a direct path's ZMP may come nearer the region's side than the mass centre of its shallower end posture
(:func:`least_balanced_time_scale`'s ``swing``): what trajopt's ZMP cost leaves on the same moves. The 86 short hand
moves (insert, lift, back-out) of the T2 benchmark at seed 1, planned by cuRobo under ``ZMP_PULL``, came at most
5.7 mm nearer (median 2.0); as direct paths in their 0.5 s, up to 21.5 mm. A direct path has no cost to trade its
duration against, and with both ends as deep as each other no duration brings the swing to zero (user, 2026-12-11:
"Match curobo")."""


def least_balanced_time_scale(world, frames, stance, *, heading, swing: float | None = None) -> float:
    """The least factor ``s >= 1`` by which ``frames``' duration must grow, the same path at the same points, for
    every frame's exact ZMP to lie inside the functional stability region of ``stance`` at its hip height, in closed
    form (``frames``, ``stance`` as for :func:`functional_margins`): 1.0 when it already does, inf when no ``s`` does
    (a frame's mass centre outside: standing still, a robot's ZMP is its mass centre).

    Slowed by ``s``, a path's velocities divide by ``s`` and its accelerations by ``s^2``, so RNEA's first pass, and
    with it the floor's wrench (``SegmentTorques.floor``), is ``w0 + (w1 - w0) u`` at ``u = 1 / s^2``: ``w1`` at the
    frames' own timing, ``w0`` standing still. Each region side's ``n . zmp <= b``, times ``F_z > 0``, is linear in the
    wrench, so in ``u``, and so is ``F_z > 0`` itself; the largest ``u <= 1`` meeting every one is the answer. The
    frames are judged where they are: a path built at another duration samples other points of it.

    Given ``swing`` (metres), every frame's ZMP must also lie no more than ``swing`` nearer a side than the standing
    ZMP (the mass centre) of the shallower of the first and last frames does: each side is moved inward by that depth
    less ``swing`` (never outward), which keeps the rows linear in ``u``."""
    from curobo.types import JointState

    from cutamp.robots.model import hip_height_percent

    still = JointState(position=frames.position, velocity=torch.zeros_like(frames.velocity),
                       acceleration=torch.zeros_like(frames.acceleration), joint_names=frames.joint_names)
    (F1, M1, _), (F0, M0, _) = (world.segment_torques.floor(js, heading=heading) for js in (frames, still))
    s = stance.reshape(2, 3).to(world.q_init)
    X = support_pose(world).double()
    hip = hip_height_percent(world.model, frames.position)
    normals, bounds = functional_region_planes(s.expand(len(hip), 2, 3), world.model.sole_box, hip)
    normals, bounds = normals.double(), bounds.double()

    def rows(F, M):  # [T, sides + 1], each <= 0 inside: F_z (n . zmp - b) for every side (the world frame), and -F_z
        F, M = F.double(), M.double()
        pushed = torch.stack([-M[:, 1], M[:, 0]], -1) @ X[:2, :2].T  # F_z times the ZMP, turned into the world frame
        side = (normals * pushed[:, None, :]).sum(-1) - (bounds - (normals * X[:2, 3]).sum(-1)) * F[:, 2:]
        return torch.cat([torch.where(bounds.isfinite(), side, -1.0), -F[:, 2:]], -1)

    g0, g1 = rows(F0, M0), rows(F1, M1)
    if swing is not None:
        past = torch.where(bounds.isfinite(), g0[:, :-1] / F0[:, 2:].double(), -math.inf)  # metres past each side
        ends = -past[[0, -1]].amax()  # the shallower end's standing depth
        inward = (ends - swing).clamp(min=0.0)
        g0[:, :-1] += torch.where(bounds.isfinite(), inward * F0[:, 2:].double(), 0.0)
        g1[:, :-1] += torch.where(bounds.isfinite(), inward * F1[:, 2:].double(), 0.0)
    if bool((g0 > 0).any()):
        return math.inf
    u = torch.where(g1 > 0, -g0 / (g1 - g0), 1.0).clamp(max=1.0)  # g1 > 0 >= g0: the root of g0 + (g1 - g0) u
    return float(1.0 / u.min().sqrt())


def functional_stability_penalties(
    world,
    particles: "dict[str, torch.Tensor]",
    achieved_stances: "dict[str, torch.Tensor]",
) -> "dict[str, torch.Tensor]":
    """Per posture, the differentiable balance penalty (:func:`com_barrier`) of its CoM against the functional
    stability region (:func:`functional_region_planes`) of the stance it stands on, at its own hip height.

    For every posture in ``particles`` (a name starting with ``left_q``, ``right_q`` or ``q``, ``[B, full_dof]``)
    and its stance in ``achieved_stances`` (same name, ``[B, 2, 3]``), read in its chart
    (:func:`cutamp.stepping.chart.heading_of`), from one batched FK on the world's
    ``site_kinematics("com")``. Returns ``{name: [B]}`` in m², differentiable through cuRobo's FK chain; other
    particles (poses, grasps) are skipped, and no posture gives an empty dict.

    Used by the ``FunctionalStability`` constraint (via :meth:`CostFunction.functional_stability_constraint`), once per
    evaluation.
    """
    from cutamp.robots.model import hip_height_percent

    conf_names = [
        p for p in particles
        if p.startswith(("left_q", "right_q", "q")) and particles[p].ndim == 2
    ]
    if not conf_names:
        return {}
    # One FK for all confs, on its own site (TAMPWorld.site_kinematics).
    qs = [particles[name] for name in conf_names]
    q_all = torch.cat(qs)
    headings = torch.cat([heading_of(world.model, particles, name) for name in conf_names])
    com_world = fk_state(world, q_all, world.site_kinematics("com"), heading=headings).robot_com[..., :3].reshape(-1, 3)
    soles = torch.cat([achieved_stances[name] for name in conf_names])
    n, b = functional_region_planes(soles, world.model.sole_box, hip_height_percent(world.model, q_all))
    pen = com_barrier(-margin_from_support_planes(com_world[..., :2], n, b))
    return dict(zip(conf_names, pen.split([q.shape[0] for q in qs])))


@lru_cache(maxsize=None)
def _corner_signs(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """``[4, 2]``: the signs of a rectangle's four corners along its axes, made once per device and dtype (a tensor
    from a Python list is a host-to-device copy, which fails a CUDA graph capture). Shared; never mutate or evict it:
    a captured graph keeps reading its address."""
    return torch.tensor([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]], device=device, dtype=dtype)


def _sole_corners(soles: torch.Tensor, sole_box: Tuple[float, float]):
    """``[N, 2, 4, 2]``: the corners of each ``sole_box`` rectangle, centred on its sole frame; and the soles' forward
    and left axes ``ex``, ``ey`` ``[N, 2, 2]``."""
    c, s = torch.cos(soles[..., 2]), torch.sin(soles[..., 2])
    ex, ey = torch.stack([c, s], -1), torch.stack([-s, c], -1)
    sg = _corner_signs(soles.device, soles.dtype)
    return (soles[..., None, :2] + sg[:, 0, None] * (sole_box[0] / 2) * ex[..., None, :]
            + sg[:, 1, None] * (sole_box[1] / 2) * ey[..., None, :]), ex, ey


def physical_support_centroid(soles_xyyaw: torch.Tensor, sole_box: Tuple[float, float]) -> torch.Tensor:
    """Area centroid of the physical convex sole hull, in world XY.

    Keep consecutive counterclockwise hull edges. Removing duplicate corners
    and subdividing collinear faces avoids double-counting aligned soles. The
    signed-area formula differentiates through both moving vertices of every
    selected edge. Center the coordinates for numerical stability.
    """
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


# --- The functional stability region (Sugama, Tonoike and Seo, "Investigation of the functional stability limits
# while squatting", Hum. Factors Man. 30(3):195-203, 2020) ---
# How far people can move their centre of pressure toward the edge of their base of support, as a share of the way
# from its reference point to the edge, at eleven hip heights from the deepest squat (0%) to upright (100%):
# digitized from the paper's Fig. 5 (its maximum proximity), sideways the mean of its left and right curves.
#                            0%      10%     20%     30%     40%     50%     60%     70%     80%     90%     100%
FUNCTIONAL_LIMIT_FORWARD = (0.187, 0.304, 0.363, 0.360, 0.420, 0.424, 0.451, 0.444, 0.457, 0.441, 0.407)
FUNCTIONAL_LIMIT_SIDEWAYS = (0.4485, 0.5195, 0.4965, 0.4935, 0.4995, 0.521, 0.5665, 0.6375, 0.6855, 0.6725, 0.678)
FUNCTIONAL_LIMIT_BACKWARD = (0.595, 0.565, 0.571, 0.599, 0.572, 0.570, 0.616, 0.650, 0.621, 0.628, 0.610)


_FUNCTIONAL_TABLES: dict = {}


def _functional_table(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """``[11, 3]``: the limits forward, sideways and backward at 0, 10, ..., 100% hip height, made once per device and
    dtype (a tensor from Python numbers is a host-to-device copy). Shared; never mutate or evict it: a captured CUDA
    graph keeps reading its address."""
    key = (device, dtype)
    if key not in _FUNCTIONAL_TABLES:
        _FUNCTIONAL_TABLES[key] = torch.tensor(
            [FUNCTIONAL_LIMIT_FORWARD, FUNCTIONAL_LIMIT_SIDEWAYS, FUNCTIONAL_LIMIT_BACKWARD], device=device,
            dtype=dtype).T.contiguous()
    return _FUNCTIONAL_TABLES[key]


def functional_limits(hip_percent: torch.Tensor) -> torch.Tensor:
    """``[..., 3]``: the functional stability limits forward, sideways and backward, each a share (0 to 1) of the way
    from the support's centre to its edge, at hip heights ``hip_percent`` ``[...]`` (0 the deepest squat, 100
    upright; values outside are clamped). Linear between the table's heights, so it has a slope in the hip height. A
    non-finite hip height (from a non-finite posture) reads as upright: as a NaN index it would be a device-side assert
    that kills the process; such a row still fails the hand and sole checks."""
    table = _functional_table(hip_percent.device, hip_percent.dtype)
    hip_percent = torch.nan_to_num(hip_percent, nan=100.0, posinf=100.0, neginf=100.0)
    x = (hip_percent / 10).clamp(0, 10)
    low = x.detach().floor().clamp(max=9).long()
    t = (x - low).unsqueeze(-1)
    return table[low] * (1 - t) + table[low + 1] * t


def functional_region_planes(soles: torch.Tensor, sole_box: Tuple[float, float], hip_percent: torch.Tensor):
    """``(n [..., 64, 2], b [..., 64])`` whose intersection ``n . p <= b`` is the functional stability region of a
    posture at hip height ``hip_percent`` ``[...]`` standing on ``soles`` ``[..., 2, 3]``: the hull of the two soles
    (:func:`physical_support_planes`) with each side pulled toward the hull's centroid until it is the functional
    limit's share of its distance away. The limit is read in the direction the side faces, in the frame of the
    stance's heading (the mean of the two soles' yaws): forward within 30 degrees of the heading, sideways within 30
    degrees of across it, backward within 30 degrees of behind, and linear in the angle between. A slot that is not a
    side of the hull keeps its ``+inf``. Differentiable in the soles and the hip height, with each side's direction
    held."""
    sides = functional_region_sides(soles, sole_box)
    return sides[0], functional_region_bounds(sides, hip_percent)


def functional_region_sides(soles: torch.Tensor, sole_box: Tuple[float, float]):
    """The stance's part of :func:`functional_region_planes`, everything the hip height does not change, for
    ``soles`` ``[..., 2, 3]``: the hull's ``(normals [..., 64, 2], bounds [..., 64])``
    (:func:`physical_support_planes`), each side's support value at the hull's centroid ``at_centre`` and its distance
    from there ``reach`` (zero on an empty slot), and which limits its direction reads: ``front`` (within 60 degrees
    of the heading), ``to_side`` and ``to_back`` (the blends toward the sideways and the backward limit), all
    ``[..., 64]``. Trajopt's cost keeps these in buffers and adds :func:`functional_region_bounds` per frame."""
    normals, bounds = physical_support_planes(soles, sole_box)
    centre = physical_support_centroid(soles, sole_box)
    with torch.no_grad():  # which way a side faces: read, not differentiated (an empty slot's normal is zero)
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
    """``b [..., 64]``: the functional stability region's bounds at hip heights ``hip_percent`` ``[...]``, on the
    planes of ``sides`` (:func:`functional_region_sides`; its leading shape and the hip heights' broadcast, so one
    stance serves a whole trajectory's frames): each side its limit's share of the way from the centroid."""
    _, bounds, at_centre, reach, front, to_side, to_back = sides
    forward, sideways, backward = (limit.unsqueeze(-1) for limit in functional_limits(hip_percent).unbind(-1))
    share = torch.where(front, forward + to_side * (sideways - forward), sideways + to_back * (backward - sideways))
    # An empty slot's +inf is put back after the product: inf times a share has no finite slope.
    return torch.where(bounds.isfinite(), at_centre + share * reach, bounds)


def support_region_sides(normals: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
    """``bounds`` ``[..., K]`` with ``+inf`` on every plane of ``(normals [..., K, 2], bounds)`` (unit normals,
    ``n . p <= b``, as :func:`functional_region_planes` gives them) that is not a side of their region: a side touches
    the region along a segment of positive length. A plane that lies outside the region or touches it at a vertex only
    is not one; the GN solve holds a plane as an equality, which on such a plane drags the CoM out through a side
    (:func:`cutamp.optimization.ik.projection._balanced_step`'s ``region``).

    On plane k's line ``p(t) = b_k n_k + t d_k``, ``d_k`` its normal turned +90 degrees, every other plane j leaves
    ``t (n_k x n_j) <= b_j - b_k (n_k . n_j)``: a bound on t from above or below by the sign of the cross product, and
    a parallel plane leaves the whole line or none of it. Plane k is a side where what is left is a segment of positive
    length. Tolerances as :func:`physical_support_planes`' (``8 eps`` of the data's scale): on the cross product of
    unit normals, and in metres on the finite bounds' largest magnitude. Exact duplicates of a side all stay finite.
    Pairwise over planes: ``[..., K, K]`` per tensor."""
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
