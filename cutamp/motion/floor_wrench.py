"""The floor's push on the two planted soles, as an external wrench for cuRobo's RNEA."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, Sequence

import torch
from curobo._src.geom.transform import torch_quaternion_to_matrix

if TYPE_CHECKING:
    from curobo.kinematics import KinematicsCfg
    from curobo.motion_planner import MotionPlanner
    from curobo.types import JointState

    from cutamp.robots.model import RobotModel


def base_axes(pitch: torch.Tensor, roll: torch.Tensor):
    """Return the world axes ``(a, b, c)`` of the base's serial pitch, roll and yaw joints."""
    cp, sp, cr, sr = pitch.cos(), pitch.sin(), roll.cos(), roll.sin()
    zero = torch.zeros_like(pitch)
    return (torch.stack([zero, zero + 1, zero], -1), torch.stack([cp, zero, -sp], -1),
            torch.stack([cr * sp, -sr, cr * cp], -1))


def base_wrench(q_base: torch.Tensor, tau_base: torch.Tensor):
    """Return the world-frame force ``F``, moment ``M`` about the pelvis point ``P``, and ``P`` of the six base
    joints."""
    a, b, c = base_axes(q_base[..., 3], q_base[..., 4])
    cr = q_base[..., 4].cos()
    t = tau_base[..., 3:]
    # Solves [a b c]^T M = t in closed form, using a . (b x c) = -cos(roll).
    moment = (t[..., 0:1] * torch.cross(b, c, dim=-1) + t[..., 1:2] * torch.cross(c, a, dim=-1)
              + t[..., 2:3] * torch.cross(a, b, dim=-1)) / -cr[..., None]
    return tau_base[..., :3], moment, q_base[..., :3]


def turn(v: torch.Tensor, angle) -> torch.Tensor:
    """Return the vector ``v`` ``[..., 3]`` turned by ``angle`` (rad) about the vertical."""
    c, s = (angle.cos(), angle.sin()) if isinstance(angle, torch.Tensor) else (math.cos(angle), math.sin(angle))
    return torch.stack((c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]), -1)


def turn_quaternion(q: torch.Tensor, angle: float) -> torch.Tensor:
    """Return the quaternion ``q`` ``[..., 4]`` (w, x, y, z) turned by ``angle`` about the vertical."""
    a, d = math.cos(angle / 2), math.sin(angle / 2)
    w, x, y, z = q.unbind(-1)
    return torch.stack((a * w - d * z, a * x - d * y, a * y + d * x, a * z + d * w), -1)


def chart_tools(pose, heading: float):
    """Return the tool ``pose``'s positions and quaternions turned by ``-heading`` into the chart."""
    if not heading:
        return pose.position, pose.quaternion
    return turn(pose.position, -heading), turn_quaternion(pose.quaternion, -heading)


def chart_com(com: torch.Tensor, heading: float) -> torch.Tensor:
    """Return the mass centre and mass ``com`` ``[..., 4]`` with the centre turned by ``-heading`` into the chart."""
    return torch.cat((turn(com[..., :3], -heading), com[..., 3:]), -1) if heading else com


def split_between_soles(F, M, P, s_left, s_right, com):
    """Split the wrench ``(F, M about P)`` between the soles by where the CoM falls between them, as
    ``(f_l, m_l, f_r, m_r)`` with each moment about its own sole."""
    d = (s_right - s_left)[..., :2]
    t = (((com - s_left)[..., :2] * d).sum(-1) / (d * d).sum(-1)).clamp(0.0, 1.0)[..., None]
    share_l, share_r = 1.0 - t, t
    s_mean = share_l * s_left + share_r * s_right
    m = M + torch.cross(P - s_mean, F, dim=-1)
    return share_l * F, share_l * m, share_r * F, share_r * m


def make_floor_wrench_fn(
    base_joints: Sequence[int], sole_tools: tuple[int, int], sole_links: tuple[int, int], n_links: int
) -> Callable:
    """Return the hook ``(state, kin_state, tau_free, heading) -> f_ext`` that puts the base joints' wrench, split
    between the soles, on the sole links' rows in each sole's frame."""
    base_joints = list(base_joints)

    def floor_wrench(state, kin_state, tau_free: torch.Tensor, heading) -> torch.Tensor:
        q = torch.stack([state.position[..., j] for j in base_joints], -1)
        tau = torch.stack([tau_free[..., j] for j in base_joints], -1)
        F, M, P = (turn(v, heading) for v in base_wrench(q, tau))
        pos, quat = kin_state.tool_poses.position, kin_state.tool_poses.quaternion
        wrenches = split_between_soles(F, M, P, pos[..., sole_tools[0], :], pos[..., sole_tools[1], :],
                                       kin_state.robot_com[..., :3])
        f_ext = q.new_zeros(*q.shape[:-1], n_links, 6)
        for i in range(2):
            f, m = wrenches[2 * i], wrenches[2 * i + 1]
            r_t = torch_quaternion_to_matrix(quat[..., sole_tools[i], :]).transpose(-1, -2)
            f_ext[..., sole_links[i], :3] = (r_t @ m[..., None])[..., 0]
            f_ext[..., sole_links[i], 3:] = (r_t @ f[..., None])[..., 0]
        return f_ext

    return floor_wrench


def install_floor_wrench(planner: MotionPlanner, base_joint_names: Sequence[str], sole_frames: tuple[str, str], *,
                         heading: float) -> None:
    """Hook the floor wrench into every trajopt transition of ``planner``, before its first plan or warm-up."""
    from cutamp._curobo_internals import set_external_wrench_fn
    from cutamp.motion.wp_balance import FloorWrench

    solver = planner.trajopt_solver
    rollouts = list(solver.get_all_rollout_instances()) + list(solver.additional_metrics_rollouts.values())
    transitions = [tm for r in rollouts for tm in (r.transition_model, r.metrics_transition_model)]
    for tm in transitions:
        tm.robot_model.compute_com = True  # their FK computes the CoM the wrench split reads
    names, tools = solver.joint_names, solver.tool_frames
    kp = transitions[0].robot_dynamics.kinematics_config
    # Each transition gets its own Warp kernel form of the hook, which keeps its buffers.
    for tm in transitions:
        set_external_wrench_fn(tm, FloorWrench([names.index(j) for j in base_joint_names],
                                               tuple(tools.index(f) for f in sole_frames),
                                               tuple(kp.link_name_to_idx_map[f] for f in sole_frames), kp.num_links,
                                               heading=heading))


class SegmentTorques:
    """cuRobo's two RNEA passes with the floor's push on a plan's frames, for the balance gate's torque and ZMP
    checks."""

    def __init__(self, model: RobotModel, config: KinematicsCfg, locked: float):
        from curobo._src.robot.dynamics.dynamics import Dynamics
        from curobo._src.robot.dynamics.dynamics_cfg import DynamicsCfg
        from curobo.kinematics import Kinematics

        from cutamp.robots.curobo import strip_heading

        self.joint_names = list(model.joint_names)
        self.kin = Kinematics(config, compute_com=True)
        # ``locked`` is the heading a config without a free heading joint is locked at.
        self._locked, kin_names = locked, list(self.kin.joint_names)
        kp = config.kinematics_config
        self.dyn = Dynamics(DynamicsCfg(kinematics_config=kp, device_cfg=config.device_cfg))
        # The floor pass's own Dynamics, since RNEA's backward reads its own pass's forward cache.
        self.floor_dyn = Dynamics(DynamicsCfg(kinematics_config=kp, device_cfg=config.device_cfg))
        tools = list(self.kin.tool_frames)
        self.base = [self.joint_names.index(j) for j in model.joint_names[model.base]]
        # The joints outside the base, as a device tensor so indexing needs no host copy.
        self.limbs = torch.tensor([j for j in range(len(self.joint_names)) if j not in self.base],
                                  device=config.device_cfg.device)
        self.support = model.support_link
        self.fn = make_floor_wrench_fn([kin_names.index(j) for j in model.joint_names[model.base]],
                                       tuple(tools.index(f) for f in model.sole_frames),
                                       tuple(kp.link_name_to_idx_map[f] for f in model.sole_frames), kp.num_links)
        limits = self.kin.get_joint_limits()  # each [2, kin's joints]: -bound, +bound
        # cuRobo's bound on each joint's |torque| and |velocity|, in the model's joint order.
        self.effort = strip_heading(self.kin, limits.effort[1]).clone()
        self.velocity = strip_heading(self.kin, limits.velocity[1]).clone()

    def _free_pass(self, plan_js: JointState, heading):
        """Return ``plan_js`` as a ``[1, T, kin's joints]`` state in the chart of ``heading``, with clones of RNEA's
        first-pass torques and FK."""
        from cutamp.robots.curobo import joint_state

        if list(plan_js.joint_names) != self.joint_names:
            plan_js = plan_js.reorder(self.joint_names)  # a plan also carries the locked joints
        n = len(self.joint_names)
        p, v, a = (x.reshape(1, -1, n) for x in (plan_js.position, plan_js.velocity, plan_js.acceleration))
        js = joint_state(self.kin, p, heading, locked=self._locked, velocity=v, acceleration=a)
        js.jerk = torch.zeros_like(js.position)
        self.dyn.setup_batch_size(1, p.shape[1])
        return js, self.dyn.compute_inverse_dynamics(js).clone(), self.kin.compute_kinematics(js).clone()

    def __call__(self, plan_js: JointState, *, heading) -> torch.Tensor:
        """Return the second RNEA pass's torques ``[T, dof]`` of ``plan_js``'s frames in ``model.joint_names`` order,
        differentiable in its postures."""
        from cutamp.robots.curobo import strip_heading

        js, tau_free, ks = self._free_pass(plan_js, heading)
        dyn, frames = self.floor_dyn, js.position.shape[1]
        dyn.setup_batch_size(1, frames)
        # cuRobo sizes this buffer lazily; sized on every call, a recorded step keeps it in its graph's pool.
        dyn._grad_f_ext_buffer = torch.zeros((frames, dyn._n_links, 6), device=dyn._tau_buffer.device,
                                             dtype=torch.float32)
        tau = dyn.compute_inverse_dynamics(js, f_ext=self.fn(js, ks, tau_free, heading))[0]
        return strip_heading(self.kin, tau).clone()

    def floor(self, plan_js: JointState, *, heading):
        """Return the floor's force, its moment and the CoM ``[T, 3]`` each, in the support frame about its origin."""
        from cutamp.robots.curobo import strip_heading

        with torch.no_grad():
            js, tau_free, ks = self._free_pass(plan_js, heading)
            q, tau = strip_heading(self.kin, js.position[0]), strip_heading(self.kin, tau_free[0])
            F, M, P = (turn(v, heading) for v in base_wrench(q[:, self.base], tau[:, self.base]))
            X = ks.tool_poses.get_link_pose(self.support, make_contiguous=True).get_matrix().reshape(-1, 4, 4)
            Rt, o = X[:, :3, :3].transpose(-1, -2), X[:, :3, 3]
            local = lambda w: (Rt @ w[..., None])[..., 0]  # noqa: E731
            return local(F), local(M + torch.cross(P - o, F, dim=-1)), local(ks.robot_com[0, :, :3] - o)
