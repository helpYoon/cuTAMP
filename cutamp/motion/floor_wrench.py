"""The double-support inverse dynamics (paper §III-E a): the floor's push on the planted soles, for cuRobo's RNEA.

The robot hangs from six virtual base joints. RNEA's first pass, with nothing touching the robot,
puts the whole support on them. The floor supplies exactly that wrench instead, split between the
two soles by where the CoM sits between them, and the second pass leaves the base joints nothing.
"""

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
    """``(a, b, c)``, each ``[..., 3]``: the world axes of the base's serial pitch (y), roll (x) and yaw (z) joints."""
    cp, sp, cr, sr = pitch.cos(), pitch.sin(), roll.cos(), roll.sin()
    zero = torch.zeros_like(pitch)
    return (torch.stack([zero, zero + 1, zero], -1), torch.stack([cp, zero, -sp], -1),
            torch.stack([cr * sp, -sr, cr * cp], -1))


def base_wrench(q_base: torch.Tensor, tau_base: torch.Tensor):
    """The wrench the six base joints apply, in the world frame: ``(F, M, P)``, each ``[..., 3]``.

    The joints are x, y, z (prismatic along the world axes), then pitch (y), roll (x), yaw (z), all
    turning about the pelvis point ``P = q[..., :3]``. ``F`` is the force and ``M`` the moment about P.
    """
    a, b, c = base_axes(q_base[..., 3], q_base[..., 4])
    cr = q_base[..., 4].cos()
    t = tau_base[..., 3:]
    # Solves [a b c]^T M = tau_rot in closed form (no linalg call, so it captures in a CUDA graph): a . (b x c) is
    # -cos(roll). Singular at |roll| = 90 deg, the Trunk on its side, which planted soles never reach (the base's
    # roll limit stops 0.1 rad short of it).
    moment = (t[..., 0:1] * torch.cross(b, c, dim=-1) + t[..., 1:2] * torch.cross(c, a, dim=-1)
              + t[..., 2:3] * torch.cross(a, b, dim=-1)) / -cr[..., None]
    return tau_base[..., :3], moment, q_base[..., :3]


def turn(v: torch.Tensor, angle) -> torch.Tensor:
    """The vector ``v`` ``[..., 3]`` turned by ``angle`` (a number or ``[...]``, rad) about the vertical: by a chart's
    heading (:mod:`cutamp.stepping.chart`) it takes a vector along the chart into the world, by minus the heading the
    world's into the chart. Elementwise, so cuRobo's reduced-precision matrix products leave it alone and a number
    costs a captured CUDA graph no copy; at angle 0 the values come back as they were given."""
    c, s = (angle.cos(), angle.sin()) if isinstance(angle, torch.Tensor) else (math.cos(angle), math.sin(angle))
    return torch.stack((c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]), -1)


def turn_quaternion(q: torch.Tensor, angle: float) -> torch.Tensor:
    """The rotation of quaternion ``q`` ``[..., 4]`` (w, x, y, z) turned by ``angle`` about the vertical, as
    :func:`turn` turns a vector."""
    a, d = math.cos(angle / 2), math.sin(angle / 2)
    w, x, y, z = q.unbind(-1)
    return torch.stack((a * w - d * z, a * x - d * y, a * y + d * x, a * z + d * w), -1)


def split_between_soles(F, M, P, s_left, s_right, com):
    """Split the wrench ``(F, M about P)`` between the soles: ``(f_l, m_l, f_r, m_r)``, world frame.

    Each sole's share is where the CoM's xy projection falls on the segment between the sole
    centres, clamped to it. Each moment is about its own sole centre, and the two wrenches add up to
    ``(F, M)`` exactly.
    """
    d = (s_right - s_left)[..., :2]
    t = (((com - s_left)[..., :2] * d).sum(-1) / (d * d).sum(-1)).clamp(0.0, 1.0)[..., None]
    share_l, share_r = 1.0 - t, t
    s_mean = share_l * s_left + share_r * s_right
    m = M + torch.cross(P - s_mean, F, dim=-1)
    return share_l * F, share_l * m, share_r * F, share_r * m


def make_floor_wrench_fn(
    base_joints: Sequence[int], sole_tools: tuple[int, int], sole_links: tuple[int, int], n_links: int
) -> Callable:
    """The hook for ``_curobo_internals.set_external_wrench_fn``.

    ``base_joints`` index the six base joints in the joint state, ``sole_tools`` the soles in the
    tool frames, and ``sole_links`` the soles in Dynamics' links. It returns ``f_ext``
    ``[B, H, n_links, 6]``, zero but for the sole rows, each ``[torque, force]`` in that sole's frame. Its ``heading``
    (``[B, H]`` or a number, default 0) is the chart the base joints are along (:mod:`cutamp.stepping.chart`): their
    wrench is turned from it into the world, where the tool poses and the mass centre are.
    """
    base_joints = list(base_joints)

    def floor_wrench(state, kin_state, tau_free: torch.Tensor, heading=None) -> torch.Tensor:
        q = torch.stack([state.position[..., j] for j in base_joints], -1)
        tau = torch.stack([tau_free[..., j] for j in base_joints], -1)
        F, M, P = base_wrench(q, tau)
        if heading is not None:
            F, M, P = (turn(v, heading) for v in (F, M, P))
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
    """Hook the floor wrench into trajopt's own transitions. Call it before ``planner``'s first plan or
    warm-up: cuRobo's CUDA graphs keep the hook they were captured with. ``heading`` is the chart ``planner``'s
    kinematics lock their heading joint at (0 on a robot without one).

    cuRobo gives each rollout two transitions: its cost's (``transition_model``) and its metrics'
    (``metrics_transition_model``, which the success test runs); the interpolated re-check runs on the
    extra metrics rollouts. All of them get the hook, and their FK computes the CoM (the split reads it, and so
    does the planner's CoM cost). The IK solver keeps RNEA's single pass and no CoM; the RRT runs no RNEA.
    Raises ``ValueError`` if a transition has no dynamics.
    """
    from cutamp._curobo_internals import set_external_wrench_fn
    from cutamp.motion.wp_balance import FloorWrench

    solver = planner.trajopt_solver
    rollouts = list(solver.get_all_rollout_instances()) + list(solver.additional_metrics_rollouts.values())
    transitions = [tm for r in rollouts for tm in (r.transition_model, r.metrics_transition_model)]
    for tm in transitions:
        if tm.robot_dynamics is None:
            raise ValueError("install_floor_wrench needs trajopt built with load_dynamics")
        tm.robot_model.compute_com = True  # read on every FK call; its CoM buffer is always allocated
    names, tools = solver.joint_names, solver.tool_frames
    kp = transitions[0].robot_dynamics.kinematics_config
    # Trajopt runs the hook in every iteration, as a Warp kernel (wp_balance.FloorWrench: make_floor_wrench_fn with a
    # hand-written gradient), one per transition, whose buffers it keeps; the balance gate's (SegmentTorques) stays
    # make_floor_wrench_fn as written.
    for tm in transitions:
        set_external_wrench_fn(tm, FloorWrench([names.index(j) for j in base_joint_names],
                                               tuple(tools.index(f) for f in sole_frames),
                                               tuple(kp.link_name_to_idx_map[f] for f in sole_frames), kp.num_links,
                                               heading=heading))


class SegmentTorques:
    """cuRobo's two RNEA passes with the floor's push, as trajopt's transitions run them, on a plan's frames: the
    balance gate's torque check; and the floor's wrench from the first pass (``floor``), the gate's ZMP.

    It runs on ``config``, ``model``'s KinematicsCfg (``TAMPWorld.kinematics``'s, which
    :func:`cutamp.robots.curobo.get_kinematics` builds and checks the joint order of). Calling it on a ``plan_js``
    (position, velocity and acceleration, by joint name) returns the second pass's ``[T, dof]`` torques in
    ``model.joint_names`` order, each frame in the chart of the ``heading`` given with it. It also runs inside a stepped plan's recorded Adam step (``plan_costs.joint_effort``):
    cuRobo's ``Dynamics.setup_batch_size`` allocates its buffers on every call, so a recording owns the ones it
    allocated, and ``kin`` is in that recording's guard (``PlanOptimization.recorded``). ``limbs`` indexes the joints
    outside the base. ``effort`` ``[dof]`` is cuRobo's bound on each joint's |torque|: the pinned URDF's effort, and
    10,000 on the massless base joints (link_params.py:35).
    ``velocity`` ``[dof]`` is cuRobo's bound on each joint's |velocity| (``get_joint_limits()``, never the URDF's
    velocity times the YAML's velocity_scale: cuRobo applies that scale twice).
    """

    def __init__(self, model: RobotModel, config: KinematicsCfg, locked: float | None = None):
        from curobo._src.robot.dynamics.dynamics import Dynamics
        from curobo._src.robot.dynamics.dynamics_cfg import DynamicsCfg
        from curobo.kinematics import Kinematics

        from cutamp.robots.curobo import strip_heading

        self.joint_names = list(model.joint_names)
        # The robot config's load_dynamics only makes RobotCfg build a DynamicsCfg like this one from the same
        # kinematics (types/robot.py); KinematicsCfg reads the URDF's inertias either way.
        self.kin = Kinematics(config, compute_com=True)  # get_kinematics' flags
        # ``config``'s own joints: the model's, after the heading joint where ``config`` has it free. ``locked`` is the
        # heading a config without it is locked at (None: the robot has no heading joint).
        self._locked, kin_names = locked, list(self.kin.joint_names)
        kp = config.kinematics_config
        self.dyn = Dynamics(DynamicsCfg(kinematics_config=kp, device_cfg=config.device_cfg))
        tools = list(self.kin.tool_frames)
        self.base = [self.joint_names.index(j) for j in model.joint_names[model.base]]
        # The joints outside the base, as an index on the device (a Python list as an index is a copy from the host).
        self.limbs = torch.tensor([j for j in range(len(self.joint_names)) if j not in self.base],
                                  device=config.device_cfg.device)
        self.support = model.support.link
        self.fn = make_floor_wrench_fn([kin_names.index(j) for j in model.joint_names[model.base]],
                                       tuple(tools.index(f) for f in model.sole_frames),
                                       tuple(kp.link_name_to_idx_map[f] for f in model.sole_frames), kp.num_links)
        limits = self.kin.get_joint_limits()  # each [2, kin's joints]: -bound, +bound
        self.effort = strip_heading(self.kin, limits.effort[1]).clone()
        self.velocity = strip_heading(self.kin, limits.velocity[1]).clone()

    def _free_pass(self, plan_js: JointState, heading):
        """``(js, tau_free, ks)``: ``plan_js`` as ``[1, T, kin's joints]`` (:func:`cutamp.robots.curobo.joint_state`,
        its frames in the chart of ``heading``), RNEA's first pass (nothing touching the robot) and FK, each a clone
        of cuRobo's reused buffers."""
        from cutamp.robots.curobo import joint_state

        if plan_js.joint_names is not None and list(plan_js.joint_names) != self.joint_names:
            plan_js = plan_js.reorder(self.joint_names)  # a plan also carries the locked joints
        n = len(self.joint_names)
        p, v, a = (x.reshape(1, -1, n) for x in (plan_js.position, plan_js.velocity, plan_js.acceleration))
        js = joint_state(self.kin, p, heading, locked=self._locked, velocity=v, acceleration=a)
        js.jerk = torch.zeros_like(js.position)
        self.dyn.setup_batch_size(1, p.shape[1])
        return js, self.dyn.compute_inverse_dynamics(js).clone(), self.kin.compute_kinematics(js).clone()

    def __call__(self, plan_js: JointState, *, heading) -> torch.Tensor:
        """``[T, dof]``: the second pass's torques of ``plan_js``'s frames, each in the chart of ``heading``
        (``[T]`` or a number), in ``model.joint_names`` order."""
        from cutamp.robots.curobo import strip_heading

        with torch.no_grad():
            js, tau_free, ks = self._free_pass(plan_js, heading)
            tau = self.dyn.compute_inverse_dynamics(js, f_ext=self.fn(js, ks, tau_free, heading))[0]
            return strip_heading(self.kin, tau).clone()

    def floor(self, plan_js: JointState, *, heading):
        """``(force, moment, com)``, each ``[T, 3]`` in the support frame (``model.support.link``): the floor's wrench
        on the robot, which is the first pass's base wrench (``base_wrench``), with its moment about the support
        frame's origin, and the CoM about that origin. Linear in the first pass's torques, so at a uniform time scale s
        the wrench is w_0 + (w_1 - w_0) / s^2, as the torques are. ``heading`` as for :meth:`__call__`."""
        from cutamp.robots.curobo import strip_heading

        with torch.no_grad():
            js, tau_free, ks = self._free_pass(plan_js, heading)
            q, tau = strip_heading(self.kin, js.position[0]), strip_heading(self.kin, tau_free[0])
            F, M, P = (turn(v, heading) for v in base_wrench(q[:, self.base], tau[:, self.base]))
            X = ks.tool_poses.get_link_pose(self.support, make_contiguous=True).get_matrix().reshape(-1, 4, 4)
            Rt, o = X[:, :3, :3].transpose(-1, -2), X[:, :3, 3]
            local = lambda w: (Rt @ w[..., None])[..., 0]  # noqa: E731
            return local(F), local(M + torch.cross(P - o, F, dim=-1)), local(ks.robot_com[0, :, :3] - o)
