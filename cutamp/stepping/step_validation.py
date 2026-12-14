"""Map a robot's planning model and its frozen step controller to one floor/world frame and check state handoffs."""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple, Tuple

import roma
import torch
from curobo.config_io import load_yaml
from torch import Tensor

from cutamp.stepping.chart import ROOM, angular_axes, chart_heading, from_room, to_room, trunk_angles
from cutamp.stepping.landing_predictor import LandingState, _hold_trace, prediction_precision

CONTROL_DT = 0.02  # s: the step controller's tick (50 Hz)


@dataclass
class StepStart:
    state: LandingState
    compatible: Tensor
    preparation: object | None = None


def boundary_errors(current, velocity, expected, expected_velocity):
    """Per-row start/finish discrepancies in the planner's coordinates."""
    delta = current - expected
    turn = torch.atan2(delta[..., 3:].sin(), delta[..., 3:].cos())
    return {
        "base_position_m": delta[..., :3].norm(dim=-1),
        "angle_rad": turn.abs().amax(-1),
        "linear_velocity_m_s": (velocity[..., :3] - expected_velocity[..., :3]).norm(dim=-1),
        "angular_velocity_rad_s": (velocity[..., 3:] - expected_velocity[..., 3:]).abs().amax(-1),
    }


def compatible_boundary(errors):
    # Pose tolerances match the supported-arm IK/sole checks. Velocity continuity
    # compares *differences* at the splice, allowing nonzero matching velocities.
    return (
        (errors["base_position_m"] <= 0.005)
        & (errors["angle_rad"] <= 0.05)
        & (errors["linear_velocity_m_s"] <= 0.02)
        & (errors["angular_velocity_rad_s"] <= 0.05)
    )


class StepStateAdapter:
    """Between ``model``'s planner coordinates and the state of ``predictor``'s step controller. BFM root =
    world_from_Trunk. Six planner base coordinates use intrinsic Y-X-Z.

    The planner's and the controller's joints are matched by name (the controller's from
    ``predictor.metadata["joint_names"]``), with identically signed revolute joint angles (rad). The controller
    actuates the head joints (``model.head_joints``), which the planner pins at zero; any other joint either lacks
    is refused. On the T1 the controller's two sole offsets differ from the planner's rounded offsets by at most
    0.05 mm. No re-centering of the measured feet or base is applied.

    ``head`` (``[2]`` or ``[B, 2]``, None: zero) carries the two head angles an
    earlier step's rollout ended with into the next issue state, since the
    planner's postures do not hold the head; ``columns`` are their columns.
    """

    head: Tensor | None = None

    def __init__(self, predictor, model):
        self.predictor = predictor
        self.robot = model
        self.names = tuple(predictor.metadata["joint_names"])
        base = tuple("base_j_" + n for n in ("x", "y", "z", "pitch", "roll", "yaw"))
        if model.joint_names[:6] != base:
            raise ValueError(f"The {model.name} model's first six joints are not the base's {list(base)}")
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"The step controller names a joint twice: {list(self.names)}")
        head, lacked = set(model.head_joints), set(self.names) - set(model.joint_names)
        if lacked != head:
            raise ValueError(f"The step controller's joints that the {model.name} model lacks are not its head joints "
                             f"{list(model.head_joints)}: they differ by {sorted(lacked ^ head)}")
        missing = [n for n in model.joint_names[6:] if n not in self.names]
        if missing:
            raise ValueError(f"The step controller lacks the {model.name} model's joints {missing}")
        self.bfm_columns = [self.names.index(n) for n in model.joint_names[6:]]
        self.columns = [self.names.index(n) for n in model.head_joints]

    def physical(self, q, qd=None, *, heading):
        """Convert ``[..., dof]`` planner coordinates and rates, written in the chart of ``heading`` (``[...]`` or a
        number; 0.0: room coordinates, :mod:`cutamp.stepping.chart`), to the world's p, R, v, w and the controller's
        joints and rates."""
        if q.shape[-1] != len(self.robot.joint_names) or (qd is not None and qd.shape != q.shape):
            raise ValueError(f"Expected the {self.robot.name} model's {len(self.robot.joint_names)} coordinates and "
                             f"matching velocities")
        qd = torch.zeros_like(q) if qd is None else qd
        q, qd = to_room(q, heading, qd)
        joint = q.new_zeros(*q.shape[:-1], len(self.names))
        joint_vel = torch.zeros_like(joint)
        joint[..., self.bfm_columns] = q[..., 6:]
        joint_vel[..., self.bfm_columns] = qd[..., 6:]
        if self.head is not None:
            joint[..., self.columns] = self.head.to(joint)
        angle = q[..., 3:6]
        R = roma.euler_to_rotmat("YXZ", angle)
        w = (angular_axes(angle) @ qd[..., 3:6, None]).squeeze(-1)
        return q[..., :3], R, qd[..., :3], w, joint, joint_vel

    def planner(self, physical, *, heading):
        """Project physical states, including full-time traces, into the model's named planner coordinates, in the
        chart of ``heading`` (as for :meth:`physical`)."""
        p, R, v, w, joint, joint_vel = physical
        angle = trunk_angles(R)
        rates = torch.linalg.solve(angular_axes(angle), w.unsqueeze(-1)).squeeze(-1)
        return from_room(
            torch.cat((p, angle, joint[..., self.bfm_columns]), -1), heading,
            torch.cat((v, rates, joint_vel[..., self.bfm_columns]), -1),
        )

    def raw_context(self, dynamics):
        """The dynamics context in the controller's raw units: ``center + scale * dynamics``, the predictor's
        normalization inverted. Delay units are 5 ms physics substeps."""
        return dynamics.new_tensor(self.predictor.context_center) + dynamics.new_tensor(
            self.predictor.context_scale) * dynamics

    @prediction_precision()
    def initialize(self, q, dynamics, qd=None, *, heading, observed=None, world=None, object_poses=None, held=None,
                   after_motion=False):
        """Issue state for one block of steps, from the postures ``q`` (and rates ``qd``) written in the chart of
        ``heading`` (:meth:`physical`); caller must honor the per-row compatibility mask.

        An observed state contains its ten raw observations, two previous actions
        (newest first) and the controller's live clock and anchors. When unobserved,
        a synthetic history is advanced for 50 deployed HOLD ticks from the incoming planner state.

        ``after_motion``: the block follows an arm motion, which the controller's tracking mode ended holding ``q``.
        A step model that takes a command on its first tick (``predictor.first_tick_command``) is then issued its
        step at ``q`` itself: the state is fresh (:meth:`LandingPredictor.hold_start`), there are no 50 ticks, no
        preparation and none of its checks, and the planner's own checks of the posture ``q`` stand for the start.
        Any other model stands its 50 ticks as without the flag.

        Every row is checked for its command state (``state.tensors[8]``), zero joint-encoder offsets in ``dynamics``,
        an observation history that matches the state and joints inside the URDF's hard limits. Without a preparation
        (an observed state, or no ``world``), the issue state's body, soles and velocities must also match the incoming
        planner state. With ``world``, the 50 ticks are kept as the step's preparation, which starts exactly at the
        incoming state, and it must pass :func:`validate_step_geometry` (collisions, floor contact, sole drift and the
        hold's balance) in place of that match.
        """
        q = q.reshape(-1, len(self.robot.joint_names))
        qd = torch.zeros_like(q) if qd is None else qd.reshape_as(q)
        if dynamics.shape != (q.shape[0], self.predictor.context_dim):
            raise ValueError(f"Expected normalized [{q.shape[0]}, {self.predictor.context_dim}] dynamics, not "
                             f"{list(dynamics.shape)}")
        physical = self.physical(q, qd, heading=heading)
        preparation = None
        diagnostics = {}
        at_once = observed is None and after_motion and self.predictor.first_tick_command
        if at_once:
            state = LandingState(self.predictor.hold_start(physical), dynamics, "fresh_after_motion")
        elif observed is None:
            full = self.predictor.hold_start(physical)
            initial = LandingState(full, dynamics, "synthetic_hold_issue")
            ticks = torch.full((len(q),), 50, dtype=torch.long, device=q.device)
            full, following, actions = _hold_trace(self.predictor, full, dynamics, ticks, 50)
            state = LandingState(full, dynamics, "synthetic_retract_50_hold")
            if world is not None:
                # The planner may explicitly include the predicted preparation motion.
                # Its first state is exactly the requested pose/rate and its final state
                # is exactly the one used to issue the step. No pose or velocity reset.
                state.history_source = "synthetic_supported_hold_50"
                trajectory = tuple(torch.cat((start[:, None], tail), dim=1) for start, tail in zip(physical, following))
                sole, height, tilt = self.predictor.model.feet(tuple(v.flatten(0, 1) for v in trajectory))
                b, t = trajectory[0].shape[:2]
                sole, height, tilt = sole.reshape(b, t, 2, 3), height.reshape(b, t, 2), tilt.reshape(b, t, 2)
                xy = (sole[..., :2] - sole[:, :1, :, :2]).norm(dim=-1).amax((1, 2))
                yaw_delta = sole[..., 2] - sole[:, :1, :, 2]
                yaw = torch.atan2(yaw_delta.sin(), yaw_delta.cos()).abs().amax((1, 2))
                prepared = HoldPreparation(
                    trajectory,
                    sole,
                    height,
                    tilt,
                    torch.ones((b, t), device=q.device, dtype=torch.bool),
                    (xy < 0.020) & (yaw < torch.pi / 180),
                    actions,
                )
                preparation = HoldPrediction((prepared,), prepared.tracking_ok, initial)
        else:
            state = observed
            if (
                len(state.tensors) != 9
                or state.dynamics.shape != dynamics.shape
                or not torch.equal(state.dynamics, dynamics)
            ):
                raise ValueError("Observed state and requested dynamics differ")
            n, h, j = len(q), self.predictor.metadata["history_ticks"], len(self.names)
            shapes = ((n, 3), (n, 3, 3), (n, 3), (n, 3), (n, j), (n, j), (n, 2 * j), (n, h, 3 * j + 6), (n, 8))
            if any(
                v.shape != shape or v.device != q.device or v.dtype != q.dtype
                for v, shape in zip(state.tensors, shapes)
            ):
                raise ValueError("Observed state is missing named joints, history, clock or delay queue")
        _, R, _, w, joints, joint_rates, previous, history, _ = state.tensors
        actual_obs = self.predictor.observation(R, w, joints, joint_rates, previous)
        synchronized = (actual_obs - history[:, -1]).abs().amax(-1) < 1.0e-4
        synchronized &= torch.stack([v.reshape(len(q), -1).isfinite().all(-1) for v in state.tensors]).all(0)
        diagnostics["joint_hard_limit_rad"] = _physical_joint_excess(self.robot, self.names, joints)
        current, velocity = self.planner(state.tensors[:6], heading=heading)
        diagnostics.update(boundary_errors(current, velocity, q, qd))
        now, _, _ = self.predictor.model.feet(state.tensors[:6])
        expected, _, _ = self.predictor.model.feet(physical)
        delta = now - expected
        diagnostics["sole_xy_m"] = delta[..., :2].norm(dim=-1).amax(-1)
        diagnostics["sole_yaw_rad"] = torch.atan2(delta[..., 2].sin(), delta[..., 2].cos()).abs().amax(-1)
        phase = state.tensors[8]
        # The exported tick's observation feedback assumes unbiased joint encoders.
        applicable = (dynamics[..., self.predictor.context_slices["joint_offset"]] == 0).all(-1)
        ready = ((phase[:, 0] > 0.5) | at_once) & (phase[:, 2:4] == 0).all(-1)  # HOLD, or fresh for a step at once
        usable = (
            compatible_boundary(diagnostics)
            & (diagnostics["sole_xy_m"] <= 0.005)
            & (diagnostics["sole_yaw_rad"] <= 0.05)
            & ready
            & applicable
        )
        if preparation is not None:
            geom = validate_step_geometry(world, self, preparation, object_poses=object_poses, held=held)
            usable = geom["valid"] & applicable & ready
        usable &= synchronized & (diagnostics["joint_hard_limit_rad"] <= 1.0e-6)
        return StepStart(state, usable, preparation)


@dataclass
class HoldPreparation:
    trajectory: tuple
    sole_trace: Tensor
    sole_height: Tensor
    sole_tilt: Tensor
    valid_ticks: Tensor
    tracking_ok: Tensor
    actions: Tensor
    side: str = "HOLD"


@dataclass
class HoldPrediction:
    steps: tuple
    tracking_ok: Tensor
    initial: LandingState


def obb_gap(A, ah, B, bh):
    """Signed separating-axis gap of two oriented boxes in 3D (positive = separated). The poses broadcast, and ``bh``
    is one box's half extents ``[3]`` or each second box's ``[..., 3]``."""
    # world_from_box; axes are the rotation matrix's columns.
    ar, br = torch.broadcast_tensors(A[..., :3, :3].transpose(-1, -2), B[..., :3, :3].transpose(-1, -2))
    cross = torch.linalg.cross(ar[..., :, None, :], br[..., None, :, :], dim=-1).flatten(-3, -2)
    axes = torch.cat((ar, br, cross), dim=-2)
    length = axes.norm(dim=-1)
    unit = axes / length.clamp_min(1.0e-8)[..., None]
    a_radius = (unit @ ar.transpose(-1, -2)).abs() @ ah
    b_radius = ((unit @ br.transpose(-1, -2)).abs() @ bh[..., None]).squeeze(-1)
    delta = (A[..., :3, 3] - B[..., :3, 3])[..., None, :]
    return ((unit * delta).sum(-1).abs() - a_radius - b_radius).masked_fill(length < 1.0e-6, -torch.inf).amax(-1)


def _local_box(obj, like):
    """``(centre [3], half [3])`` of ``obj``'s box in its own frame, as tensors like ``like``: a copy from the host."""
    from cutamp.task_planning.reachability_tests import local_bounds

    bounds = local_bounds(obj)
    if bounds is None:
        raise ValueError(f"No bounds for scene object {obj.name}")
    a, b = like.new_tensor(bounds)
    return (a + b) / 2, (b - a) / 2


def object_box(obj, world_from_obj, local=None):
    """``obj``'s box at ``world_from_obj``: the world pose of its centre and its half extents. ``local`` is
    :func:`_local_box`'s answer where the caller keeps it (a recorded Adam step cannot copy from the host)."""
    centre, half = _local_box(obj, world_from_obj) if local is None else local
    transform = world_from_obj.clone()
    transform[..., :3, 3] += (transform[..., :3, :3] @ centre[..., None]).squeeze(-1)
    return transform, half


class UrdfJoint(NamedTuple):
    """A URDF joint: the link it hangs from, the link it moves, its origin in the parent link's frame (xyz m, rpy rad,
    the URDF's fixed-axis roll, pitch, yaw) and its axis there."""
    name: str
    parent: str
    child: str
    xyz: Tuple[float, float, float]
    rpy: Tuple[float, float, float]
    axis: Tuple[float, float, float]


@lru_cache(maxsize=8)
def _urdf_joints(model) -> dict:
    """``{name: UrdfJoint}``: the joints of the URDF ``model``'s cuRobo config names
    (:func:`~cutamp.stepping.step_set.source_urdf`)."""
    from cutamp.stepping.step_set import source_urdf

    def floats(element, key, default):
        return tuple(float(v) for v in (default if element is None else element.get(key, default)).split())

    joints = {}
    for j in ET.parse(str(source_urdf(model))).getroot().findall("joint"):
        origin = j.find("origin")
        joints[j.get("name")] = UrdfJoint(j.get("name"), j.find("parent").get("link"), j.find("child").get("link"),
                                          floats(origin, "xyz", "0 0 0"), floats(origin, "rpy", "0 0 0"),
                                          floats(j.find("axis"), "xyz", "1 0 0"))
    return joints


def _extra_links(model) -> dict:
    """The extra links ``model``'s cuRobo config adds to its URDF (the floating base, the soles, the attachments)."""
    return load_yaml(str(model.cfg_path))["robot_cfg"]["kinematics"]["extra_links"]


@lru_cache(maxsize=8)
def leg_joints(model) -> Tuple[Tuple[str, ...], ...]:
    """Per sole frame of ``model`` (``sole_frames``, left then right): its leg's joints, in
    ``model.joint_names[model.legs]``'s order (on the T1 and the T2: hip pitch, roll and yaw, knee, ankle pitch and
    roll). A leg's joints are those on the URDF's path from its root to the sole frame (an extra link of the cuRobo
    config, whose parent is a URDF link)."""
    joints, extra = _urdf_joints(model), _extra_links(model)
    by_child = {j.child: j for j in joints.values()}
    legs = []
    for frame in model.sole_frames:
        link, path = extra[frame]["parent_link_name"] if frame in extra else frame, set()
        while link in by_child:
            path.add(by_child[link].name)
            link = by_child[link].parent
        legs.append(tuple(n for n in model.joint_names[model.legs] if n in path))
    return tuple(legs)


@lru_cache(maxsize=8)
def foot_links(model) -> Tuple[Tuple[str, ...], ...]:
    """Per sole frame of ``model`` (``sole_frames``, left then right): the links its leg's knee and ankle joints move,
    which that foot's check against the body leaves out: the child links of the last three joints of that leg
    (:func:`leg_joints`)."""
    joints = _urdf_joints(model)
    return tuple(tuple(joints[n].child for n in leg[-3:]) for leg in leg_joints(model))


@lru_cache(maxsize=8)
def head_chain(model) -> Tuple[UrdfJoint, UrdfJoint]:
    """``model.head_joints``' URDF joints, yaw then pitch: the yaw joint turns its link on the trunk (the link the
    floating base's yaw joint carries, whose pose the controller's root is), the pitch joint turns its link, the head,
    on the yaw's. Raises ``ValueError`` unless they hang so."""
    joints = _urdf_joints(model)
    yaw, pitch = (joints[n] for n in model.head_joints)
    trunk = next(link["child_link_name"] for link in _extra_links(model).values() if link["joint_name"] == "base_j_yaw")
    if (yaw.parent, pitch.parent) != (trunk, yaw.child):
        raise ValueError(f"The {model.name} model's head joints {list(model.head_joints)} do not hang from its trunk "
                         f"{trunk}, the pitch from the yaw: their parents are {yaw.parent} and {pitch.parent}")
    return yaw, pitch


@lru_cache(maxsize=8)
def _head_turns(model) -> tuple:
    """Per head joint of ``model`` (:func:`head_chain`): its link, and 30 floats: ``A``, ``B``, ``C`` (``[3, 3]``
    each, row-major) and its origin's translation, where its origin's rotation followed by a turn of ``t`` about its
    axis is ``A + sin(t) B + (1 - cos(t)) C`` (Rodrigues' formula: ``A`` the origin's rotation, ``B = A K``,
    ``C = A K K``, ``K`` the unit axis's cross-product matrix). Computed once, in float64."""
    turns = []
    for j in head_chain(model):
        A = roma.euler_to_rotmat("xyz", torch.tensor(j.rpy, dtype=torch.float64))  # URDF rpy: Rz Ry Rx
        x, y, z = (v / math.hypot(*j.axis) for v in j.axis)
        K = torch.tensor([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=torch.float64)
        turns.append((j.child, [*A.flatten().tolist(), *(A @ K).flatten().tolist(), *(A @ K @ K).flatten().tolist(),
                                *j.xyz]))
    return tuple(turns)


def head_spheres(world) -> tuple:
    """Per head joint of ``world.model`` (:func:`head_chain`, yaw then pitch): the ids of its link's spheres in the
    world's sphere model (none where the link is no collision link or has none), its turn's ``A``, ``B``, ``C``
    (:func:`_head_turns`) and its origin's translation ``[3]`` in its parent link's frame, as tensors like
    ``world.q_init``."""
    from cutamp.robots.curobo import curobo_cfg

    kp, like = world.kinematics.kinematics_config, world.q_init
    collision_links = curobo_cfg(world.model)["robot_cfg"]["kinematics"]["collision_link_names"]
    turns = _head_turns(world.model)
    constants = like.new_tensor([floats for _, floats in turns])  # one copy to the device
    return tuple(
        (kp.get_sphere_index_from_link_name(link).long() if link in collision_links
         else torch.zeros(0, dtype=torch.long, device=like.device),
         *(c[k:k + 9].view(3, 3) for k in (0, 9, 18)), c[27:])
        for (link, _), c in zip(turns, constants)
    )


def _moving_head(spheres, p, R, angles, head):
    """``spheres`` ``[N, S, 4]`` with the head's centres moved from cuRobo's sphere model, which locks the head joints
    at zero, to the head angles ``angles`` ``[N, 2]`` (yaw, pitch) on trunks at ``p`` ``[N, 3]``, ``R``
    ``[N, 3, 3]``. ``head``: :func:`head_spheres`. A link's spheres move with the head joints up to its own: the yaw
    link's with the yaw, the pitch link's with both. Each centre goes into its link's frame at zero and back out at
    the angles, so the sphere model stays identical at zero angles."""
    spheres = spheres.clone()
    locked = turned = (R, p)  # world_from_link: the joints at zero, and at the angles
    for (ids, A, B, C, xyz), angle in zip(head, angles.unbind(-1)):
        s, c = angle.sin()[:, None, None], angle.cos()[:, None, None]
        locked = (locked[0] @ A, locked[1] + locked[0] @ xyz)
        turned = (turned[0] @ (A + s * B + (1 - c) * C), turned[1] + turned[0] @ xyz)
        if ids.numel():
            local = (spheres[:, ids, :3] - locked[1][:, None]) @ locked[0]
            spheres[:, ids, :3] = local @ turned[0].transpose(-1, -2) + turned[1][:, None]
    return spheres


@lru_cache(maxsize=8)
def _physical_joint_limits(robot, names):
    """The source URDF preserves physical joint ranges before supported-posture limits are applied."""
    from cutamp.stepping.step_set import hard_joint_limits

    hard = hard_joint_limits(robot)
    return tuple(hard[n] for n in names)


def _physical_joint_excess(robot, names, positions):
    limits = positions.new_tensor(_physical_joint_limits(robot, names))
    return torch.maximum(limits[:, 0] - positions, positions - limits[:, 1]).amax(-1).clamp_min(0.0)


def spheres_excluding(kp, names):
    """``[k]`` int64, ascending: the robot spheres of ``kp`` (a cuRobo kinematics config) on no link of ``names``, by
    its sphere-to-link map. Materialized once: repeated nonzero or Boolean indexing would wait on the device."""
    link_ids = kp.link_sphere_idx_map.flatten()
    mask = torch.ones_like(link_ids, dtype=torch.bool)
    for name in names:
        if name in kp.link_name_to_idx_map:
            mask &= link_ids != kp.link_name_to_idx_map[name]
    return mask.nonzero().flatten()


def standing_body(model, kinematics, pair: Tensor) -> Tensor:
    """``[S, 4]`` float64 on the CPU: the collision spheres (x, y, z, r) of ``model``'s robot standing on the sole
    pair ``pair`` ``[2, 3]`` in its standing posture
    (:func:`cutamp.optimization.objective.posture_cost.standing_posture`, in the pair's chart: ``kinematics`` has the
    heading joint free where the model has one, as the world's do), in the pair's stance frame
    (:func:`cutamp.task_planning.reachability.stance_frame`; z stays the height over the floor). What a landing of the
    plan search is kept clear of the scene with. Left out: the arms' and hands' spheres (the ones that move with the
    arm joints: the arms move out of the way), and those of each leg's ankle and foot links (the last two of
    :func:`foot_links`: the foot box covers them, and they touch the floor)."""
    from cutamp.optimization.objective.posture_cost import standing_posture
    from cutamp.robots.curobo import joint_state
    from cutamp.task_planning.reachability import stance_frame, yaw_rotation

    pair = pair.detach().to("cpu", torch.float64)
    heading = chart_heading(model, pair[None])
    q = standing_posture(model, pair[None], heading=heading).to(kinematics.device_cfg.device,
                                                               kinematics.device_cfg.dtype)
    moved = q.clone()
    for arm in (model.left_arm, model.right_arm):
        moved[:, arm] += 0.3

    def spheres(x):  # a copy: cuRobo hands out the same buffer on every call
        state = kinematics.compute_kinematics(joint_state(kinematics, x, heading.to(x), locked=ROOM))
        return state.robot_spheres.reshape(-1, 4).clone()

    still, shifted = spheres(q), spheres(moved)
    keep = ((still[:, :3] - shifted[:, :3]).norm(dim=1) < 1e-5) & (still[:, 3] > 0)
    off_feet = torch.zeros_like(keep)
    off_feet[spheres_excluding(kinematics.kinematics_config, [n for leg in foot_links(model) for n in leg[-2:]])] = True
    body = still[keep & off_feet].to("cpu", torch.float64)
    frame = stance_frame(pair.numpy()[None])[0]
    body[:, :2] = (body[:, :2] - torch.from_numpy(frame[:2])) @ torch.from_numpy(yaw_rotation(-frame[2]))
    return body


def payload_body_ids(world, kp, arm):
    """The robot spheres outside ``arm``'s hand (``world.model.hand_links[arm]``): what an object that arm carries is
    checked against (:func:`spheres_excluding`)."""
    return spheres_excluding(kp, world.model.hand_links[arm])


def foot_half_extents(robot):
    """The half sizes of ``robot``'s foot box (``foot_box``), metres."""
    return tuple(size * 0.5 for size in robot.foot_box)


@torch.no_grad()
@prediction_precision()
def validate_step_geometry(world, adapter, prediction, *, object_poses=None, held=None, ticks=None):
    """Fresh, batched, 50-Hz trajectory checks on real achieved whole-body states: ``{"valid": [B] bool,
    "penetration": {name: [B] peak over the steps}, "peak_ticks": per step [B, checks] long}``.

    ``peak_ticks`` is the tick at which each whole-body check of a step is deepest for a row. Handed back as ``ticks``
    (per step, [B, any] long), the whole-body checks of a step read those ticks of each row only, so the verdict and
    the peaks then speak for those ticks alone: a row a little away from one already checked keeps its peaks near the
    same ticks, and its clearances cost a few frames instead of the whole step. A HOLD is read at every tick.

    A tick's checks are computed together: every object's box and both feet against all of them in one box test, and
    every check's depth in one table per step, so a scene's object count adds no operations.

    `held` maps an arm to (object name, world-tool-frame-relative object pose).
    Check the carried rigid object's geometry against the scene, every other movable
    and the robot outside its holding hand. The model contains no payload dynamics.

    Balance: a preparatory HOLD keeps its mass centre inside the functional stability region of the stance it starts
    on, each tick at its own hip height. A step's swing is not checked for balance (the stepping model's own phase
    checks, ``deadline_ok``, ``support_ok`` and ``hold_ok``, decide it).
    """
    from cutamp.utils.collision import sphere_to_sphere_overlap
    from cutamp.optimization.ik.projection import collision_penetration
    from cutamp.utils.common import transform_spheres

    held = dict(held or {})
    carried = {name: arm for arm, (name, _) in held.items()}
    objects = world.movables + world.statics
    poses = {obj.name: world.get_object_pose(obj) for obj in objects}
    poses.update(object_poses or {})
    B = len(prediction.tracking_ok)
    kp = world.kinematics.kinematics_config

    foot_body_ids = {arm: spheres_excluding(kp, links)
                     for arm, links in zip(("left", "right"), foot_links(world.model))}
    payload_ids = {arm: payload_body_ids(world, kp, arm) for arm in held}
    head = head_spheres(world)
    head_moves = any(ids.numel() for ids, *_ in head)
    like = world.q_init
    physical_limits = like.new_tensor(_physical_joint_limits(adapter.robot, adapter.names))
    half = like.new_tensor(foot_half_extents(world.model))
    # Every object's box in its own frame and its pose on every row, each as one tensor ([O, 3] and [B, O, 4, 4]; a
    # carried object's pose is written tick by tick below): a tick's objects are boxed and met by the feet together.
    column = {obj.name: k for k, obj in enumerate(objects)}
    local = [_local_box(obj, like) for obj in objects]
    centres, halves = (torch.stack([box[k] for box in local]) if local else like.new_zeros(0, 3) for k in (0, 1))
    placed = (torch.stack([poses[obj.name].reshape(-1, 4, 4).expand(B, -1, -1) for obj in objects], 1)
              if objects else like.new_zeros(B, 0, 4, 4))
    local_spheres = {obj.name: world.get_collision_spheres(obj) for obj in objects
                     if obj in world.movables or obj.name in carried}
    # Bound the largest batched sphere-pair temporary (self, robot/object, payload/object).
    sphere_count = sum(s.shape[-2] for s in local_spheres.values())
    max_pairs = max(1, world.kinematics.get_self_collision_config().collision_pairs.shape[0],
                    kp.link_sphere_idx_map.numel() * sphere_count, sphere_count ** 2)
    validation_chunk = max(1, min(16384, (32 << 20) // max_pairs))
    soles = world.model.sole_frames
    names, totals = [], None
    passed = torch.ones_like(prediction.tracking_ok)
    peak_ticks = []
    for index, step in enumerate(prediction.steps):
        q, _ = adapter.planner(step.trajectory, heading=ROOM)  # the checks are the world's: room coordinates
        T = q.shape[1]
        chosen = torch.arange(B * T, device=q.device)
        if ticks is not None and step.side != "HOLD":
            chosen = (torch.arange(B, device=q.device)[:, None] * T + ticks[index]).flatten().unique()

        per_tick = None  # [checks, B * T]: every whole-body check's depth at every tick read
        moments = []
        for start in range(0, len(chosen), validation_chunk):
            frames = chosen[start:start + validation_chunk]
            rows = frames // T
            valid = step.valid_ticks.flatten()[frames]
            qpart = q.flatten(0, 1)[frames].contiguous()
            fk = world.kinematics.compute_kinematics(world.joint_state(qpart, heading=ROOM))
            if step.side == "HOLD":
                moments.append(fk.robot_com.reshape(-1, 4)[:, :2].clone())

            def link(name, state=fk):
                return state.tool_poses.get_link_pose(name, make_contiguous=True).get_matrix().reshape(-1, 4, 4)

            spheres = fk.robot_spheres.reshape(len(qpart), -1, 4)
            actual_joints = step.trajectory[4].flatten(0, 1)[frames]
            if head_moves:
                p, R = (v.flatten(0, 1)[frames] for v in step.trajectory[:2])
                spheres = _moving_head(spheres, p, R, actual_joints[:, adapter.columns], head)
            body_poses = placed[rows]  # [F, O, 4, 4]
            for name, arm in carried.items():
                grasp = held[arm][1].reshape(-1, 4, 4).expand(B, -1, -1)[rows]
                body_poses[:, column[name]] = link(world.tool_frame_for_arm(arm)) @ grasp
            boxes = body_poses.clone()  # each object's box centre: object_box, every object at once
            boxes[..., :3, 3] += (boxes[..., :3, :3] @ centres[..., None]).squeeze(-1)
            sphere_poses = {name: transform_spheres(local, body_poses[:, column[name]])
                            for name, local in local_spheres.items()}
            fixed = [s for name, s in sphere_poses.items() if name not in carried]
            pen = {
                "joint_hard_limit_rad": torch.maximum(
                    physical_limits[:, 0] - actual_joints, actual_joints - physical_limits[:, 1]
                ).amax(-1).clamp_min(0.),
                "robot_collision_m": collision_penetration(world, spheres, torch.cat(fixed, 1) if fixed else None),
                "body_floor_m": (spheres[..., 3] - spheres[..., 2]).amax(-1).clamp_min(0),
            }
            for name, arm in carried.items():
                obj_s = sphere_poses[name]
                # Only suppress the grasping hand, never the opposite arm or torso.
                pen["payload_robot_" + arm] = sphere_to_sphere_overlap(obj_s, spheres.index_select(1, payload_ids[arm]))
                pen["payload_scene_" + arm] = world.collision_fn(obj_s[:, None].contiguous()).reshape(-1)
                others = [sp for other, sp in sphere_poses.items() if other != name]
                if others:
                    pen["payload_movables_" + arm] = sphere_to_sphere_overlap(obj_s, torch.cat(others, 1))
                pen["payload_floor_" + arm] = (obj_s[..., 3] - obj_s[..., 2]).amax(1).clamp_min(0)
            # Both physical URDF foot boxes at each tick ([F, 2, 4, 4]), including the swing over floor objects,
            # against the floor, the objects, each other and the body. The feet's collision spheres are in the checks
            # above too.
            feet = torch.stack([link(instr) for instr in soles], 1)
            feet[..., :3, 3] += feet[..., :3, 2] * half[2]
            bottom = feet[..., 2, 3] - (feet[..., 2, :3].abs() * half).sum(-1)
            foot_floor = (-0.005 - bottom).clamp_min(0)
            # Floor boxes entirely at/below the support plane are accounted
            # by the 5 mm contact band below. Elevated objects stay active.
            top = boxes[..., 2, 3] + (boxes[..., 2, :3].abs() * halves).sum(-1)
            overlap = -obb_gap(feet[:, :, None], half, boxes[:, None], halves)  # [F, 2, O]
            foot_objects = torch.where(top[:, None] <= 1e-6, 0.0, overlap).clamp_min(0)
            foot_checks = [(-obb_gap(feet[:, 0], half, feet[:, 1], half)).clamp_min(0)]
            for k, arm in enumerate(("left", "right")):
                # Mated ankle/leg is exempt; all upper body, opposite leg and arm
                # poses use actual spheres. Transform those sphere centers into foot.
                body = spheres.index_select(1, foot_body_ids[arm])
                rel = ((body[..., :3] - feet[:, k, None, :3, 3]) @ feet[:, k, :3, :3]).abs() - half
                dist = rel.clamp_min(0.0).norm(dim=-1) + rel.amax(-1).clamp_max(0.0)
                foot_checks.append((body[..., 3] - dist).clamp_min(0).amax(-1))
            # Every check's depth on these frames as one [checks, F] table, in the order of ``names``.
            depths = [torch.stack(tuple(pen.values()))]
            for k in range(len(soles)):
                depths += [foot_floor[None, :, k], foot_objects[:, k].T]
            depths = torch.cat((*depths, torch.stack(foot_checks))).masked_fill(~valid, 0.0)
            if per_tick is None:
                per_tick = q.new_zeros(len(depths), B * T)
                if not names:
                    names += pen
                    for instr in soles:
                        names += [f"{instr}_floor_m"] + [f"{instr}_{obj.name}" for obj in objects]
                    names += ["foot_to_foot_m", "foot_body_left", "foot_body_right",
                              "floor_penetration_m", "landed_height_m", "landed_tilt_rad"]
            per_tick[:, frames] = depths
        per_tick = per_tick.reshape(len(per_tick), B, T)
        peak_ticks.append(per_tick.argmax(2).T.contiguous())
        # The two feet stay within the 5 mm sole contact band throughout and finish
        # flat on the floor to the same tolerance that joins a supported arm motion.
        peaks = torch.cat((per_tick.amax(2), torch.stack((  # [len(names), B]: no depth is below zero
            (-step.sole_height - 0.005).masked_fill(~step.valid_ticks[:, :, None], 0.0).amax((1, 2)).clamp_min(0.0),
            (step.sole_height[:, -1].abs() - 0.005).amax(-1).clamp_min(0.0),
            (step.sole_tilt[:, -1] - 0.05).amax(-1).clamp_min(0.0),
        ))))
        # Measured slight penetration is admissible at ground contact within the
        # same positional tolerance used by planted-sole cuRobo trajectories.
        ground_ok = ((step.sole_height >= -0.005) | ~step.valid_ticks[:, :, None]).all((1, 2))
        landed = (step.sole_height[:, -1].abs() <= 0.005).all(-1) & (step.sole_tilt[:, -1] <= 0.05).all(-1)
        ok = (peaks.amax(0) <= 1e-6) & ground_ok & landed
        if step.side == "HOLD":
            ok &= step.tracking_ok
            ok &= (step.sole_height.abs() <= 0.005).all((1, 2)) & (step.sole_tilt <= 0.05).all((1, 2))
            # The preparatory HOLD keeps its mass centre in its stance's functional stability region, each tick at its
            # own hip height.
            from cutamp.optimization.objective.balance import functional_region_planes, margin_from_support_planes
            from cutamp.robots.model import hip_height_percent

            com = torch.cat(moments).reshape(B, T, 2)
            region = functional_region_planes(step.sole_trace[:, None, 0], world.model.sole_box,
                                              hip_height_percent(world.model, q))
            ok &= (margin_from_support_planes(com, *region) >= 0).all(1)
        else:
            p = step.phases
            ok &= p.deadline_ok & p.support_ok & p.hold_ok
        totals = peaks if totals is None else torch.maximum(totals, peaks)
        passed &= ok
    return {"valid": passed, "penetration": dict(zip(names, totals)), "peak_ticks": peak_ticks}


def model_step_record(adapter, initial, step, command, row=0, *, preparation=None):
    """A CPU replay record for a selected row, including its actual control and whole-body traces."""
    labels = (
        "root_position",
        "root_rotation",
        "root_linear_velocity",
        "root_angular_velocity",
        "joint_position",
        "joint_velocity",
        "previous_actions",
        "observation_history",
        "command_state",
    )

    def array(value):
        # Lists keep the result compatible with both the usual JSON metrics and raw plan pickle.
        return value.detach().cpu().tolist()

    def snapshot(state):
        return {name: array(value[row]) for name, value in zip(labels, state.tensors)}

    ticks = int(step.valid_ticks[row].sum())
    model = adapter.predictor
    record = {
        "foot": step.side,
        "command": array(command[row]),
        "dt_s": CONTROL_DT,
        "step_ticks": int(step.clock[row]),
        "hold_ticks": ticks - int(step.clock[row]),
        "joint_names": list(adapter.names),
        "checkpoint_sha256": model.metadata["checkpoint_sha256"],
        "deployment_sha256": model.metadata["deployment_sha256"],
        "history_source": initial.history_source,
        "dynamics_normalized": array(initial.dynamics[row]),
        "dynamics_raw": array(adapter.raw_context(initial.dynamics[row])),
        "profile": dict(vars(model.profile)),
        "initial": snapshot(initial),
        "terminal": snapshot(step.terminal),
        "actions": array(step.actions[row, :ticks]),
        "trajectory": {name: array(value[row, :ticks]) for name, value in zip(labels, step.trajectory)},
        "issued_soles": array(step.reference[row]),
        "sole_trace": array(step.sole_trace[row, :ticks]),
        "sole_height": array(step.sole_height[row, :ticks]),
        "sole_tilt": array(step.sole_tilt[row, :ticks]),
    }
    if preparation is not None:
        hold = preparation.steps[0]
        frames = int(hold.valid_ticks[row].sum())
        record["preparation"] = {
            "mode": "HOLD",
            "hold_ticks": frames - 1,
            "dt_s": CONTROL_DT,
            "history_source": preparation.initial.history_source,
            "initial": snapshot(preparation.initial),
            "terminal": record["initial"],
            "actions": array(hold.actions[row, : frames - 1]),
            "trajectory": {name: array(value[row, :frames]) for name, value in zip(labels, hold.trajectory)},
            "sole_trace": array(hold.sole_trace[row, :frames]),
            "sole_height": array(hold.sole_height[row, :frames]),
            "sole_tilt": array(hold.sole_tilt[row, :frames]),
            "sole_drift_ok": bool(hold.tracking_ok[row]),
        }
    return record
