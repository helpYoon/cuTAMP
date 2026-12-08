"""Offline, grasp-independent FK sampling of a robot's hand reach on planted soles (the hand reach map's samples)."""

import hashlib
from typing import NamedTuple

import numpy as np
import roma
import torch
from curobo._src.cost.cost_self_collision import SelfCollisionCost
from curobo._src.cost.cost_self_collision_cfg import SelfCollisionCostCfg
from curobo.config_io import load_yaml
from curobo.kinematics import Kinematics
from curobo.types import DeviceCfg, JointState
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from yourdfpy import URDF

from cutamp.optimization.objective.balance import functional_region_planes, hand_poses, margin_from_support_planes
from cutamp.optimization.ik.projection import _sole_residual_and_jacobian, gn_project_balanced
from cutamp.problem.tamp_world import TAMPWorld
from cutamp.problem.utils import TAMPEnvironment, load_env, resolve_env_path
from cutamp.robots import curobo_cfg, get_kinematics, load_container
from cutamp.robots.envelope import ENVELOPES_DIR
from cutamp.robots.model import joint_span, hip_height_percent, load_sweep_volume
from cutamp.stepping.chart import ROOM
from cutamp.stepping.step_set import source_urdf
from cutamp.stepping.step_validation import leg_joints
from cutamp.utils.common import sole_matrices


class PostureSeed(NamedTuple):
    """A crouch's sagittal angles, rad: the trunk pitch it adds to home's base pitch, and the knee and ankle pitch."""
    trunk_pitch: float
    knee_pitch: float
    ankle_pitch: float


# "standing" is the model's home: its leg angles and base pitch. Each crouch closes the sagittal chain for a flat foot
# from its knee and ankle pitch and its trunk pitch over home's. Hip flexion in the deep squat moves the pelvis back
# while the trunk pitches forward. Each fitted stance is screened below.
POSTURES = {
    "standing": None,
    "crouch_0.30": PostureSeed(0.0, 1.00, -.50),
    "crouch_0.60": PostureSeed(0.0, 1.60, -.80),
    "deep_squat_hinge": PostureSeed(.60, 1.97, -.45),
}
SOLE_POS_TOL_M = 0.0003
SOLE_ANGLE_TOL_RAD = 0.001
GROWTH_VOXEL_M = 0.015  # the growth's cells (reach_map.py saves coarser ones)
GROWTH_EXTENT_M = 2.4   # its grid: this far from the stance frame's origin on x and y, and this high
GROWTH_BATCH = 4096     # hand targets per IK call
LEAN_ROUNDING_RAD = 1e-4


def _sole_transforms(soles):
    transforms = np.tile(np.eye(4), (2, 1, 1))
    for mat, (x, y, yaw) in zip(transforms, soles):
        c, s = np.cos(yaw), np.sin(yaw)
        mat[:2, :2] = [[c, -s], [s, c]]
        mat[:2, 3] = [x, y]
    return transforms


def _hand_hulls(model, locked_joints):
    """Per arm, the vertices supporting its locked hand (the meshes of ``model.hand_links``, in the URDF the cuRobo
    config names, resolved under ``model.mesh_root``) in every direction, in its tool frame; and the mesh files."""
    urdf = URDF.load(str(source_urdf(model)), filename_handler=lambda fname: str(model.mesh_root / fname),
                     load_collision_meshes=False)
    urdf.update_cfg(locked_joints)
    hulls, assets = {}, []
    for arm, tool in model.tool_frames.items():
        vertices = []
        for link in model.hand_links[arm]:
            nodes = [node for node in urdf.scene.graph.nodes_geometry if urdf.scene.graph.transforms.parents[node] == link]
            if not nodes:
                raise ValueError(f"Missing hand mesh for {link}")
            for node in nodes:
                _, geometry = urdf.scene.graph[node]
                local = urdf.scene.geometry[geometry].vertices
                pose = urdf.get_transform(node, frame_from=tool)
                vertices.append(local @ pose[:3, :3].T + pose[:3, 3])
            assets.extend(model.mesh_root / vis.geometry.mesh.filename for vis in urdf.link_map[link].visuals)
        points = np.concatenate(vertices)
        hulls[arm] = points[ConvexHull(points).vertices]
    return hulls, assets


def floor_world(model):
    """``model`` at home over nothing but the floor (``blocks``'s), without grasps: the world the growth's IK reads."""
    floor = [obj for obj in load_env(resolve_env_path("blocks")).statics if obj.name == "floor"]
    cfg = DeviceCfg()
    return TAMPWorld(env=TAMPEnvironment("floor", [], floor, {"Movable": [], "Surface": []}, frozenset()),
                     device_cfg=cfg, robot=load_container(model, cfg),
                     q_init=torch.as_tensor(model.home, dtype=torch.float32, device=cfg.device), grasps={})


class HandMapSampler:
    """Sample a robot's arm and waist joints about physically planted upright and crouched poses with native cuRobo.
    Every sample keeps both soles where its posture planted them: the base is solved again for the drawn waist."""

    def __init__(self, model, samples=8192, seed=3, device="cuda"):
        if int(samples) != samples or samples < 1:
            raise ValueError("samples must be a positive integer")
        self.samples = int(samples)
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("Offline hand map sampling requires cuRobo on a CUDA device.")
        self.model = model
        self.cfg = DeviceCfg(device=self.device)
        self.kin = get_kinematics(model, self.cfg)
        self.leg_kin = Kinematics(self.kin.config, compute_jacobian=True, compute_spheres=False)
        self.pose_kin = Kinematics(self.kin.config, compute_spheres=False)  # the base solve's sole poses
        self.self_cost = SelfCollisionCost(SelfCollisionCostCfg(
            weight=self.cfg.to_device([1.0]), device_cfg=self.cfg,
            self_collision_kin_config=self.kin.get_self_collision_config(),
        ))
        self.joint_names = list(model.joint_names)
        self.limits = self.kin.get_joint_limits().position.cpu().numpy()
        self.home = np.asarray(model.home)
        self.sole_idx = tuple(self.kin.tool_frames.index(link) for link in model.sole_frames)
        home_poses = self._feet(self._fk(self.kin, self.cfg.to_device(self.home)))[0].cpu().numpy()
        self.home_soles = np.column_stack((home_poses[:, :2, 3], np.arctan2(home_poses[:, 1, 0], home_poses[:, 0, 0])))
        self.sole_box = model.sole_box
        # The floating base's coordinates: x, y, z, then pitch, roll and yaw (R = Ry(pitch) Rx(roll) Rz(yaw)).
        self.base_index = [self.joint_names.index(f"base_j_{a}") for a in ("x", "y", "z", "pitch", "roll", "yaw")]
        # Each leg's joints: hip pitch, roll and yaw, knee, ankle pitch and roll.
        self.leg_index = [[self.joint_names.index(n) for n in leg] for leg in leg_joints(model)]
        # The sampled trunk joints: the body's joints that are not the legs' (T1: Waist; T2: its pitch, roll, yaw).
        legs = set(model.joint_names[model.legs])
        self.waist_index = joint_span(model.joint_names, [n for n in model.joint_names[model.body] if n not in legs])
        locked = {joint: value for joint, value in curobo_cfg(model)["robot_cfg"]["kinematics"]["lock_joints"].items()
                  if joint != model.heading_joint}  # the source URDF has no heading joint
        hulls, mesh_assets = _hand_hulls(model, locked)
        self.gripper_hulls = {arm: torch.as_tensor(points, device=self.device) for arm, points in hulls.items()}
        self.contact_offset = {}
        for arm, path in model.sweep_volume.items():
            asset = load_sweep_volume(path)
            self.contact_offset[arm] = self.cfg.to_device(
                (np.array(asset["base_from_G"]) @ [*asset["offset_mid"], 1.0])[:3])
        arm_dof = {len(model.joint_names[arm]) for arm in (model.left_arm, model.right_arm)}
        if len(arm_dof) != 1:
            raise ValueError(f"{model.name}: the two arms have {sorted(arm_dof)} joints; the draw needs one count")
        self.arm_dof = arm_dof.pop()
        waist_dof = len(model.joint_names[self.waist_index])
        self.draws = torch.quasirandom.SobolEngine(self.arm_dof + waist_dof, scramble=True, seed=seed).draw(
            self.samples).to(self.device)
        kinematics = load_yaml(str(model.cfg_path))["robot_cfg"]["kinematics"]
        envelope = ENVELOPES_DIR / f"{model.envelope.name}.yml"
        assets = [model.cfg_path, source_urdf(model), model.asset_root / kinematics["collision_spheres"],
                  *([envelope] if envelope.is_file() else []), *dict.fromkeys(model.sweep_volume.values()),
                  *mesh_assets]
        self.metadata = {
            "backend": f"cuRobo {model.robot.upper()} {model.name}", "device": torch.cuda.get_device_name(self.device),
            "joint_names": self.joint_names, "seed": seed, "samples_per_arm_posture": self.samples,
            "posture_seed_rad": {name: self._seed(seed)._asdict() for name, seed in POSTURES.items()},
            "gripper_floor_check": "both locked hands, minimum URDF mesh vertex z of the model's hand_links >= 0 m",
            "gripper_hull_vertices": {arm: len(points) for arm, points in hulls.items()},
            "balance": "the CoM inside the functional stability region (cutamp.optimization.objective.balance.functional_region_planes)",
            "sole_box_m": self.sole_box,
            "foot_height_m": model.foot_box[2],
            "sole_position_tolerance_m": SOLE_POS_TOL_M, "sole_angle_tolerance_rad": SOLE_ANGLE_TOL_RAD,
            # File names only: the T2's meshes live outside the repository.
            "asset_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in assets},
        }

    def _seed(self, posture):
        """``posture``'s absolute trunk (base) pitch, knee pitch and ankle pitch, rad: home's for None (standing),
        else the crouch's knee and ankle and its trunk pitch added to home's."""
        pitch = self.home[self.base_index[3]]
        if posture is None:
            _, _, _, knee, ankle, _ = self.leg_index[0]
            return PostureSeed(pitch, self.home[knee], self.home[ankle])
        return PostureSeed(pitch + posture.trunk_pitch, posture.knee_pitch, posture.ankle_pitch)

    def _fk(self, kin, q):
        return kin.compute_kinematics(JointState.from_position(q.reshape(-1, len(self.joint_names)).contiguous(),
                                                                joint_names=self.joint_names))

    def _feet(self, state):
        return sole_matrices(state.tool_poses, self.model.sole_frames, -1)

    def _planted_pose(self, goals, posture):
        """The conf of ``posture`` (a crouch's :class:`PostureSeed`, or None: home's legs and base pitch) whose soles
        are at ``goals`` [2, 4, 4], or None where the refit leaves a sole off its goal."""
        q0 = self.home.copy()
        if posture is not None:
            # Close the sagittal chain for a flat foot, then refit both legs for the requested split and yaw.
            pitch, knee, ankle = self._seed(posture)
            q0[self.base_index[3]] = pitch
            for hip_i, _, _, knee_i, ankle_i, _ in self.leg_index:
                q0[hip_i], q0[knee_i], q0[ankle_i] = -(pitch + knee + ankle), knee, ankle
        xyz = self.base_index[:3]
        feet = self._feet(self._fk(self.kin, self.cfg.to_device(q0)))[0]
        q0[xyz] += (goals[:, :3, 3] - feet[:, :3, 3]).mean(0).cpu().numpy()
        # Keep the trunk pitch and let the floating base translate over both 6-DOF legs.
        active = np.array(sorted([*xyz, *(i for leg in self.leg_index for i in leg)]))
        lo, hi = self.limits[:, active]
        seed = np.clip(q0[active], lo, hi)
        mask = torch.ones((1, len(q0)), device=self.device)
        cache_x, cache_r, cache_j = None, None, None

        def linearize(x):
            nonlocal cache_x, cache_r, cache_j
            if cache_x is None or not np.array_equal(x, cache_x):
                q = q0.copy()
                q[active] = x
                state = self._fk(self.leg_kin, self.cfg.to_device(q))
                residual, jac = _sole_residual_and_jacobian(state, self.sole_idx, goals, mask)
                cache_x = x.copy()
                # A weak posture prior resolves redundant translations and preserves the requested squat depth.
                cache_r = np.r_[-residual[0].cpu().double().numpy(), .001 * (x - seed)]
                cache_j = np.vstack((jac[0].cpu().double().numpy()[:, active], .001 * np.eye(len(active))))
            return cache_r, cache_j

        out = least_squares(lambda x: linearize(x)[0], seed, jac=lambda x: linearize(x)[1],
                            bounds=(lo, hi), max_nfev=90, gtol=1e-10, ftol=1e-11, xtol=1e-10)
        q0[active] = out.x
        error = linearize(out.x)[0][:12].reshape(2, 6)
        if np.max(np.linalg.norm(error[:, :3], axis=1)) > SOLE_POS_TOL_M:
            return None
        if np.max(np.linalg.norm(error[:, 3:], axis=1)) > SOLE_ANGLE_TOL_RAD:
            return None
        return self.cfg.to_device(q0)

    def _base_on_soles(self, q, posture_q):
        """``[N, 6]`` base coordinates that put each conf of ``q`` [N, dof] on ``posture_q``'s soles:
        world_from_trunk = world_from_sole(posture_q) @ inverse(trunk_from_sole(q)), with trunk_from_sole read from FK
        with the base at zero (the trunk on the world frame, :func:`cutamp.robots.model.trunk_pose_from_q`). The legs
        do not move, so one sole placed places both. In float64: cuRobo turns TF32 matmuls on."""
        world_from_sole = self._feet(self._fk(self.pose_kin, posture_q))[0, 0].double()
        at_zero = q.clone()
        at_zero[:, self.base_index] = 0.0
        trunk_from_sole = self._feet(self._fk(self.pose_kin, at_zero))[:, 0].double()
        world_from_trunk = world_from_sole @ torch.linalg.inv(trunk_from_sole)
        angles = roma.rotmat_to_euler("YXZ", world_from_trunk[:, :3, :3])  # intrinsic: (pitch, roll, yaw)
        return torch.cat((world_from_trunk[:, :3, 3], angles), -1).to(q.dtype)

    def _arm_samples(self, posture_q, arm):
        q = posture_q.repeat(self.samples, 1)
        arm_slice = self.model.left_arm if arm == "left" else self.model.right_arm
        lower, upper = self.cfg.to_device(self.limits)
        q[:, arm_slice] = torch.lerp(lower[arm_slice], upper[arm_slice], self.draws[:, :self.arm_dof])
        q[:, self.waist_index] = torch.lerp(lower[self.waist_index], upper[self.waist_index],
                                            self.draws[:, self.arm_dof:])
        # The legs hang from the waist: turning it moves them with the trunk held, so the base moves the trunk instead.
        q[:, self.base_index] = self._base_on_soles(q, posture_q)
        q[0] = posture_q
        return q

    def _contact(self, state, arm):
        frame = state.tool_poses.get_link_pose(self.model.tool_frames[arm], make_contiguous=True)
        mat = frame.get_matrix().reshape(-1, 4, 4)
        return mat[:, :3, :3] @ self.contact_offset[arm] + mat[:, :3, 3]

    def _gripper_clearance(self, state, arm):
        frame = state.tool_poses.get_link_pose(self.model.tool_frames[arm], make_contiguous=True)
        z_row = frame.get_matrix().reshape(-1, 4, 4)[:, 2].double()
        # The minimum height over a mesh is attained at one of its convex hull vertices.
        return z_row[:, 3] + (z_row[:, :3] @ self.gripper_hulls[arm].T).amin(1)

    def _accepted(self, q, arm, goals, on_soles):
        """The map's checks on the confs ``q`` ``[n, dof]``, ``arm`` the hand whose contact point is read, the soles to be
        at ``goals`` ``[2, 4, 4]`` = ``on_soles`` ``[2, 3]`` (x, y, yaw): ``(valid [n], contact points [n, 3], balance
        margins [n])``."""
        lower, upper = self.cfg.to_device(self.limits)
        state = self._fk(self.kin, q)
        spheres = state.robot_spheres
        self.self_cost.setup_batch_tensors(len(q), 1)
        collision = self.self_cost.forward(spheres).reshape(len(q), -1).amax(1)
        min_height = (spheres[..., 2] - spheres[..., 3]).reshape(len(q), -1).amin(1)
        xy = state.robot_com.reshape(len(q), 4)[:, :2]
        # The planner's own balance requirement, at each sample's hip height.
        margin = margin_from_support_planes(xy, *functional_region_planes(
            on_soles.expand(len(q), 2, 3), self.sole_box, hip_height_percent(self.model, q)))
        feet = self._feet(state)
        pos_error = (feet[:, :, :3, 3] - goals[:, :3, 3]).norm(dim=-1).amax(1)
        # The Frobenius distance of rotations is 2 sqrt(2) sin(angle/2).
        rot_error = (feet[:, :, :3, :3] - goals[:, :3, :3]).norm(dim=(-2, -1)).amax(1)
        valid = ((q >= lower - 1e-7) & (q <= upper + 1e-7)).all(1)
        valid &= (collision == 0) & (min_height >= 0) & (margin >= 0)
        for hand in self.gripper_hulls:
            valid &= self._gripper_clearance(state, hand) >= 0
        valid &= (pos_error <= SOLE_POS_TOL_M) & (rot_error <= 2*np.sqrt(2)*np.sin(SOLE_ANGLE_TOL_RAD/2))
        return valid, self._contact(state, arm), margin

    def _stance(self, soles):
        """``soles`` (left and right x, y, yaw) checked, as the sole frames ``[2, 4, 4]`` and as themselves ``[2, 3]``,
        on the device."""
        soles = np.asarray(soles, dtype=float)
        if soles.shape != (2, 3) or not np.isfinite(soles).all():
            raise ValueError("soles must contain finite left/right x, y, yaw")
        return self.cfg.to_device(_sole_transforms(soles)), self.cfg.to_device(soles)

    @torch.no_grad()
    def map_stance(self, soles):
        """Return accepted witnesses in the supplied stance-local coordinates, one batch per arm and posture."""
        goals, on_soles = self._stance(soles)
        batches = []
        for posture, seed in POSTURES.items():
            posture_q = self._planted_pose(goals, seed)
            if posture_q is None:
                continue
            for arm in ("left", "right"):
                chunks = []
                for q in self._arm_samples(posture_q, arm).split(4096):
                    valid, points, margin = self._accepted(q, arm, goals, on_soles)
                    chunks.append(tuple(x[valid].cpu().numpy() for x in (points, q, margin)))
                points, configs, margins = (np.concatenate(a) for a in zip(*chunks))
                batches.append({"arm": arm, "posture": posture, "points": points, "q": configs, "margin": margins})
        return batches

    @torch.no_grad()
    def grow(self, soles, batches, voxel=GROWTH_VOXEL_M):
        """The witnesses of ``batches`` (:meth:`map_stance`'s, on the same ``soles``) grown over cells of ``voxel``
        metres with the planner's IK: one batch per arm, posture ``grown``, one witness a cell, the batches' cells
        included.

        From a cell's witness the hand moves, its turn kept, until its contact point is at the centre of an empty
        neighbour, by one :func:`~cutamp.optimization.ik.projection.gn_project_balanced`, ``GROWTH_BATCH`` targets a
        call. Where the result passes the map's checks (:meth:`_accepted`) and leans the trunk no further back than the
        witness, or than home where that one leans forward, it fills the cell its contact point landed in. Each side of
        each cell is tried once, so the growth ends by itself."""
        goals, on_soles = self._stance(soles)
        world = floor_world(self.model)
        pitch, home_pitch = self.base_index[3], float(self.home[self.base_index[3]])
        half = round(GROWTH_EXTENT_M / voxel)
        size = torch.tensor([2*half, 2*half, half], device=self.device)
        origin = torch.tensor([half, half, 0], device=self.device)
        sides = torch.cat((torch.eye(3, device=self.device), -torch.eye(3, device=self.device))).long()

        def cells_of(points):
            return (points.double() / voxel).floor().long() + origin

        def inside(cells):
            return ((cells >= 0) & (cells < size)).all(1)

        def key(cells):
            return (cells[:, 0] * size[1] + cells[:, 1]) * size[2] + cells[:, 2]

        def first_of_each(keys):
            """The rows of ``keys`` that are the first with their value."""
            order = keys.argsort(stable=True)
            new = torch.ones_like(keys, dtype=torch.bool)
            new[1:] = keys[order][1:] != keys[order][:-1]
            return order[new]

        grown = []
        for arm in ("left", "right"):
            q, points, margin = (torch.cat([self.cfg.to_device(b[name]) for b in batches if b["arm"] == arm])
                                 for name in ("q", "points", "margin"))
            cells = cells_of(points)
            if not inside(cells).all():
                raise ValueError("a witness lies outside the growth's grid (GROWTH_EXTENT_M)")
            rows = first_of_each(key(cells))
            q, points, margin, cells = q[rows], points[rows], margin[rows], cells[rows]
            filled = torch.zeros(int(size.prod()), dtype=torch.bool, device=self.device)
            filled[key(cells)] = True
            front = torch.arange(len(q), device=self.device)
            while len(front):
                targets = (cells[front, None] + sides).reshape(-1, 3)
                sources = front.repeat_interleave(len(sides))
                empty = inside(targets)
                empty[empty.clone()] = ~filled[key(targets[empty])]
                sources, targets = sources[empty], targets[empty]
                found = []
                for source, target in zip(sources.split(GROWTH_BATCH), targets.split(GROWTH_BATCH)):
                    still = ~filled[key(target)]
                    source, target = source[still], target[still]
                    if not len(source):
                        continue
                    pose = hand_poses(world, q[source], (arm,), heading=ROOM)
                    centre = (target - origin + 0.5) * voxel
                    pose[:, :3, 3] += (centre - points[source]).to(pose)
                    moved = gn_project_balanced(world, q[source], pose, (arm,),
                                                stances=on_soles.expand(len(source), 2, 3), heading=ROOM).to(q)
                    valid, at, clear = self._accepted(moved, arm, goals, on_soles)
                    valid &= (moved[:, pitch] - home_pitch
                              >= (q[source, pitch] - home_pitch).clamp(max=0) - LEAN_ROUNDING_RAD)
                    landed = cells_of(at)
                    valid &= inside(landed)
                    rows = valid.nonzero()[:, 0]
                    rows = rows[~filled[key(landed[rows])]]
                    rows = rows[first_of_each(key(landed[rows]))]
                    filled[key(landed[rows])] = True
                    found.append((moved[rows], at[rows], clear[rows], landed[rows]))
                known = len(q)
                if found:
                    q, points, margin, cells = (torch.cat((old, *new)) for old, new in zip(
                        (q, points, margin, cells), zip(*found)))
                front = torch.arange(known, len(q), device=self.device)
            grown.append({"arm": arm, "posture": "grown", "points": points.cpu().numpy(), "q": q.cpu().numpy(),
                          "margin": margin.cpu().numpy()})
        return grown
