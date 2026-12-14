"""The frozen bfm_wm step controller, world model and sole FK of one robot, as export.py exports them for cuTAMP."""

import ast
import dataclasses
import hashlib
import importlib
import math
import sys

import numpy as np
import torch


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def constant(path, name):
    """Return the literal assigned to ``name`` at the top of the Python file ``path``, read without importing it."""
    tree = ast.parse(path.read_text())
    return next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == name
    )


class FootFK:
    """Forward kinematics of both foot links from the trunk, in bfm_wm joint order."""

    def __init__(self, chains, device, rotations):
        self.rotations = rotations
        self.indices = torch.tensor([[b[0] for b in c] for c in chains], device=device)
        self.offset, self.fixed, self.axis = [
            torch.tensor(np.array([[b[k] for b in c] for c in chains]), dtype=torch.float32, device=device)
            for k in (1, 2, 3)
        ]
        # the bodies whose fixed rotation is not the identity in either leg
        self.turned = [i for i in range(len(chains[0])) if not all(np.array_equal(c[i][2], np.eye(3)) for c in chains)]

    @classmethod
    def from_mjcf(cls, path, names, feet, device, rotations):
        """Build the FK from the MuJoCo model at ``path``, from the floating root down to each of ``feet``."""
        import mujoco

        m = mujoco.MjModel.from_xml_path(str(path))
        chains = []
        for foot in feet:
            body, chain = m.body(foot).id, []
            while m.jnt_type[m.body_jntadr[body]] != mujoco.mjtJoint.mjJNT_FREE:
                j = m.body_jntadr[body]
                assert m.body_jntnum[body] == 1 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE, m.body(body).name
                assert not m.jnt_pos[j].any(), f"{m.joint(j).name} is anchored away from its body's origin"
                fixed = np.zeros(9)
                mujoco.mju_quat2Mat(fixed, m.body_quat[body])
                chain.append((names.index(m.joint(j).name), m.body_pos[body].copy(), fixed.reshape(3, 3),
                              m.jnt_axis[j].copy()))
                body = m.body_parentid[body]
            chains.append(chain[::-1])
        assert len(chains[0]) == len(chains[1]), "the two legs' chains differ in length"
        return cls(chains, device, rotations)

    def forward(self, p, R, v, w, q, qd):
        p, R, v, w = (a.unsqueeze(1) for a in (p, R, v, w))
        joint_R = self.rotations.axis_angle_to_mat(self.axis, q[:, self.indices])
        rates = qd[:, self.indices]
        for i in range(self.indices.shape[1]):
            offset = self.rotations.mv3(R, self.offset[:, i])
            p = p + offset
            v = v + torch.cross(w.expand_as(offset), offset, dim=-1)
            if i in self.turned:
                R = R @ self.fixed[:, i]
            w = w + self.rotations.mv3(R, self.axis[:, i]) * rates[:, :, i, None]
            R = R @ joint_R[:, :, i]
        return p, R, v, w


def pitch_rotation(pitch, device):
    """Return the rotation about y by ``pitch``."""
    c, s = math.cos(pitch), math.sin(pitch)
    return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=device)


class Model:
    """The checkpoint's step controller and world model on the robot spec ``spec_module``, with its MuJoCo sole FK."""

    def __init__(self, root, spec_module, checkpoint, device):
        sys.path.insert(0, str(root))
        from robot.spec import check_robot_numbers
        from src import landing
        from src.dr import XiLayout
        from src.mdp import obs_dim
        from src.motion import CONTROL_DT
        from src.networks import Policy, WorldModel, policy_kwargs
        from utils import rotations
        from utils.export_landing import LandNet

        spec = importlib.import_module(spec_module).SPEC
        landing.use_robot(spec)  # sets the module's sole box before anything reads it
        ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
        args = ck["args"]
        if args["robot"] != spec.name:
            raise ValueError(f"The checkpoint was trained on robot {args['robot']!r}, not {spec.name!r}")
        check_robot_numbers(spec, args.get("robot_numbers"))
        self.spec, self.device, self.landing, self.rotations = spec, device, landing, rotations
        self.hist = args["hist"]
        self.q0 = torch.tensor(spec.default_joint_pos_list(), dtype=torch.float32, device=device)
        J = spec.num_joints
        names = list(spec.joint_names)
        self.kin = FootFK.from_mjcf(spec.mjcf_path, names, spec.feet, device, rotations)
        self.layout = XiLayout(spec, "cpu")
        # the start's height and pitch, from robot_cfg's initial state
        init = spec.robot_cfg().init_state
        w, x, y, z = init.rot
        assert x == 0 and z == 0, f"{spec.name}'s start rotation {init.rot} is not a pitch"
        self.standing = {"height": float(init.pos[2]), "pitch": 2 * math.atan2(y, w)}

        def widths(name):
            return [int(s) for s in args[name].split(",")]

        # the goal width is src/motion.py MotionLib.goal_dim
        pi = Policy(obs_dim(J), args["goal_frames"] * (15 + 2 * J), J, hist=self.hist,
                    enc_hidden=widths("enc_hidden"), dec_hidden=widths("dec_hidden"), **policy_kwargs(args, spec))
        assert spec.n_prev_actions == 2, "tick keeps two previous actions"
        self.wm = WorldModel(J, self.layout.dim, spec.n_prev_actions, widths("wm_hidden"), CONTROL_DT)
        inputs = ck["wm"]["net.0.weight"].shape[1]
        if inputs != self.wm.in_dim:
            raise ValueError(f"The checkpoint's world model reads {inputs} inputs; {spec.name}'s gives "
                             f"{self.wm.in_dim} with a {self.layout.dim}-number context")
        pi.load_state_dict(ck["pi"])
        self.wm.load_state_dict(ck["wm"])
        self.wm.eval().requires_grad_(False).to(device)
        # the landing config as MDP.enable_landing sets it, with reach_prob from training's --land_reach
        self.cfg = dataclasses.replace(landing.LandingCfg(), **spec.landing,
                                       reach_prob=float(args.get("land_reach", 0.0)))
        assert self.cfg.derived == args.get("land_derived", True), "the encoder's derived inputs differ from training's"
        clip = constant(root / "utils/velocity_rig.py", "ACTION_CLIP")  # training's action clamp
        self.policy = LandNet(pi, self.kin, [0, 1], self.q0, self.cfg, clip).eval().requires_grad_(False).to(device)

    def observation(self, physical, previous):
        _, R, _, w, q, qd = physical
        return torch.cat(
            (q - self.q0, qd, self.rotations.mv3(R.transpose(-1, -2), w), -R[:, 2, :], previous[:, : len(self.q0)]), -1
        )

    def pose(self, physical):
        return self.landing.soles(*self.kin.forward(*physical))["pose"]

    def reset(self, count):
        """Return ``count`` robots at rest at the spec's start, with a fresh history and a zero clock."""
        def zero(*shape):
            return torch.zeros(*shape, device=self.device)

        joint = self.q0.expand(count, -1)
        pos = zero(count, 3)
        pos[:, 2] = self.standing["height"]
        physical = (
            pos,
            pitch_rotation(self.standing["pitch"], self.device).repeat(count, 1, 1),
            zero(count, 3),
            zero(count, 3),
            joint,
            torch.zeros_like(joint),
        )
        previous = zero(count, 2 * len(self.q0))
        history = self.observation(physical, previous)[:, None].repeat(1, self.hist, 1)
        return (*physical, previous, history, zero(count, 8))

    def tick(self, trajectory, cmd, context):
        *physical, previous, history, state = trajectory
        action, next_state = self.policy(history, cmd, state)
        physical = self.wm.step(physical, action, previous, context)
        previous = torch.cat((action, previous[:, : len(self.q0)]), -1)
        history = torch.cat((history[:, 1:], self.observation(physical, previous)[:, None]), 1)
        return (*physical, previous, history, next_state)
