"""The frozen bfm_wm step controller and world model, and the sole FK, as experiments/export_t1_landing.py exports
them for cuTAMP. Imported with bfm_wm's Python. Distances are in meters, headings in radians."""

import ast
import hashlib
import sys
import xml.etree.ElementTree as ET
from types import ModuleType

import numpy as np
import torch

CHECKPOINT = "logs/land_r4_d10_al2_s3/ckpt_004000.pt"
URDF = "assets/t1/t1_description/urdf/T1_29dof.urdf"
ACTUATORS = "assets/t1/mujoco/t1_actuators.npz"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class FootFK:
    """Both foot links in bfm_wm joint order, from the vendor URDF."""

    def __init__(self, root, device, rotations):
        self.rotations = rotations
        tree = ast.parse((root / "robot/t1.py").read_text())
        names = next(
            ast.literal_eval(n.value)
            for n in tree.body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "T1_JOINT_NAMES"
        )
        joints = {j.find("child").get("link"): j for j in ET.parse(root / URDF).findall("joint")}
        chains = []
        for side in ("left", "right"):
            link = side + "_ankle_roll_link"
            chain = []
            while link != "trunk":
                j = joints[link]
                assert np.allclose(np.fromstring(j.find("origin").get("rpy"), sep=" "), 0)
                raw_name = j.get("name").removesuffix("_joint")
                name = "Waist" if raw_name == "waist_yaw" else raw_name.title()
                chain.append(
                    (
                        names.index(name),
                        np.fromstring(j.find("origin").get("xyz"), sep=" "),
                        np.fromstring(j.find("axis").get("xyz"), sep=" "),
                    )
                )
                link = j.find("parent").get("link")
            chains.append(chain[::-1])
        self.indices = torch.tensor([[j[0] for j in c] for c in chains], device=device)
        self.offset, self.axis = [
            torch.tensor(np.array([[j[k] for j in c] for c in chains]), dtype=torch.float32, device=device)
            for k in (1, 2)
        ]

    def forward(self, p, R, v, w, q, qd):
        p, R, v, w = (a.unsqueeze(1) for a in (p, R, v, w))
        joint_R = self.rotations.axis_angle_to_mat(self.axis, q[:, self.indices])
        rates = qd[:, self.indices]
        for i in range(self.indices.shape[1]):
            offset = self.rotations.mv3(R, self.offset[:, i])
            p = p + offset
            v = v + torch.cross(w.expand_as(offset), offset, dim=-1)
            w = w + self.rotations.mv3(R, self.axis[:, i]) * rates[:, :, i, None]
            R = R @ joint_R[:, :, i]
        return p, R, v, w


class Model:
    def __init__(self, root, checkpoint, device):
        sys.path.insert(0, str(root))
        # motion and mdp import Kinematics for annotations. The default class loads
        # a simulator; this isolated command supplies the vendor-URDF implementation.
        kin_module = ModuleType("robot.kinematics")
        kin_module.Kinematics = FootFK
        sys.modules[kin_module.__name__] = kin_module
        from src import landing
        from src.mdp import obs_dim
        from src.motion import CONTROL_DT
        from src.networks import Policy, WorldModel
        from utils import rotations
        from utils.export_landing import LandNet

        ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
        args = ck["args"]
        self.device = device
        self.landing = landing
        self.rotations = rotations
        self.hist = args["hist"]
        self.training_window = args["wm_window"]
        with np.load(root / ACTUATORS) as data:
            self.q0 = torch.as_tensor(data["default_q"].copy(), dtype=torch.float32, device=device)
        J = len(self.q0)
        self.kin = FootFK(root, device, rotations)

        def widths(name):
            return [int(s) for s in args[name].split(",")]

        pi = Policy(
            obs_dim(J),
            args["goal_frames"] * (15 + 2 * J),
            J,
            hist=self.hist,
            enc_hidden=widths("enc_hidden"),
            dec_hidden=widths("dec_hidden"),
            vel=True,
            land=True,
        )
        self.wm = WorldModel(J, 38, 2, widths("wm_hidden"), CONTROL_DT)
        pi.load_state_dict(ck["pi"])
        self.wm.load_state_dict(ck["wm"])
        self.wm.eval().requires_grad_(False).to(device)
        self.policy = (
            LandNet(pi, self.kin, [0, 1], self.q0, landing.LandingCfg(), 20.0).eval().requires_grad_(False).to(device)
        )

    def observation(self, physical, previous):
        _, R, _, w, q, qd = physical
        return torch.cat(
            (q - self.q0, qd, self.rotations.mv3(R.transpose(-1, -2), w), -R[:, 2, :], previous[:, : len(self.q0)]), -1
        )

    def pose(self, physical):
        return self.landing.soles(*self.kin.forward(*physical))["pose"]

    def reset(self, count):
        def zero(*shape):
            return torch.zeros(*shape, device=self.device)

        joint = self.q0.expand(count, -1)
        pos = zero(count, 3)
        pos[:, 2] = 0.688
        physical = (
            pos,
            torch.eye(3, device=self.device).repeat(count, 1, 1),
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
