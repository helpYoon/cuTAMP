"""The kinematic set of a step: which relative stances the legs can stand in and swing to.

A relative stance ``c = (x, y, yaw)`` is the swung (left) sole's pose in the planted (right) sole's frame; a right swing
reads the mirror. The set is computed from a robot's planning model on a grid and stored as a signed distance (metres,
negative inside, yaw counted at :func:`rho` per radian). Every robot fact it uses is read from the model's files: the
sole box from its URDF, the home width and the mid-sole from its cuRobo YAML, the limits from cuRobo, the IK's joint
weights from ``human_posture.json``. :func:`step_set_fingerprint` hashes what those files say; :func:`load_step_set`
refuses an asset built from other content.

Method. The planner's own IK, the
balance-first projection (:func:`~cutamp.optimization.ik.projection.gn_project_balanced`) with no hand target, solves a
stance: both soles on their targets, the centre of mass inside the planner's functional stability region (at the
posture's hip height), out of collision with itself and the floor, and, last (level 5), every free joint pulled toward
the standing posture by the human posture cost's weights, so the weights decide which joints take up a stance. A cell is in a set only when a configuration found
passes :func:`_check`, which recomputes every condition from forward kinematics (an existence proof): the soles within
``TOL_POS`` and ``TOL_ROT``, the limits, the CoM in the functional region, and, by the planner's collision measure
(:func:`~cutamp.optimization.ik.projection.collision_penetration`), no overlap of the robot with itself or the floor.
The sets: ``planner``
(the full test) and ``lift25`` (the left sole flat 2.5 cm up, no centre-of-mass test). The kinematic set K is the cells in
both and in the piece of the lifted set that holds home.
"""

import hashlib
import json
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from curobo.config_io import load_yaml
from curobo.kinematics import Kinematics
from curobo.types import JointState

from cutamp.optimization.objective.balance import functional_region_planes, margin_from_support_planes
from cutamp.optimization.ik.projection import _sole_residual_and_jacobian, collision_penetration, gn_project_balanced
from cutamp.robots.model import RobotModel, hip_height_percent, posture_sha1
from cutamp.robots.curobo import get_kinematics
from cutamp.stepping.stance import STEP_LIFT, stance_joint_limits
from cutamp.stepping.step_validation import leg_joints
from cutamp.utils.common import action_4dof_to_mat4x4, sole_matrices, strict_fp32


def rho(model: RobotModel) -> float:
    """m per rad: a yaw change counted as travel of the sole's toe; a robot fact (the sole's half length)."""
    return model.sole_box[0] / 2


#: Tolerances of the exact test, tighter than the planner's sole tolerance (balance.SOLE_POS_TOL / ROT_TOL).
TOL_POS, TOL_ROT, TOL_PEN = 5e-4, 2e-3, 1e-6


class StepSetMismatch(ValueError):
    """The asset was built from other model content than the tree's."""


class StepSetGrid(NamedTuple):
    sdf: np.ndarray  # [nx, ny, nyaw] float32, metres, negative inside the kinematic set
    xs: np.ndarray  # [nx] m
    ys: np.ndarray  # [ny] m
    ps: np.ndarray  # [nyaw] rad
    rho: float  # m per rad


def _content(path: Path) -> bytes:
    """What a model file says, without its comments or layout: a URDF as canonical XML, a YAML file as JSON with
    sorted keys."""
    if path.suffix == ".urdf":
        return ET.canonicalize(from_file=str(path), with_comments=False, strip_text=True).encode()
    return json.dumps(load_yaml(str(path)), sort_keys=True).encode()


def step_set_fingerprint(model: RobotModel) -> str:
    """sha256 over what the set is built from, comments and layout left out: the files the model's cuRobo config
    names (``urdf_path``, ``collision_spheres``), that config, the human posture weights the IK's levels read
    (:func:`~cutamp.robots.model.posture_sha1` of ``human_posture.json``) and the model's envelope."""
    h = hashlib.sha256()
    kin = load_yaml(str(model.cfg_path))["robot_cfg"]["kinematics"]
    for p in (model.asset_root / kin["urdf_path"], model.asset_root / kin["collision_spheres"], model.cfg_path):
        h.update(_content(p))
    h.update(posture_sha1(json.loads((model.cfg_path.parent / "human_posture.json").read_text())).encode())
    h.update(json.dumps([model.envelope.name, model.envelope.joint_ranges], sort_keys=True).encode())
    return h.hexdigest()


def load_step_set(model: RobotModel) -> StepSetGrid:
    """``model``'s step set (``model.step.step_set``); raises :class:`StepSetMismatch` when it was built from other
    model files than the ones in the tree."""
    path = model.step.step_set
    z = np.load(path)
    stored, have = str(z["fingerprint"]), step_set_fingerprint(model)
    if stored != have:
        raise StepSetMismatch(
            f"{path}: built from model files with fingerprint {stored}, but the files in the tree "
            f"have {have}; rebuild it with cutamp/scripts/build_step_set.py --robot {model.robot}"
        )
    return StepSetGrid(z["sdf"], z["xs"], z["ys"], z["ps"], float(z["rho"]))


@lru_cache(maxsize=4)
def source_urdf(model: RobotModel) -> Path:
    """The URDF the model's cuRobo config names (``kinematics.urdf_path``): the file itself, before any envelope cuts
    it."""
    return model.asset_root / load_yaml(str(model.cfg_path))["robot_cfg"]["kinematics"]["urdf_path"]


@lru_cache(maxsize=4)
def hard_joint_limits(model: RobotModel) -> dict:
    """``{joint: (lower, upper)}``: the hard limits of the joints that have them in :func:`source_urdf`."""
    return {
        j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
        for j in ET.parse(str(source_urdf(model))).getroot().findall("joint")
        if j.find("limit") is not None
    }


@lru_cache(maxsize=4)
def _facts(model: RobotModel) -> dict:
    """The robot facts the set needs, read from the model's files."""
    block = load_yaml(str(model.cfg_path))["cutamp"]
    return dict(
        sole_box=tuple(model.sole_box),
        foot_box=tuple(model.foot_box),
        home_width=2.0 * float(block["sole_y"]),
        mid_x=float(block["home_mid_sole"][0]),
    )


# ------------------------------------------------------------------------------------------------------ geometry
def _stance_world(c, mid_x, lift=0.0):
    """Relative stance c [..., 3] -> world poses (x, y, z, yaw) of the left and right soles, the stance frame at the home
    mid-sole, heading 0."""
    c = np.asarray(c, float)
    x, y, psi = c[..., 0], c[..., 1], c[..., 2]
    cs, sn = np.cos(-psi / 2), np.sin(-psi / 2)
    dx, dy = cs * x - sn * y, sn * x + cs * y
    z = np.zeros_like(x)
    return (
        np.stack([mid_x + dx / 2, dy / 2, z + lift, psi / 2], -1),
        np.stack([mid_x - dx / 2, -dy / 2, z, -psi / 2], -1),
    )


# ------------------------------------------------------------------------------------------------------ the solver
#: The squat starts' knee angles, rad (:meth:`_Legs._squats`).
_SQUATS = {"squat1": 0.6, "squat2": 1.0, "squat3": 1.4}
#: Passes in which the ankles take up a squat start's sole tilt: on the T2 two leave under 1e-7 rad.
_FLAT_PASSES = 3


class _Legs:
    """The builder's state: the planner's model with Jacobians, its limits and the start postures. The arms and the
    waist stay at the model's home; the 6 base joints and the leg joints are solved."""

    def __init__(self, model: RobotModel, kinematics: Kinematics):
        self.model, self.kin = model, kinematics
        self.facts = _facts(model)
        d = self.dev = kinematics.device_cfg.device
        self.names = list(kinematics.joint_names)
        self.dof = len(self.names)
        self.home = torch.tensor(model.home, dtype=torch.float32, device=d)
        self.lim = kinematics.get_joint_limits().position.clone()  # [2, dof]: the planner's limits
        hard = hard_joint_limits(model)
        self.lim_hard = self.lim.clone()  # the URDF's hard limits, where it has them
        for i, n in enumerate(self.names):
            if n in hard:
                self.lim_hard[0, i], self.lim_hard[1, i] = hard[n]
        self.free = [*range(self.dof)[model.base], *range(self.dof)[model.legs]]
        self.free_t = torch.tensor(self.free, device=d)
        self.i = {n: i for i, n in enumerate(self.names)}
        tf = list(kinematics.tool_frames)
        self.sole_idx = tuple(tf.index(f) for f in model.sole_frames)
        self.squats = self._squats()

    def fk(self, q):
        return self.kin.compute_kinematics(JointState.from_position(q.contiguous(), joint_names=self.names))

    def _soles(self, q):
        """``[N, 2, 4, 4]``: the world matrices of the soles (left, right) of confs ``q`` ``[N, dof]``."""
        return sole_matrices(self.fk(q).tool_poses, self.model.sole_frames, len(q))

    def _squats(self):
        """``{kind: [dof]}``: a squat start per knee angle k of :data:`_SQUATS`, from home. Per leg
        (:func:`leg_joints`: hip pitch first, knee fourth, ankle pitch fifth, ankle roll sixth): knee k, ankle pitch
        -k/2 and hip pitch -k/2 minus home's base pitch, so that pitches about parallel axes sum to zero as at home.
        Then, in :data:`_FLAT_PASSES` passes, the ankle pitch and roll take up the pitch and roll the sole still has by
        forward kinematics (on the T2, whose hip pitch axis is turned 15 deg about x, a hip pitch also rolls the
        sole). Last, the base is lowered until the soles stand at z = 0. A start past a joint limit is left to
        :func:`_try`'s clamp."""
        legs = [[self.i[n] for n in leg] for leg in leg_joints(self.model)]
        if any(len(leg) != 6 for leg in legs):
            raise ValueError(f"{self.model.name}: the squat starts need legs of six joints (hip pitch, roll, yaw, "
                             f"knee, ankle pitch, roll); its legs are {leg_joints(self.model)}")
        k = torch.tensor(list(_SQUATS.values()), dtype=self.home.dtype, device=self.dev)
        q = self.home.repeat(len(k), 1)
        for hip, _, _, knee, ankle, _ in legs:
            q[:, hip], q[:, knee], q[:, ankle] = -k / 2 - self.home[self.i["base_j_pitch"]], k, -k / 2
        for _ in range(_FLAT_PASSES):
            R = self._soles(q)[..., :3, :3]
            pitch = torch.atan2(-R[..., 2, 0], R[..., 2, 1:].norm(dim=-1))  # R = Rz(yaw) Ry(pitch) Rx(roll)
            roll = torch.atan2(R[..., 2, 1], R[..., 2, 2])
            for s, (*_, ankle_pitch, ankle_roll) in enumerate(legs):
                q[:, ankle_pitch] -= pitch[:, s]
                q[:, ankle_roll] -= roll[:, s]
        q[:, self.i["base_j_z"]] -= self._soles(q)[..., 2, 3].mean(-1)
        return dict(zip(_SQUATS, q))

    def seeds(self, N, kind):
        """Start configurations [N, dof]: home, or one of the squats (:meth:`_squats`)."""
        return (self.home if kind == "home" else self.squats[kind]).repeat(N, 1)


def _floor(spheres):
    """``[N]``: the summed depth of the spheres ``[N, 1, S, 4]`` below the floor z = 0."""
    return torch.relu(spheres[..., 3] - spheres[..., 2]).sum(-1).reshape(-1)


def _world(rb, lim):
    """What :func:`gn_project_balanced` reads of a planner world, for the builder: the model, its kinematics, the joint
    limits ``lim`` ``[2, dof]`` and an empty scene with a floor (:func:`_floor`)."""
    return SimpleNamespace(model=rb.model, kinematics=rb.kin, kinematics_jac=rb.kin, joint_limits=lim,
                           collision_fn=_floor, tool_frame_for_arm=rb.model.tool_frames.__getitem__)


@torch.no_grad()
def _check(rb, q, TL, TR, stance=None, use_coll=True, lim=None):
    """The exact test of one configuration per row, from forward kinematics: ``(soles, limits, com, collision)`` ok [N]."""
    N = q.shape[0]
    lo, hi = rb.lim if lim is None else lim
    st = rb.fk(q)
    r = _sole_residual_and_jacobian(st, rb.sole_idx, torch.stack([TL, TR], 1), torch.ones_like(q))[0].view(N, 2, 6)
    e_pos, e_rot = r[..., :3].norm(dim=-1).amax(-1), r[..., 3:].norm(dim=-1).amax(-1)
    F = rb.free_t
    lim_ok = torch.maximum(q[:, F] - hi[F], lo[F] - q[:, F]).amax(-1) <= 1e-6
    com = st.robot_com[..., :3].reshape(N, 3)
    if stance is not None:  # the functional stability region at the posture's hip height
        n, b = functional_region_planes(stance, rb.facts["sole_box"], hip_height_percent(rb.model, q.double()))
        com_ok = margin_from_support_planes(com[:, :2].double(), n, b) >= 0
    else:
        com_ok = torch.ones(N, dtype=torch.bool, device=q.device)
    coll_ok = (
        collision_penetration(_world(rb, lim), st.robot_spheres.reshape(N, -1, 4)) <= TOL_PEN
        if use_coll
        else torch.ones(N, dtype=torch.bool, device=q.device)
    )
    return (e_pos <= TOL_POS) & (e_rot <= TOL_ROT), lim_ok, com_ok, coll_ok


def _try(rb, cells, q0, use_com, lift, iters, use_coll=True, lim=None):
    """Solve ``cells`` [N, 3] numpy from ``q0`` [N, dof] with the planner's IK and no hand target (the CoM rows only with
    ``use_com``, the left sole ``lift`` m up); returns (pass [N] bool tensor, q [N, dof])."""
    d = rb.dev
    lim = rb.lim if lim is None else lim
    L, R = _stance_world(cells, rb.facts["mid_x"], lift=lift)
    TL, TR = (action_4dof_to_mat4x4(torch.as_tensor(p, dtype=torch.float64)).to(d, torch.float32) for p in (L, R))
    stance = torch.as_tensor(np.stack([L[:, [0, 1, 3]], R[:, [0, 1, 3]]], 1), dtype=torch.float64, device=d)
    q0 = q0.clamp(*stance_joint_limits(stance.float(), *lim, rb.model))  # the projection starts inside its limits
    q = gn_project_balanced(_world(rb, lim), q0, None, (), stance.float(), iters=iters, collision=use_coll,
                            sole_goals=torch.stack([TL, TR], 1), balance=use_com)
    soles, lim_ok, com_ok, coll_ok = _check(rb, q, TL, TR, stance if use_com else None, use_coll=use_coll, lim=lim)
    return soles & lim_ok & coll_ok & com_ok, q


_STARTS = ("home", "squat1", "squat2", "squat3")
_OFFS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def _grid():
    xs = np.round(np.arange(-0.80, 0.8001, 0.02), 4)
    ys = np.round(np.arange(-0.30, 0.9001, 0.02), 4)
    ps = np.radians(np.arange(-120, 120.01, 5.0))
    return xs, ys, ps


def _search_set(
    rb, cells, shape, use_com, lift, iters=40, chunk=8192, log=print, use_coll=True, lim=None, domain=None
):
    """The cells of ``cells`` [M, 3] (the grid, flattened) that pass, from the 4 fixed starts and then by continuation: a
    failing cell next to a passing one is re-solved from that neighbour's solution, in each of the 6 grid directions,
    until nothing changes. Cells whose sole rectangles overlap are never searched."""
    if use_coll:
        # Autograd retains one 3-D offset per pose and active sphere pair. With the full T1
        # geometry, 2,048 poses already give nearly seven million offsets per solver iteration.
        chunk = min(chunk, 2048)
    from cutamp.stepping.step_bound import sole_gap, sole_half  # step_bound imports this module

    gap = sole_gap(torch.as_tensor(cells, dtype=torch.float64), sole_half(rb.model)).numpy()
    dom_idx = np.flatnonzero((gap > 0) if domain is None else ((gap > 0) & domain.ravel()))
    pos = -np.ones(len(cells), np.int64)
    pos[dom_idx] = np.arange(len(dom_idx))
    M = len(dom_idx)
    dc = cells[dom_idx]
    ok = np.zeros(M, bool)
    Q = np.zeros((M, rb.dof), np.float32)

    def attempt(rows, q0):
        res_ok, res_q = [], []
        for a in range(0, len(rows), chunk):
            good, q = _try(
                rb,
                dc[rows[a : a + chunk]],
                torch.as_tensor(q0[a : a + chunk], device=rb.dev),
                use_com,
                lift,
                iters,
                use_coll,
                lim,
            )
            res_ok.append(good.cpu().numpy())
            res_q.append(q.cpu().numpy())
        return np.concatenate(res_ok), np.concatenate(res_q)

    t0 = time.time()
    for kind in _STARTS:
        rows = np.flatnonzero(~ok)
        if not len(rows):
            break
        good, q = attempt(rows, rb.seeds(len(rows), kind).cpu().numpy())
        ok[rows[good]], Q[rows[good]] = True, q[good]
        log(
            f"    start {kind}: tried {len(rows)}, passed {int(good.sum())}, total {int(ok.sum())} ({time.time() - t0:.0f} s)"
        )
    ijk = np.stack(np.unravel_index(dom_idx, shape), 1)
    tried = np.zeros((M, 6), bool)
    for rnd in range(200):
        new = 0
        for di, off in enumerate(_OFFS):
            nb = ijk + np.array(off)
            inside = ((nb >= 0) & (nb < np.array(shape))).all(1)
            nbpos = np.where(inside, pos[np.ravel_multi_index(np.where(inside[:, None], nb, 0).T, shape)], -1)
            cand = (~ok) & (~tried[:, di]) & (nbpos >= 0)
            cand[cand] &= ok[nbpos[cand]]
            rows = np.flatnonzero(cand)
            if not len(rows):
                continue
            tried[rows, di] = True
            good, q = attempt(rows, Q[nbpos[rows]])
            ok[rows[good]], Q[rows[good]] = True, q[good]
            new += int(good.sum())
        log(f"    continuation round {rnd}: +{new}, total {int(ok.sum())} ({time.time() - t0:.0f} s)")
        if new == 0:
            break
    full = np.zeros(len(cells), bool)
    full[dom_idx] = ok
    return full.reshape(shape)


def _signed_distance(kin, samp):
    """Metres inside (negative) or outside (positive) the set, the zero level midway between an in-cell and an
    out-cell. The grid's outermost layer counts as outside: nothing beyond the grid was computed."""
    from scipy import ndimage

    kin = kin.copy()
    kin[0], kin[-1], kin[:, 0], kin[:, -1], kin[:, :, 0], kin[:, :, -1] = False, False, False, False, False, False
    return (
        ndimage.distance_transform_edt(~kin, sampling=samp) - ndimage.distance_transform_edt(kin, sampling=samp)
    ).astype(np.float32)


def build_step_set(model: RobotModel, out_path: Path, log=print) -> None:
    """Computes ``model``'s kinematic set and writes ``out_path`` (``sdf``, ``xs``, ``ys``, ``ps``, ``rho``,
    ``fingerprint``). The grid: x -0.80..0.80 m and y -0.30..0.90 m in 2 cm steps, yaw -120..120 deg in 5 deg steps."""
    from scipy import ndimage

    t0 = time.time()
    # The solver's float32 FK runs without TF32 (the study's setting).
    with strict_fp32():
        kin0 = get_kinematics(model)
        rb = _Legs(model, Kinematics(kin0.config, compute_com=True, compute_jacobian=True))
        xs, ys, ps = _grid()
        shape = (len(xs), len(ys), len(ps))
        X, Y, P = np.meshgrid(xs, ys, ps, indexing="ij")
        cells = np.stack([X.ravel(), Y.ravel(), P.ravel()], 1)
        sets = {}
        # the superset every other set is searched inside: the soles on their targets inside the URDF's hard limits
        log(f"[reach_hard] {len(cells)} cells")
        reach = _search_set(rb, cells, shape, False, 0.0, log=log, use_coll=False, lim=rb.lim_hard)
        log(f"[reach_hard] {int(reach.sum())} cells ({time.time() - t0:.0f} s)")
        for name, use_com, lift in (("planner", True, 0.0), ("lift25", False, STEP_LIFT)):
            log(f"[{name}] {len(cells)} cells")
            sets[name] = _search_set(rb, cells, shape, use_com, lift, log=log, domain=reach)
            log(f"[{name}] {int(sets[name].sum())} cells in the set ({time.time() - t0:.0f} s)")
    cell = tuple(int(np.argmin(np.abs(a - v))) for a, v in zip((xs, ys, ps), (0.0, rb.facts["home_width"], 0.0)))
    planner, lift25 = sets["planner"], sets["lift25"]
    if not (planner[cell] and lift25[cell]):
        raise RuntimeError("the home stance is not in the planner set and the lifted set")
    lab_a, _ = ndimage.label(planner)
    lab_l, _ = ndimage.label(lift25)
    kin = (lab_a == lab_a[cell]) & (lab_l == lab_l[cell])
    samp = (float(xs[1] - xs[0]), float(ys[1] - ys[0]), rho(model) * float(ps[1] - ps[0]))
    sdf = _signed_distance(kin, samp)
    log(
        f"K: {int(kin.sum())} cells; planner {int(planner.sum())}; lift25 {int(lift25.sum())}; home depth "
        f"{-float(sdf[cell]):.3f} m; {time.time() - t0:.0f} s"
    )
    np.savez_compressed(
        Path(out_path), sdf=sdf, xs=xs, ys=ys, ps=ps, rho=np.float64(rho(model)),
        fingerprint=np.array(step_set_fingerprint(model)),
    )
