"""Build the T2's step set (:mod:`cutamp.stepping.step_set`), the stances its legs can stand in and swing to as the
planner's own IK solves them and forward kinematics checks them, with ``python -B -m builders.step_set.step_set
[--out PATH]`` from the repository root."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from curobo.kinematics import Kinematics
from curobo.types import JointState

from cutamp.optimization.objective.balance import functional_region_planes, margin_from_support_planes
from cutamp.optimization.ik.projection import (_sole_residual_and_jacobian, collision_penetration, gn_project_balanced,
                                               sole_indices)
from cutamp.robots.model import RobotModel, hip_height_percent
from cutamp.robots.curobo import get_kinematics, joint_state
from cutamp.stepping.chart import ROOM
from cutamp.stepping.stance import STEP_LIFT, stance_joint_limits
from cutamp.stepping.step_validation import leg_joints
from cutamp.utils.common import action_4dof_to_mat4x4, sole_matrices, strict_fp32
from cutamp.robots import load_t2
from cutamp.stepping.step_set import hard_joint_limits, rho, step_set_fingerprint

#: The exact test's tolerances on sole position (m), sole rotation (rad) and penetration (m).
TOL_POS, TOL_ROT, TOL_PEN = 5e-4, 2e-3, 1e-6

def _stance_world(c, mid_x, lift):
    """Return the world poses (x, y, z, yaw) of both soles of relative stances ``c`` at the home mid-sole."""
    c = np.asarray(c, float)
    x, y, psi = c[..., 0], c[..., 1], c[..., 2]
    cs, sn = np.cos(-psi / 2), np.sin(-psi / 2)
    dx, dy = cs * x - sn * y, sn * x + cs * y
    z = np.zeros_like(x)
    return (
        np.stack([mid_x + dx / 2, dy / 2, z + lift, psi / 2], -1),
        np.stack([mid_x - dx / 2, -dy / 2, z, -psi / 2], -1),
    )

#: The squat starts' knee angles, rad.
_SQUATS = {"squat1": 0.6, "squat2": 1.0, "squat3": 1.4}
#: Passes in which the ankles take up a squat start's sole tilt.
_FLAT_PASSES = 3


class _Legs:
    """The builder's model with Jacobians, its limits and its start postures, solving only the base and leg joints."""

    def __init__(self, model: RobotModel, kinematics: Kinematics):
        self.model, self.kin = model, kinematics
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
        self.free_t = torch.tensor([*range(self.dof)[model.base], *range(self.dof)[model.legs]], device=d)
        self.i = {n: i for i, n in enumerate(self.names)}
        self.sole_idx = sole_indices(kinematics, model)
        self.squats = self._squats()

    def fk(self, q):
        return self.kin.compute_kinematics(JointState.from_position(q.contiguous(), joint_names=self.names))

    def _soles(self, q):
        """Return the ``[N, 2, 4, 4]`` world matrices of the left and right soles of confs ``q``."""
        return sole_matrices(self.fk(q).tool_poses, self.model.sole_frames, len(q))

    def _squats(self):
        """Return a squat start from home per knee angle of :data:`_SQUATS`, its soles flat on z = 0."""
        legs = [[self.i[n] for n in leg] for leg in leg_joints(self.model)]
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
        """Return ``N`` start configurations: home, or one of the squats."""
        return (self.home if kind == "home" else self.squats[kind]).repeat(N, 1)


def _floor(spheres):
    """Return the summed depth of the spheres ``[N, 1, S, 4]`` below the floor z = 0."""
    return torch.relu(spheres[..., 3] - spheres[..., 2]).sum(-1).reshape(-1)


def _world(rb, lim):
    """Return what :func:`gn_project_balanced` reads of a planner world, with limits ``lim`` and a floor-only scene."""
    return SimpleNamespace(model=rb.model, kinematics=rb.kin, kinematics_jac=rb.kin, joint_limits=lim,
                           collision_fn=_floor, tool_frame_for_arm=rb.model.tool_frames.__getitem__,
                           joint_state=lambda q, *, heading, kin=None: joint_state(rb.kin, q, heading, locked=ROOM),
                           strip_heading=lambda x, kin=None: x)


@torch.no_grad()
def _check(rb, q, TL, TR, stance, use_coll, lim):
    """Return the exact test's per-row ``(soles, limits, com, collision)`` verdicts from forward kinematics."""
    N = q.shape[0]
    lo, hi = lim
    st = rb.fk(q)
    r = _sole_residual_and_jacobian(st, rb.sole_idx, torch.stack([TL, TR], 1), torch.ones_like(q))[0].view(N, 2, 6)
    e_pos, e_rot = r[..., :3].norm(dim=-1).amax(-1), r[..., 3:].norm(dim=-1).amax(-1)
    F = rb.free_t
    lim_ok = torch.maximum(q[:, F] - hi[F], lo[F] - q[:, F]).amax(-1) <= 1e-6
    com = st.robot_com[..., :3].reshape(N, 3)
    if stance is not None:  # the functional stability region at the posture's hip height
        n, b = functional_region_planes(stance, rb.model.sole_box, hip_height_percent(rb.model, q.double()))
        com_ok = margin_from_support_planes(com[:, :2].double(), n, b) >= 0
    else:
        com_ok = torch.ones(N, dtype=torch.bool, device=q.device)
    coll_ok = (
        collision_penetration(_world(rb, lim), st.robot_spheres.reshape(N, -1, 4)) <= TOL_PEN
        if use_coll
        else torch.ones(N, dtype=torch.bool, device=q.device)
    )
    return (e_pos <= TOL_POS) & (e_rot <= TOL_ROT), lim_ok, com_ok, coll_ok


def _try(rb, cells, q0, use_com, lift, use_coll, lim):
    """Return whether the planner's IK from ``q0``, without a hand target, solves each cell, and the solved confs."""
    d = rb.dev
    lim = rb.lim if lim is None else lim
    L, R = _stance_world(cells, rb.model.home_mid_x, lift=lift)
    TL, TR = (action_4dof_to_mat4x4(torch.as_tensor(p, dtype=torch.float64)).to(d, torch.float32) for p in (L, R))
    stance = torch.as_tensor(np.stack([L[:, [0, 1, 3]], R[:, [0, 1, 3]]], 1), dtype=torch.float64, device=d)
    # every grid stance has heading 0, so the IK works in room coordinates
    q0 = q0.clamp(*stance_joint_limits(stance.float(), *lim, rb.model, heading=ROOM))  # the projection starts inside its limits
    q = gn_project_balanced(_world(rb, lim), q0, None, (), stance.float(), iters=40, collision=use_coll,
                            sole_goals=torch.stack([TL, TR], 1), balance=use_com, heading=ROOM)
    soles, lim_ok, com_ok, coll_ok = _check(rb, q, TL, TR, stance if use_com else None, use_coll=use_coll, lim=lim)
    return soles & lim_ok & coll_ok & com_ok, q


_STARTS = ("home", "squat1", "squat2", "squat3")
_OFFS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def _grid():
    xs = np.round(np.arange(-0.80, 0.8001, 0.02), 4)
    ys = np.round(np.arange(-0.30, 0.9001, 0.02), 4)
    ps = np.radians(np.arange(-120, 120.01, 5.0))
    return xs, ys, ps


def _search_set(rb, cells, shape, use_com, lift, use_coll=True, lim=None, domain=None):
    """Return which of ``cells`` pass, from the fixed starts and then by continuation from passing neighbours."""
    chunk = 2048 if use_coll else 8192  # poses per IK call, fewer with collision to bound autograd's memory
    from cutamp.stepping.step_bound import sole_gap, sole_half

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
        print(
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
        print(f"    continuation round {rnd}: +{new}, total {int(ok.sum())} ({time.time() - t0:.0f} s)")
        if new == 0:
            break
    full = np.zeros(len(cells), bool)
    full[dom_idx] = ok
    return full.reshape(shape)


def _signed_distance(kin, samp):
    """Return the signed distance in metres to the set, negative inside, the grid's outermost layer counted outside."""
    from scipy import ndimage

    kin = kin.copy()
    kin[0], kin[-1], kin[:, 0], kin[:, -1], kin[:, :, 0], kin[:, :, -1] = False, False, False, False, False, False
    return (
        ndimage.distance_transform_edt(~kin, sampling=samp) - ndimage.distance_transform_edt(kin, sampling=samp)
    ).astype(np.float32)


def build_step_set(model: RobotModel, out_path: Path) -> None:
    """Compute ``model``'s kinematic step set and write it to ``out_path``."""
    from scipy import ndimage

    t0 = time.time()
    # the solver's float32 FK runs without TF32
    with strict_fp32():
        kin0 = get_kinematics(model)
        rb = _Legs(model, Kinematics(kin0.config, compute_com=True, compute_jacobian=True))
        xs, ys, ps = _grid()
        shape = (len(xs), len(ys), len(ps))
        X, Y, P = np.meshgrid(xs, ys, ps, indexing="ij")
        cells = np.stack([X.ravel(), Y.ravel(), P.ravel()], 1)
        sets = {}
        # the superset every other set is searched inside: the soles on their targets inside the URDF's hard limits
        print(f"[reach_hard] {len(cells)} cells")
        reach = _search_set(rb, cells, shape, False, 0.0, use_coll=False, lim=rb.lim_hard)
        print(f"[reach_hard] {int(reach.sum())} cells ({time.time() - t0:.0f} s)")
        for name, use_com, lift in (("planner", True, 0.0), ("lift25", False, STEP_LIFT)):
            print(f"[{name}] {len(cells)} cells")
            sets[name] = _search_set(rb, cells, shape, use_com, lift, domain=reach)
            print(f"[{name}] {int(sets[name].sum())} cells in the set ({time.time() - t0:.0f} s)")
    cell = tuple(int(np.argmin(np.abs(a - v))) for a, v in zip((xs, ys, ps), (0.0, 2.0 * rb.model.home_sole_y, 0.0)))
    planner, lift25 = sets["planner"], sets["lift25"]
    if not (planner[cell] and lift25[cell]):
        raise RuntimeError("the home stance is not in the planner set and the lifted set")
    lab_a, _ = ndimage.label(planner)
    lab_l, _ = ndimage.label(lift25)
    kin = (lab_a == lab_a[cell]) & (lab_l == lab_l[cell])
    samp = (float(xs[1] - xs[0]), float(ys[1] - ys[0]), rho(model) * float(ps[1] - ps[0]))
    sdf = _signed_distance(kin, samp)
    print(
        f"K: {int(kin.sum())} cells; planner {int(planner.sum())}; lift25 {int(lift25.sum())}; home depth "
        f"{-float(sdf[cell]):.3f} m; {time.time() - t0:.0f} s"
    )
    np.savez_compressed(
        Path(out_path), sdf=sdf, xs=xs, ys=ys, ps=ps, rho=np.float64(rho(model)),
        fingerprint=np.array(step_set_fingerprint(model)),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="Where to write it; default: the robot's step set (model.step.step_set).")
    args = ap.parse_args()
    model = load_t2()
    out = args.out or model.step.step_set
    t0 = time.time()
    build_step_set(model, out)
    print(f"wrote {out} in {time.time() - t0:.0f} s")
