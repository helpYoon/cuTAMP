"""Tests of the hand reach map's sampler and builder."""

import numpy as np
import pytest

from cutamp.tests.conftest import needs_cuda, needs_meshes

#: A conf on the centred home stance whose left hand's mesh dips 0.875 mm below the floor while every sphere clears it.
FLOOR_WITNESS = [
    -0.058161926, 0.07206084, 0.5506024, 1.0335504, 0.0021212732, -1.2886587, -0.8912027, -0.40784687, 0.65567654,
    -0.36431512, 1.0330178, -0.1369144, 0.7208956, 0.2, 1.3, 0.0, 0.5, 0.0, 0.0, 0.0, -0.18337724, 0.29749584,
    1.2008896, -2.3342326, -0.46490642, -0.20217605, 2.1766675, -0.51451904, -2.2641518, 0.41046062, 0.025808057,
    2.1121018, -0.52795774, 0.078308046, -0.080808446,
]


@pytest.fixture(scope="module")
def sampler():
    """The T2's hand map sampler, 256 draws an arm and posture, built once."""
    from builders.reach_map.sampler import HandMapSampler
    from cutamp.robots import load_t2

    return HandMapSampler(load_t2(), samples=256, seed=3)


def centred(soles):
    """``soles`` moved so that their middle is the origin."""
    soles = soles.copy()
    soles[:, :2] -= soles[:, :2].mean(0)
    return soles


@needs_cuda
@needs_meshes
def test_crouch_witnesses_keep_both_feet_planted_and_lower_the_trunk(sampler):
    soles = centred(sampler.home_soles)
    batches = sampler.map_stance(soles)
    left = {b["posture"]: b for b in batches if b["arm"] == "left" and len(b["points"])}
    assert "standing" in left and len(left) > 1
    heights = {}
    for posture, batch in left.items():
        assert batch["margin"].min() >= 0  # inside the functional stability region
        q = sampler.cfg.to_device(batch["q"][0])
        state = sampler._fk(sampler.kin, q)
        np.testing.assert_allclose(sampler._contact(state, "left")[0].cpu(), batch["points"][0], atol=1e-5)
        feet = sampler._feet(state)[0, :, :3, 3].cpu()
        np.testing.assert_allclose(feet, np.c_[soles[:, :2], np.zeros(2)], atol=3e-4)
        heights[posture] = q[2].item()  # The floating base's z carries the trunk.
    assert heights["standing"] - min(heights.values()) > .06


@needs_cuda
@needs_meshes
def test_a_hand_mesh_crossing_the_floor_is_filtered_for_either_query_arm(sampler, monkeypatch):
    import torch

    soles = centred(sampler.home_soles)
    goals, on_soles = sampler._stance(soles)
    q = sampler.cfg.to_device(np.array(FLOOR_WITNESS))
    state = sampler._fk(sampler.kin, q)
    spheres = state.robot_spheres
    assert (spheres[..., 2] - spheres[..., 3]).min() > 0
    np.testing.assert_allclose(sampler._gripper_clearance(state, "left").item(), -.000875, atol=1e-6)
    assert sampler._gripper_clearance(state, "right").item() > 0
    with monkeypatch.context() as patch:  # every other check passes
        patch.setattr(sampler, "_gripper_clearance", lambda state, arm: torch.ones(1, device=q.device))
        assert sampler._accepted(q[None], "left", goals, on_soles)[0].item()
    monkeypatch.setattr(sampler, "_arm_samples", lambda pose, arm: torch.stack([pose, q]))
    batches = sampler.map_stance(soles)
    assert {b["arm"] for b in batches if len(b["q"])} == {"left", "right"}
    assert all(not np.any(np.all(b["q"] == q.cpu().numpy(), axis=1)) for b in batches)


@needs_cuda
@needs_meshes
def test_t2_samples_keep_their_soles(sampler):
    """Every drawn sample keeps both soles where its posture planted them, and every accepted one keeps them within
    tolerance of the stance's goals."""
    from builders.reach_map.sampler import POSTURES, SOLE_ANGLE_TOL_RAD, SOLE_POS_TOL_M, _sole_transforms

    goals = sampler.cfg.to_device(_sole_transforms(sampler.home_soles))

    def sole_errors(q):
        """Return each conf's largest sole position error (m) and turn (rad) from the goals."""
        feet = sampler._feet(sampler._fk(sampler.kin, sampler.cfg.to_device(q))).double()
        position = (feet[..., :3, 3] - goals.double()[:, :3, 3]).norm(dim=-1).amax(-1)
        # The Frobenius distance of rotations is 2 sqrt(2) sin(angle/2).
        frobenius = (feet[..., :3, :3] - goals.double()[:, :3, :3]).norm(dim=(-2, -1)).amax(-1)
        return position, 2 * (frobenius / (2 * np.sqrt(2))).clamp(max=1).asin()

    for name, seed in POSTURES.items():
        posture_q = sampler._planted_pose(goals, seed)
        assert posture_q is not None, f"{name}: the refit does not close"
        planted = sampler._feet(sampler._fk(sampler.kin, posture_q))[0]
        for arm in ("left", "right"):
            feet = sampler._feet(sampler._fk(sampler.kin, sampler._arm_samples(posture_q, arm)))
            np.testing.assert_allclose(feet.cpu(), planted.expand_as(feet).cpu(), rtol=0, atol=1e-5, err_msg=name)
    accepted = {}
    for batch in sampler.map_stance(sampler.home_soles):
        accepted[batch["arm"], batch["posture"]] = len(batch["q"])
        if len(batch["q"]):
            position, angle = sole_errors(batch["q"])
            assert position.max() <= SOLE_POS_TOL_M and angle.max() <= SOLE_ANGLE_TOL_RAD
    for arm in ("left", "right"):
        assert accepted.get((arm, "standing"), 0) > 0, accepted


@needs_cuda
@needs_meshes
def test_the_growth_fills_cells_with_postures_that_pass_the_checks(sampler):
    """Growth fills more cells down to the floor with one posture a cell that passes the map's checks and leans back
    no further than the draws, and growing again adds nothing."""
    from builders.reach_map.sampler import _sole_transforms
    from cutamp.task_planning.reachability import canonical_stance

    voxel = 0.06
    local = canonical_stance(sampler.home_soles)[0]
    draws = sampler.map_stance(local)
    goals, on_soles = sampler.cfg.to_device(_sole_transforms(local)), sampler.cfg.to_device(local)
    grown = sampler.grow(local, draws, voxel=voxel)
    pitch, home_pitch = sampler.base_index[3], sampler.home[sampler.base_index[3]]
    assert [(b["arm"], b["posture"]) for b in grown] == [("left", "grown"), ("right", "grown")]
    for batch in grown:
        cells = np.floor(batch["points"] / voxel).astype(int)
        drawn = [b for b in draws if b["arm"] == batch["arm"]]
        drawn_cells = {tuple(c) for c in np.floor(np.concatenate([b["points"] for b in drawn]) / voxel).astype(int)}
        assert len({tuple(c) for c in cells}) == len(cells) > 3 * len(drawn_cells)
        assert drawn_cells <= {tuple(c) for c in cells}
        assert cells[:, 2].min() == 0
        q = sampler.cfg.to_device(batch["q"])
        valid, points, margin = sampler._accepted(q, batch["arm"], goals, on_soles)
        assert margin.min() > -1e-5 and valid.float().mean() >= 0.999  # rounding at the limits
        np.testing.assert_allclose(points.cpu(), batch["points"], atol=1e-4)
        drawn_lean = min(b["q"][:, pitch].min() for b in drawn) - home_pitch
        assert (q[:, pitch] - home_pitch).min() > min(drawn_lean, 0.0) - 1e-2
    again = sampler.grow(local, grown, voxel=voxel)
    assert [len(b["points"]) for b in again] == [len(b["points"]) for b in grown]


@needs_cuda
@needs_meshes
@pytest.mark.parametrize("turn, grows", [(0.05, True), (-0.05, False)])
def test_a_growth_step_may_not_lean_the_trunk_further_back(sampler, monkeypatch, turn, grows):
    """A growth step that pitches the trunk forward fills cells and one that pitches it back fills none."""
    import torch

    from builders.reach_map import sampler as reachability_fk

    pitch = sampler.base_index[3]

    def upright(batch):
        keep = batch["q"][:, pitch] <= sampler.home[pitch]
        return {**batch, **{name: batch[name][keep] for name in ("points", "q", "margin")}}

    standing = [upright(b) for b in sampler.map_stance(sampler.home_soles) if b["posture"] == "standing"]
    moved = set()

    def pitched(world, q, target, arms, **kwargs):
        q = q.clone()
        if arms not in moved:  # one step per arm, then the hands stay put
            q[:, pitch] += turn
        moved.add(arms)
        return q

    def contact_only(q, arm, goals, on_soles):
        points = sampler._contact(sampler._fk(sampler.kin, q), arm)
        return torch.ones(len(q), dtype=torch.bool, device=q.device), points, torch.zeros(len(q), device=q.device)

    monkeypatch.setattr(reachability_fk, "gn_project_balanced", pitched)
    monkeypatch.setattr(sampler, "_accepted", contact_only)
    grown = sampler.grow(sampler.home_soles, standing, voxel=0.015)
    for batch, drawn in zip(grown, standing):
        assert batch["arm"] == drawn["arm"]
        cells = len({tuple(c) for c in np.floor(drawn["points"] / 0.015).astype(int)})
        assert (len(batch["q"]) > cells) == grows


def test_nominal_build_samples_one_stance_and_saves_the_growth(tmp_path, monkeypatch):
    """The builder draws at the home stance, grows those draws and saves the growth's cells, at the file's cell size."""
    import sys
    from types import SimpleNamespace

    from builders.reach_map.reach_map import build_map
    from cutamp.task_planning.reachability import ReachMap

    sampled, postures = [], ["standing", "crouch"]

    class Sampler:
        home_soles = ((0.0, 0.10, 0.0), (0.0, -0.10, 0.0))

        def __init__(self, model, **kwargs):
            self.metadata = {"sole_box_m": [0.20, 0.08]}

        def map_stance(self, soles):
            sampled.append(soles.copy())
            return [{"arm": arm, "posture": posture, "points": np.array([[0.1, 0.2, 0.3]])}
                    for arm in ("left", "right") for posture in postures]

        def grow(self, soles, batches):
            np.testing.assert_array_equal(soles, sampled[-1])
            assert len(batches) == 4
            return [{"arm": arm, "posture": "grown", "points": np.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.34]])}
                    for arm in ("left", "right")]

    monkeypatch.setitem(sys.modules, "builders.reach_map.sampler",
                        SimpleNamespace(HandMapSampler=Sampler, GROWTH_VOXEL_M=0.015))
    path = tmp_path / "nominal.npz"
    build_map(path, None, 10, 7, 0.03, "cuda")
    assert len(sampled) == 1
    saved = ReachMap.load(path)
    layer, = saved.layers(((0.0, 0.10, 0.0), (0.0, -0.10, 0.0)), "right")
    assert layer["posture"] == "grown" and layer["ijk"].tolist() == [[3, 6, 10], [3, 6, 11]]
    postures.remove("crouch")
    with pytest.raises(RuntimeError, match="standing and crouching"):
        build_map(path, None, 10, 7, 0.03, "cuda")
    for holes in (0.01, 0.02, -0.03):  # cells the growth's 1.5 cm ones do not fill
        with pytest.raises(ValueError, match="multiple"):
            build_map(path, None, 10, 7, holes, "cuda")
