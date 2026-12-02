import numpy as np
import pytest

from cutamp.tests.conftest import needs_cuda


@needs_cuda
def test_crouch_witnesses_keep_both_feet_planted_and_lower_the_trunk():
    from cutamp.robots import REAL_LEGS
    from cutamp.utils.reachability_fk import HandMapSampler

    sampler = HandMapSampler(REAL_LEGS, samples=128, seed=3)
    soles = sampler.home_soles.copy()
    soles[:, :2] -= soles[:, :2].mean(0)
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
        heights[posture] = q[2].item()  # The floating base's z carries the Trunk.
    assert heights["standing"] - min(heights.values()) > .06


@needs_cuda
def test_planted_crouch_reaches_a_floor_resting_box_with_a_real_hand_sample():
    from cutamp.robots import REAL_LEGS
    from cutamp.utils.reachability_fk import HandMapSampler, _sole_transforms

    sampler = HandMapSampler(REAL_LEGS, samples=16384, seed=7)
    center = np.array([.30, .18, .025])
    goals = _sole_transforms(sampler.home_soles)
    for batch in sampler.map_stance(sampler.home_soles):
        if batch["arm"] != "left":
            continue
        inside = (abs(batch["points"] - center) <= .025).all(axis=1)
        if inside.any():
            i = np.flatnonzero(inside)[0]
            q = sampler.cfg.to_device(batch["q"][i])
            state = sampler._fk(sampler.kin, q)
            assert q[3] > .1  # The validated witness uses a hip hinge.
            assert abs(q[sampler.waist_index]) > .01
            np.testing.assert_allclose(sampler._feet(state)[0].cpu(), goals, atol=3e-4)
            spheres = state.robot_spheres
            assert (spheres[..., 2] - spheres[..., 3]).min() >= 0
            assert batch["margin"][i] >= 0
            return
    raise AssertionError("No actual left-hand sample inside the 5 cm cube resting on the floor")


@needs_cuda
def test_rotated_open_finger_crossing_floor_is_filtered_for_either_query_arm(monkeypatch):
    import torch

    from cutamp.robots import REAL_LEGS
    from cutamp.utils.reachability_fk import HandMapSampler

    sampler = HandMapSampler(REAL_LEGS, samples=2, seed=7)
    q = sampler.home.copy()
    q[:6] = [-.14233524, .02253928, .45684937, .85, 0, -.36894161]
    q[sampler.model.left_arm] = [-.01790193, -.88036394, .35706404, -.56899089, -2.20802355, .10484624, .39322078]
    q[sampler.waist_index] = -q[5]
    for side in ("Left", "Right"):
        q[sampler.joint_names.index(f"{side}_Hip_Pitch")] = -2.45
        q[sampler.joint_names.index(f"{side}_Knee_Pitch")] = 1.8
    q = sampler.cfg.to_device(q)
    state = sampler._fk(sampler.kin, q)
    spheres = state.robot_spheres
    assert (spheres[..., 2] - spheres[..., 3]).min() > 0
    # A previous lowest-hand witness: the left finger penetrates the floor by 0.885 mm.
    np.testing.assert_allclose(sampler._gripper_clearance(state, "left").item(), -.000885, atol=1e-6)
    assert sampler._gripper_clearance(state, "right").item() > 0
    monkeypatch.setattr(sampler, "_arm_samples", lambda pose, arm: torch.stack([pose, q]))
    soles = sampler.home_soles.copy()
    soles[:, :2] -= soles[:, :2].mean(axis=0)
    batches = sampler.map_stance(soles)
    assert {b["arm"] for b in batches if len(b["q"])} == {"left", "right"}
    assert all(not np.any(np.all(b["q"] == q.cpu().numpy(), axis=1)) for b in batches)


@needs_cuda
def test_the_general_base_solve_equals_the_t1s_closed_form():
    """On the T1, whose one waist joint is a yaw about a vertical axis through the hip point, the base solve that
    keeps the soles where the posture put them gives the base of the closed-form counter-rotation it replaced: 64
    draws at the deep squat's hinge (trunk pitch 0.6), to 1e-6 m and 1e-6 rad, against that method's recorded
    values (fixtures/t1_waist_counter_rotation.json; before its removal every posture matched to 2.4e-7)."""
    import json
    from pathlib import Path

    from cutamp.robots import REAL_LEGS
    from cutamp.utils.reachability_fk import POSTURES, HandMapSampler, _sole_transforms

    recorded = json.loads((Path(__file__).parent / "fixtures" / "t1_waist_counter_rotation.json").read_text())
    sampler = HandMapSampler(REAL_LEGS, samples=recorded["samples"], seed=recorded["seed"])
    goals = sampler.cfg.to_device(_sole_transforms(sampler.home_soles))
    posture_q = sampler._planted_pose(goals, POSTURES[recorded["posture"]])
    for arm in ("left", "right"):
        q = sampler._arm_samples(posture_q, arm).double().cpu()
        offset = (q[:, :6] - posture_q[:6].double().cpu()).numpy()
        expected = np.asarray(recorded["base_minus_posture"])
        np.testing.assert_allclose(offset[:, :3], expected[:, :3], rtol=0, atol=1e-6)
        np.testing.assert_allclose(offset[:, 3:], expected[:, 3:], rtol=0, atol=1e-6)


@needs_cuda
def test_t2_samples_keep_their_soles():
    """On the T2, whose waist pitches, rolls and turns, every drawn sample keeps both soles where its posture planted
    them (the base solve), and every accepted one has them within the map's tolerances of the stance's goals."""
    from cutamp.robots import load_t2
    from cutamp.utils.reachability_fk import (POSTURES, SOLE_ANGLE_TOL_RAD, SOLE_POS_TOL_M, HandMapSampler,
                                              _sole_transforms)

    model = load_t2()
    if not (model.mesh_root / "meshes").is_dir():
        pytest.skip("needs booster_assets' T2 meshes (the hands' hulls)")
    sampler = HandMapSampler(model, samples=256, seed=3)
    goals = sampler.cfg.to_device(_sole_transforms(sampler.home_soles))

    def sole_errors(q):
        """Each conf's largest sole position error (m) and turn (rad) from the goals."""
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
