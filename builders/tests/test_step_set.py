"""The step set's builder (``builders/step_set/step_set.py``): the seeds its stance search starts from."""

import pytest
import torch

from cutamp.tests.conftest import needs_cuda


@needs_cuda
@pytest.mark.parametrize("robot", ["t1", "t2"])
def test_the_squat_seeds_stand_on_the_floor(robot):
    """Every start of the step set's builder, home and the three squats, stands both soles flat on the floor. On the T1
    the squats' joints are the typed rule's (knee k, hip and ankle pitch -k/2); their computed heights are printed
    beside the typed ones (not asserted: the typed heights put the soles under the floor)."""
    from curobo.kinematics import Kinematics

    from cutamp.robots import get_kinematics, load_model
    from builders.step_set.step_set import _STARTS, _Legs
    from cutamp.utils.common import sole_matrices, strict_fp32

    model = load_model(robot)
    with strict_fp32():  # as the builder runs
        rb = _Legs(model, Kinematics(get_kinematics(model).config, compute_com=True, compute_jacobian=True))
        q = torch.cat([rb.seeds(2, kind) for kind in _STARTS])
        soles = sole_matrices(rb.fk(q).tool_poses, model.sole_frames, len(q))  # [8, 2, 4, 4]
    tilt = torch.asin(soles[..., :2, 2].norm(dim=-1).clamp(max=1.0))  # the sole's z axis from the world's
    assert tilt.amax() < 1e-3 and soles[..., 2, 3].abs().amax() < 1e-4
    if robot == "t1":
        z = rb.i["base_j_z"]
        for kind, (knee, typed_z) in {"squat1": (0.6, 0.57), "squat2": (1.0, 0.46), "squat3": (1.4, 0.36)}.items():
            typed = rb.home.clone()
            for side in ("Left", "Right"):
                typed[[rb.i[f"{side}_Hip_Pitch"], rb.i[f"{side}_Knee_Pitch"], rb.i[f"{side}_Ankle_Pitch"]]] = (
                    torch.tensor([-knee / 2, knee, -knee / 2], device=typed.device))
            seed = rb.seeds(1, kind)[0]
            typed[z] = seed[z]
            print(f"T1 {kind}: base_j_z {seed[z].item():.4f} m computed, {typed_z} typed; the other joints differ "
                  f"from the typed rule's by at most {(seed - typed).abs().amax().item():.1e}")
            assert torch.allclose(seed, typed, rtol=0.0, atol=1e-6)
