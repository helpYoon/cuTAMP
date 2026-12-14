"""Tests of the seeds the step set builder's stance search starts from."""

import torch

from cutamp.tests.conftest import needs_cuda


@needs_cuda
def test_the_squat_seeds_stand_on_the_floor():
    """Every start of the step set's builder stands both soles flat on the floor."""
    from curobo.kinematics import Kinematics

    from builders.step_set.step_set import _STARTS, _Legs
    from cutamp.robots import get_kinematics, load_t2
    from cutamp.utils.common import sole_matrices, strict_fp32

    model = load_t2()
    with strict_fp32():  # as the builder runs
        rb = _Legs(model, Kinematics(get_kinematics(model).config, compute_com=True, compute_jacobian=True))
        q = torch.cat([rb.seeds(2, kind) for kind in _STARTS])
        soles = sole_matrices(rb.fk(q).tool_poses, model.sole_frames, len(q))  # [8, 2, 4, 4]
    tilt = torch.asin(soles[..., :2, 2].norm(dim=-1).clamp(max=1.0))  # the sole's z axis from the world's
    assert tilt.amax() < 1e-3 and soles[..., 2, 3].abs().amax() < 1e-4
