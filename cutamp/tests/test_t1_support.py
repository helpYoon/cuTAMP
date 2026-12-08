"""The multibody ZMP and the CoM it is compared with are measured in the stance frame. The GPU
tests share conftest's module-scoped ``real_world``: one world per module."""

import torch

from cutamp.tests.conftest import needs_cuda


def _home(world) -> torch.Tensor:
    return torch.tensor(world.model.home, device=world.device).view(1, -1)


def _mid_sole_xy(world) -> torch.Tensor:
    """The home mid-sole, world xy: the midpoint of the two planted soles."""
    return world.stance_soles[:, :2, 3].mean(0)


@needs_cuda
def test_zmp_frame_is_the_stance(real_world):
    # At rest the multibody ZMP is the CoM, and both are measured from the stance: the home mid-sole, z = 0 on the
    # sole plane. The stance is massless, so it moves neither.
    from curobo.types import JointState
    from cutamp.optimization.objective.balance import fk_state, com_zmp_in_support
    home = _home(real_world)
    rest = torch.zeros_like(home.expand(3, -1))
    com, zmp = com_zmp_in_support(real_world, JointState(position=home.expand(3, -1), velocity=rest, acceleration=rest,
                                                         joint_names=list(real_world.model.joint_names)), heading=0.0)
    want = fk_state(real_world, home, heading=0.0).robot_com[..., :2].reshape(1, 2) - _mid_sole_xy(real_world)
    torch.testing.assert_close(com, want.expand(3, 2), rtol=0.0, atol=1e-6)
    torch.testing.assert_close(zmp, com, rtol=0.0, atol=1e-6)
    kp = real_world.kinematics.kinematics_config
    assert float(kp.link_masses_com[kp.link_name_to_idx_map["stance"], 3]) == 0.0
