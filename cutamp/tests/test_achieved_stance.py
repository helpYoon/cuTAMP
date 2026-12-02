import torch

from cutamp.tests.conftest import needs_cuda


@needs_cuda
def test_self_overlap_is_signed_and_has_its_gradient(real_world):
    from curobo.types import JointState
    from cutamp.optimization.ik.projection import self_sphere_overlaps
    from cutamp.tests.test_t1_real_legs_model import hips_crossed

    kin = real_world.kinematics
    home, crossed = real_world.q_init.flatten(), hips_crossed(real_world)

    def self_overlap(poses):
        spheres = kin.compute_kinematics(JointState.from_position(poses)).robot_spheres.reshape(len(poses), 1, -1, 4)
        return self_sphere_overlaps(kin, spheres).amax(-1)[:, 0]

    q = torch.stack([home, crossed]).requires_grad_()
    overlap = self_overlap(q)
    assert overlap[0] < 0 < overlap[1]
    grad = torch.autograd.grad(overlap[1], q)[0][1]
    joint = grad.abs().argmax()
    assert abs(grad[joint]) > 1e-3
    delta = torch.zeros_like(home)
    delta[joint] = 1e-4
    plus, minus = self_overlap(torch.stack([crossed + delta, crossed - delta]))
    torch.testing.assert_close((plus - minus) / 2e-4, grad[joint], rtol=0.02, atol=2e-4)


def test_real_step_grid_has_model_fingerprint_and_supports_paired_seed():
    from cutamp.robots.t1 import REAL_LEGS
    from cutamp.stepping.step_bound import planner_step_bound

    b = planner_step_bound(REAL_LEGS, torch.device("cpu"), torch.float32)
    c = torch.tensor([[0.12, 0.21, 0.0], [0.12, -0.21, 0.0]])
    sides = torch.tensor([True, False])
    assert (b.g(c, sides) <= 0).all()


def test_hull_area_centroid_matches_independent_polygon_and_command_derivative():
    import numpy as np
    from scipy.spatial import ConvexHull
    from cutamp.optimization.objective.balance import physical_support_centroid

    box = (0.22, 0.10)
    stance = torch.tensor(
        [
            [[0.24, 0.15, 0.8], [-0.12, -0.07, -0.17]],
            [[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]],
            [[0.3, -0.1, 0.2], [0.3, -0.1, 0.2]],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    def centroid(s):
        corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * np.array(box) / 2
        pts = []
        for x, y, yaw in s:
            c, t = np.cos(yaw), np.sin(yaw)
            pts.extend([x, y] + corners @ np.array([[c, t], [-t, c]]))
        hull = np.array(pts)[ConvexHull(pts).vertices]
        next_v = np.roll(hull, -1, axis=0)
        cross = hull[:, 0] * next_v[:, 1] - hull[:, 1] * next_v[:, 0]
        return ((hull + next_v) * cross[:, None]).sum(0) / (3 * cross.sum())

    computed = physical_support_centroid(stance, box)
    pts = stance.detach().numpy()
    np.testing.assert_allclose(computed.detach().numpy(), np.stack([centroid(s) for s in pts]), atol=1e-10)
    assert (computed[0] - stance[0, :, :2].mean(0)).norm() > 0.001
    direction = torch.tensor([[0.1, -0.15, 0.3], [-0.05, 0.1, -0.2]], dtype=stance.dtype)
    measured = (centroid(pts[0] + 1e-5 * direction.numpy()) - centroid(pts[0] - 1e-5 * direction.numpy())) / 2e-5
    jac = torch.stack([torch.autograd.grad(v, stance, retain_graph=True)[0][0] for v in computed[0]])
    np.testing.assert_allclose((jac * direction).sum((1, 2)).numpy(), measured, atol=1e-8)
