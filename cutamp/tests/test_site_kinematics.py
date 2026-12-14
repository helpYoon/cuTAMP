"""Tests of the world's cuRobo kinematics: dedicated FK sites, soft joint limits, FK gradients and the trunk pose."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch
import yaml

from cutamp.tests.conftest import clone_particles, link_kinematics, needs_cuda


@needs_cuda
def test_site_kinematics_are_dedicated(world):
    from cutamp.problem.tamp_world import FK_SITES
    kins = [world.site_kinematics(s) for s in FK_SITES]
    assert len({id(k) for k in (*kins, world.kinematics, world.kinematics_jac)}) == len(FK_SITES) + 2 == 4
    assert all(world.site_kinematics(s) is k for s, k in zip(FK_SITES, kins))
    assert all(k.config is world.kinematics.config and k.compute_com and not k.compute_jacobian for k in kins)
    jac = world.kinematics_jac  # the Jacobian twin and the gate's torques share that config too
    assert jac.config is world.kinematics.config and jac.compute_com and jac.compute_jacobian
    assert world.segment_torques.kin.config is world.kinematics.config
    with pytest.raises(ValueError, match="rollout"):
        world.site_kinematics("refresh")


@needs_cuda
def test_same_shape_sites_keep_their_grads(world):
    # Same-shape FK calls on separate site instances keep each other's gradients intact.
    from curobo.kinematics import Kinematics
    torch.manual_seed(0)
    q1, q2 = [(world.q_init + 0.4 * torch.randn(48, world.q_init.numel(), device="cuda")).requires_grad_()
              for _ in range(2)]

    def fk_loss(kin, q):
        ks = kin.compute_kinematics(world.joint_state(q, heading=0.0, kin=kin))
        return ks.robot_spheres.square().sum() + ks.robot_com[..., :3].square().sum()

    solo1 = torch.autograd.grad(fk_loss(world.site_kinematics("rollout"), q1), q1)[0].clone()
    solo2 = torch.autograd.grad(fk_loss(world.site_kinematics("stepped_scene"), q2), q2)[0].clone()
    g1, g2 = torch.autograd.grad(
        fk_loss(world.site_kinematics("rollout"), q1) + fk_loss(world.site_kinematics("stepped_scene"), q2), (q1, q2))
    torch.testing.assert_close(g1, solo1, rtol=0, atol=1e-3)
    torch.testing.assert_close(g2, solo2, rtol=0, atol=1e-3)
    one = Kinematics(world.kinematics.config, compute_com=True)  # positive control: both calls on one instance
    torch.testing.assert_close(torch.autograd.grad(fk_loss(one, q1), q1)[0], solo1, rtol=0, atol=1e-3)
    h1, _ = torch.autograd.grad(fk_loss(one, q1) + fk_loss(one, q2), (q1, q2))
    assert float((h1 - solo1).abs().max()) > 1.0


def _yaml_soft_limits(model) -> dict:
    """Returns ``{joint: (lower, upper)}``, each URDF range shrunk by its ``position_limit_clip`` in the YAML."""
    kinematics = yaml.safe_load(model.cfg_path.read_text())["robot_cfg"]["kinematics"]
    urdf = model.cfg_path.parent / kinematics["urdf_path"]
    hard = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
            for j in ET.parse(urdf).getroot().findall("joint") if j.find("limit") is not None}
    hard |= {link["joint_name"]: tuple(link["joint_limits"])
             for link in kinematics["extra_links"].values() if "joint_limits" in link}
    cspace = kinematics["cspace"]
    clip = dict(zip(cspace["joint_names"], cspace["position_limit_clip"]))
    return {name: (hard[name][0] + clip[name], hard[name][1] - clip[name]) for name in cspace["joint_names"]}


@needs_cuda
def test_factories_keep_the_soft_limits_on_their_joints(world, planner):
    # Every factory's kinematics carries the YAML's soft limits on the right joints, by name.
    from cutamp.robots.curobo import TRAJOPT_POSITION_BOUND_WEIGHT, strip_heading
    from cutamp.robots.model import HEADING_JOINT
    model, soft = world.model, _yaml_soft_limits(world.model)
    builds = {"kinematics": world.kinematics, "kinematics_jac": world.kinematics_jac, "planner": planner.kinematics}
    for what, kin in builds.items():
        names = [n for n in kin.joint_names if n != HEADING_JOINT]
        assert names == list(model.joint_names), what
        lo, hi = strip_heading(kin, kin.get_joint_limits().position).double().cpu().numpy()
        want_lo, want_hi = np.array([soft[n] for n in names]).T
        assert np.abs(lo - want_lo).max() < 1e-6 and np.abs(hi - want_hi).max() < 1e-6, what
    # Trajopt bounds those limits at TRAJOPT_POSITION_BOUND_WEIGHT on its live cost.
    costs = [r.cost_manager.costs["cspace"] for r in planner.trajopt_solver.optimizer_rollouts]
    assert costs and all(float(c._weight[0]) == TRAJOPT_POSITION_BOUND_WEIGHT == 1e6 for c in costs)
    # The planner keeps the YAML's tool frames in the YAML's order.
    yml = yaml.safe_load(model.cfg_path.read_text())["robot_cfg"]["kinematics"]["tool_frames"]
    assert list(planner.kinematics.tool_frames) == list(planner.trajopt_solver.tool_frames) == yml


def _fd_check(f, x: dict, d: dict, eps: float = 1e-3) -> tuple:
    """Returns the sign agreement and median relative error of autograd's derivative of ``f(x)`` along ``d`` against
    central differences."""
    x = {k: v.detach().clone().requires_grad_(True) for k, v in x.items()}
    grads = torch.autograd.grad(f(x).sum(), list(x.values()))
    autograd = sum((g * d[k]).sum(-1) for g, k in zip(grads, x))
    with torch.no_grad():
        plus = f({k: v + eps * d[k] for k, v in x.items()}).clone()  # cuRobo reuses buffers
        minus = f({k: v - eps * d[k] for k, v in x.items()}).clone()
    fd = (plus - minus) / (2 * eps)
    rel = ((autograd - fd).abs() / fd.abs().clamp_min(1e-3)).median().item()
    agree = ((autograd * fd) > 0).float().mean().item()
    return agree, rel


def _assert_fd(results: dict) -> None:
    """Asserts each ``{name: (agree, rel)}`` has sign agreement above 98% and median relative error below 1e-2."""
    msg = "; ".join(f"{k}: sign agrees on {a:.1%}, median relative error {r:.3g}" for k, (a, r) in results.items())
    assert all(a > 0.98 and r < 1e-2 for a, r in results.values()), msg


def _tilt(q: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Returns ``q`` plus N(0, 0.3 rad) noise on every joint, which tilts the soles off the stance."""
    return q.detach() + 0.3 * torch.randn(q.shape, device=q.device, generator=gen)


@needs_cuda
def test_rollout_rotation_gradients_match_finite_differences(world, zero_plan):
    from cutamp.optimization.loop.rollout import RolloutFunction

    skeleton, particles = zero_plan
    rollout_fn = RolloutFunction(skeleton, world)
    p = clone_particles(particles)
    confs = [c for c in rollout_fn.conf_params if p[c].dtype.is_floating_point]
    gen = torch.Generator(device=world.device).manual_seed(0)
    p.update({c: _tilt(p[c], gen) for c in confs})
    d = {c: torch.randn(p[c].shape, device=p[c].device, generator=gen) for c in confs}

    def check(key: str) -> tuple:
        with torch.no_grad():
            W = torch.randn(rollout_fn(p)[key][..., :3, :3].shape, device=world.device, generator=gen)
        return _fd_check(lambda x: (rollout_fn({**p, **x})[key][..., :3, :3] * W).flatten(1).sum(-1),
                         {c: p[c] for c in confs}, d)

    _assert_fd({key: check(key) for key in ("world_from_ee", "world_from_soles")})


@needs_cuda
def test_com_gradient_matches_finite_differences(world, zero_plan):
    from cutamp.optimization.objective.balance import fk_state

    gen = torch.Generator(device=world.device).manual_seed(0)
    _, particles = zero_plan
    q0 = _tilt(torch.cat([v for k, v in particles.items() if k.startswith(("left_q", "right_q")) and v.ndim == 2]),
               gen)
    kin = world.site_kinematics("stepped_scene")
    W = torch.randn(q0.shape[0], 3, device=q0.device, generator=gen)

    def weighted_com(x) -> torch.Tensor:
        return (fk_state(world, x["q"], kin, heading=0.0).robot_com[..., :3].reshape(-1, 3) * W).sum(-1)

    d = torch.randn(q0.shape, device=q0.device, generator=gen)
    _assert_fd({"robot_com": _fd_check(weighted_com, {"q": q0}, {"q": d})})


@needs_cuda
def test_trunk_pose_from_q_has_the_fk_trunks_vertical(world):
    # trunk_pose_from_q's R[2, 2] equals cuRobo FK's on postures that pitch, roll and yaw at once.
    from cutamp.optimization.objective.balance import fk_state
    from cutamp.robots.model import trunk_pose_from_q
    names = list(world.model.joint_names)
    g = torch.Generator().manual_seed(0)
    q = world.q_init.detach().cpu().reshape(1, -1).repeat(16, 1)
    for joint, span in (("base_j_pitch", 0.6), ("base_j_roll", 0.3), ("base_j_yaw", 1.0)):
        q[:, names.index(joint)] = (2 * torch.rand(16, generator=g) - 1) * span
    q = q.to(world.device)
    ks = fk_state(world, q, link_kinematics(world), heading=0.0)
    trunk = ks.tool_poses.get_link_pose("trunk", make_contiguous=True)
    cos = trunk_pose_from_q(world.model, q.cpu())[..., 2, 2]
    assert torch.allclose(trunk.get_matrix()[..., 2, 2].cpu().double(), cos, atol=1e-5)
