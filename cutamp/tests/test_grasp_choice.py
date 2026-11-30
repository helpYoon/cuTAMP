import math
from types import SimpleNamespace

import torch


def test_free_placement_projection_matches_the_final_rotated_footprint_and_support_checks():
    from cutamp.optimization.objective.cost_function import CostFunction
    from cutamp.utils.placement import PLACEMENT_SUPPORT_GAP_M, project_supported_placement
    from cutamp.utils.common import action_4dof_to_mat4x4, transform_spheres

    spheres = torch.tensor([[-.13, 0, .02, .05], [.07, 0, .08, .02]])
    bounds = torch.tensor([[.5, -.06, .05], [.9, .06, .1]])
    poses = torch.tensor([[.45, .1, .15, 0.], [.9, .1, .17, math.pi], [.72, .15, .25, math.pi / 2]])
    projected = project_supported_placement(poses, spheres, bounds)
    moved = transform_spheres(spheres, action_4dof_to_mat4x4(projected))
    cost = SimpleNamespace(surface_to_placements={"pad": [("part", "p")]},
                           surface_to_aabb={"pad": bounds[:, :2]}, surface_to_target_z={"pad": .1 + PLACEMENT_SUPPORT_GAP_M},
                           surface_to_sphere_counts={"pad": (2,)}, surface_to_sphere_idx_map={"pad": torch.zeros(2, dtype=torch.long)})
    rollout = {"num_particles": 3, "action_to_pose_ts": {"p": 0}}
    checked = CostFunction.stable_placement_costs(cost, rollout, {"part": moved[:, None]})["values"]
    assert checked["pad_in_xy"][:2].max() < 1e-6
    assert checked["pad_in_xy"][2] > .07  # rotating the long axis onto the narrow side cannot fit
    assert checked["pad_support"].max() < 1e-6
    torch.testing.assert_close(projected[:, 3], poses[:, 3])


def _gated_world(scores, monkeypatch):
    """A stand-in world for ``TAMPWorld.grasp_candidates`` on the CPU: ``len(scores)`` grasps with these scores, the
    hand's sphere drop stubbed to keep every one of them, and no pad sweeps (so no thumb rule)."""
    from cutamp.problem import tamp_world
    from cutamp.problem.tamp_world import TAMPWorld
    from cutamp.sampling.grasps import GraspSet

    n = len(scores)
    grasps = GraspSet(torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]]).repeat(n, 1), torch.tensor(scores))
    mesh = SimpleNamespace(bounds=torch.zeros(2, 3).numpy())
    world = SimpleNamespace(
        _grasp_candidates={}, _grasp_counts={}, grasps={"k": grasps}, grasp_key=lambda obj, arm: "k",
        hand_spheres=lambda arm: None, get_collision_spheres=lambda obj: None,
        get_object=lambda obj: SimpleNamespace(get_trimesh_mesh=lambda: mesh),
        tool_from_ee={"tool": torch.eye(4)}, tool_frame_for_arm=lambda arm: "tool",
        model=SimpleNamespace(pad_sweeps=None))
    world.grasp_counts = world._grasp_counts
    monkeypatch.setattr(tamp_world, "drop_grasps", lambda *a, **k: torch.ones(n, dtype=torch.bool))
    return world, TAMPWorld


def test_the_gate_keeps_0_7_and_drops_below(monkeypatch):
    world, cls = _gated_world([0.95, 0.7, 0.69, 0.2], monkeypatch)
    got = cls.grasp_candidates(world, "obj", "left")
    assert got.scores.tolist() == [torch.tensor(0.95).item(), torch.tensor(0.7).item()]
    assert world._grasp_counts[("obj", "left")] == (4, 2, 2, 2)


def test_a_pick_whose_grasps_all_fail_the_gate_names_it(monkeypatch):
    import pytest
    from cutamp.sampling.grasps import NoGraspCandidates, pick_pools

    world, cls = _gated_world([0.5, 0.69], monkeypatch)
    world.grasp_candidates = lambda obj, arm: cls.grasp_candidates(world, obj, arm)
    op = SimpleNamespace(operator=SimpleNamespace(metadata=SimpleNamespace(action_type="pick", arm="left")),
                         values=("obj", "g", None))
    with pytest.raises(NoGraspCandidates, match=r"0\.7.*\(2, 0"):
        pick_pools(world, [op])
