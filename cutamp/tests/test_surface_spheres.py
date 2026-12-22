"""Tests of the movables' surface collision spheres."""
import os

import numpy as np
import pytest
import torch

from cutamp.problem.utils import get_env_dir, load_env, resolve_env_path
from cutamp.tests.conftest import needs_cuda
from cutamp.utils.shapes import SPHERE_RADIUS, sample_edge_spheres, sample_greedy_surface_spheres


def test_block_spheres_ignore_numpy_global_state():
    block = load_env(os.path.join(get_env_dir(), "blocks.yml")).movables[0]
    state = np.random.get_state()
    try:
        np.random.seed(1)
        first = sample_greedy_surface_spheres(block)
        np.random.seed(2)
        second = sample_greedy_surface_spheres(block)
    finally:
        np.random.set_state(state)
    assert torch.equal(first, second)


@pytest.mark.parametrize("scene, name", [("blocks", "block2"), ("shelf", "box"), ("cylinder", "cylinder"), ("cup", "cup"),
                                         ("reach_0_95", "part")])
def test_the_edge_spheres_hold_every_sharp_edge(scene, name):
    obj = next(o for o in load_env(resolve_env_path(scene)).movables if o.name == name)
    mesh = obj.get_trimesh_mesh()
    ends = mesh.vertices[mesh.face_adjacency_edges[mesh.face_adjacency_angles > np.pi / 4]]
    points = (ends[:, 0, None] + np.linspace(0, 1, 101)[:, None] * (ends[:, 1] - ends[:, 0])[:, None]).reshape(-1, 3)
    centers = sample_edge_spheres(obj)[:, :3].double().numpy()
    assert np.linalg.norm(points[:, None] - centers[None], axis=-1).min(1).max() <= SPHERE_RADIUS + 1e-6


def _world_with_block3_at(bottom: float):
    """Return the blocks scene's world, built without grasps, with block3's bottom ``bottom`` metres over the floor."""
    from cutamp.problem.tamp_world import TAMPWorld
    from cutamp.robots import load_t2

    env = load_env(os.path.join(get_env_dir(), "blocks.yml"))
    block = next(o for o in env.movables if o.name == "block3")
    block.pose[2] = block.dims[2] / 2 + bottom
    return TAMPWorld(env, load_t2())


@needs_cuda
@pytest.mark.parametrize("bottom", [0.0, -0.003], ids=["resting", "measured 3 mm low"])
def test_a_resting_objects_spheres_end_at_its_support(bottom):
    from cutamp.problem.tamp_world import check_tamp_world_not_in_collision
    from cutamp.utils.common import transform_spheres

    world = _world_with_block3_at(bottom)
    check_tamp_world_not_in_collision(world)
    spheres, full = (x.to(world.device) for x in (world.get_collision_spheres("block3"),
                                                  sample_greedy_surface_spheres(world.get_object("block3"))))
    pose = world.get_object_pose("block3")
    there = transform_spheres(full, pose)
    assert world.collision_fn(transform_spheres(spheres, pose)[None, None].contiguous()) <= 1e-6
    torch.testing.assert_close(spheres[:, 3], there[:, 2].clamp(max=SPHERE_RADIUS), atol=1e-5, rtol=0)
    assert torch.equal(spheres[:, :3], full[:, :3]) and (spheres[:, 3] < SPHERE_RADIUS - 1e-5).any()
    # An object clear of the scene keeps every sphere whole.
    clear = sample_greedy_surface_spheres(world.get_object("block2"))
    assert torch.equal(world.get_collision_spheres("block2").cpu(), clear)


@needs_cuda
def test_an_object_sunk_into_the_scene_is_refused():
    from cutamp.problem.tamp_world import check_tamp_world_not_in_collision

    with pytest.raises(ValueError, match="block3"):
        check_tamp_world_not_in_collision(_world_with_block3_at(-0.02))
