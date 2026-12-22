"""Tests of a held object's collision spheres and which objects stay world obstacles."""
import pytest
import torch
from curobo.types import JointState, Pose
from scipy.spatial.transform import Rotation

import cutamp.motion.motion_solver as ms
from cutamp.tests.conftest import needs_cuda, world_stances
from cutamp.utils.collision import WorldCollisionCost
from cutamp.utils.common import transform_spheres
from cutamp.utils.shapes import SPHERE_RADIUS


def _home_js(world):
    """Return ``world.q_init`` as a ``[1, n]`` planner JointState."""
    return JointState.from_position(world.q_init.reshape(1, -1), joint_names=list(world.model.joint_names))


def _cup_world():
    """Return the cup scene at 0.5 m with the blocks scene's block3 added on the floor, built without grasps."""
    from cutamp.problem.utils import load_env, raise_surface_height, resolve_env_path
    from cutamp.robots import load_t2
    from cutamp.problem.tamp_world import TAMPWorld
    env = raise_surface_height(load_env(resolve_env_path("cup")), 0.5)
    block = next(o for o in load_env(resolve_env_path("blocks")).movables if o.name == "block3")
    env.movables.append(block)
    env.type_to_objects["Movable"].append(block)
    return TAMPWorld(env, load_t2())


def _held_spheres(planner, js, arm):
    """Return the ``[n, 4]`` world spheres of ``arm``'s attach link at ``js``."""
    idx = planner.attachment_manager.kinematics_params.get_sphere_index_from_link_name(ms._ATTACH_LINK_FOR_ARM[arm])
    return planner.kinematics.compute_kinematics(js).robot_spheres.view(-1, 4)[idx]


def _enabled(planner) -> dict:
    """Return each scene obstacle's collision flag by name."""
    data = planner.scene_collision_checker.data
    return {name: bool(store.enable[0, store.get_idx(name)]) for store in (data.cuboids, data.meshes)
            for name in store.get_names(0)}


@needs_cuda
def test_a_held_object_is_its_surface_spheres_and_its_place_reenables_only_it():
    """A held cup is its surface spheres, it leaves the scene while held, and its place re-enables it alone."""
    world = _cup_world()
    planner = ms.build_motion_planner(world, initial_soles=world_stances(world, 1)[0])
    js, before = _home_js(world), _enabled(planner)
    assert set(before) >= {"cup", "block3", "table", "goal", "floor"} and all(before.values())
    ms._attach_object(planner, world, "cup", world.get_object_pose("cup"), js, "left")
    ms._attach_object(planner, world, "block3", world.get_object_pose("block3"), js, "right")
    surface = transform_spheres(world.get_held_spheres("cup"), world.get_object_pose("cup"))
    # 1e-5 allows for float32 and for trimming twice, 1 um each.
    torch.testing.assert_close(_held_spheres(planner, js, "left")[:len(surface)], surface, atol=1e-5, rtol=0)
    assert _enabled(planner) == {**before, "cup": False, "block3": False}, "while held"
    ms._detach_object(planner, "cup", "left")
    assert _enabled(planner) == {**before, "block3": False}, "after LeftPlace"
    ms._detach_object(planner, "block3", "right")
    assert _enabled(planner) == before, "after RightPlace"


@needs_cuda
@pytest.mark.parametrize("bottom", [0.0, -0.003], ids=["resting", "measured 3 mm low"])
def test_an_object_picked_up_from_its_support_starts_clear_of_it(bottom):
    world = _cup_world()
    block = world.get_object("block3")
    block.pose[2] = block.dims[2] / 2 + bottom  # the floor's top is z = 0
    planner = ms.build_motion_planner(world, initial_soles=world_stances(world, 1)[0])
    js = _home_js(world)
    ms._attach_object(planner, world, "block3", world.get_object_pose("block3"), js, "left")
    spheres = _held_spheres(planner, js, "left")
    assert (spheres[:, 3] > 0).any()
    assert world.collision_fn(spheres[None, None].contiguous()) == 0


@needs_cuda
def test_a_held_blocks_edge_inside_a_table_is_a_collision():
    """A held block with an upright edge 5 mm inside the side of a table turned 45 degrees to it collides."""
    world = _cup_world()
    planner = ms.build_motion_planner(world, initial_soles=world_stances(world, 1)[0])
    js = _home_js(world)
    ms._attach_object(planner, world, "block3", world.get_object_pose("block3"), js, "left")
    spheres = _held_spheres(planner, js, "left")[None, None].contiguous()
    block, table = world.get_object("block3"), world.get_object("table")
    pose = world.get_object_pose("block3").clone()
    turn = pose.new_tensor([[1, -1, 0], [1, 1, 0], [0, 0, 2**0.5]]) / 2**0.5  # the table's x axis along the diagonal
    pose[:3, :3] = pose[:3, :3] @ turn
    checker = planner.scene_collision_checker
    cost = WorldCollisionCost(checker, checker.device_cfg)
    for inside, hit in ((-0.01, False), (0.005, True)):
        table_pose = pose.clone()
        table_pose[:3, 3] += pose[:3, 0] * (block.dims[0] / 2**0.5 + table.dims[0] / 2 - inside)
        checker.update_obstacle_pose(name="table", w_obj_pose=Pose.from_matrix(table_pose[None]))
        assert bool(cost(spheres) > 0) == hit, f"the edge {1000 * inside:.0f} mm inside"


@needs_cuda
def test_a_lifted_block_collides_with_a_corner_in_its_bottom_face():
    """Off its support a held block is whole: the table's corner 2 mm inside its bottom face, 4 mm beside a sphere's
    center, collides."""
    world = _cup_world()
    block = world.get_object("block3")
    block.pose[2] = block.dims[2] / 2  # on the floor, whose top is z = 0
    planner = ms.build_motion_planner(world, initial_soles=world_stances(world, 1)[0])
    js, table = _home_js(world), world.get_object("table")
    ms._attach_object(planner, world, "block3", world.get_object_pose("block3"), js, "left")
    ms._size_held(planner, "left", torch.full_like(world.get_held_spheres("block3")[:, 3], SPHERE_RADIUS))
    corner = torch.tensor(table.dims) / 2
    pose = torch.eye(4)
    pose[:3, :3] = torch.from_numpy(Rotation.align_vectors([[0, 0, 1]], [(corner / corner.norm()).tolist()])[0]
                                    .as_matrix())  # the table stands on one corner, the opposite one straight up
    checker = planner.scene_collision_checker
    cost, spheres = WorldCollisionCost(checker, checker.device_cfg), _held_spheres(planner, js, "left")
    checker.enable_obstacle(name="floor", enable=False)
    bottom = spheres[spheres[:, 2].argmin(), :3].cpu()  # a sphere's center on the face the block rested on
    for inside, hit in ((-0.01, False), (0.002, True)):
        pose[:3, 3] = bottom + torch.tensor([0.004, 0, inside - corner.norm()])
        checker.update_obstacle_pose(name="table", w_obj_pose=Pose.from_matrix(pose[None].to(spheres)))
        assert bool(cost(spheres[None, None].contiguous()) > 0) == hit, f"the corner {1000 * inside:.0f} mm inside"


@needs_cuda
def test_a_lifted_blocks_edge_collides_with_a_table_edge_wherever_they_cross():
    """Off its support a held block's bottom edge, 1 mm short of a table's edge crossing it corner to corner, collides
    at every place along it, and 12 mm short nowhere."""
    world = _cup_world()
    planner = ms.build_motion_planner(world, initial_soles=world_stances(world, 1)[0])
    js, table = _home_js(world), world.get_object("table")
    block, world_from_block = world.get_object("block3"), world.get_object_pose("block3")
    ms._attach_object(planner, world, "block3", world_from_block, js, "left")
    ms._size_held(planner, "left", torch.full_like(world.get_held_spheres("block3")[:, 3], SPHERE_RADIUS))
    checker = planner.scene_collision_checker
    cost, spheres = WorldCollisionCost(checker, checker.device_cfg), _held_spheres(planner, js, "left")
    checker.enable_obstacle(name="floor", enable=False)
    # In the block's frame: its bottom edge at +x runs along y, and the table is turned so that its own top edge at -x
    # crosses that edge at 90 degrees, pointing at it.
    half, s = torch.tensor(block.dims) / 2, 2**-0.5
    out, along = torch.tensor([s, 0, -s]), torch.tensor([0.0, 1, 0])  # away from the block, and along its edge
    x, z = s * (along + out), s * (along - out)
    turn = torch.stack([x, torch.linalg.cross(z, x), z], dim=1)
    edge = torch.tensor([-table.dims[0] / 2, 0, table.dims[2] / 2])
    for short, hit in ((0.001, True), (0.012, False)):
        for at in torch.linspace(-half[1], half[1], 26).tolist():
            pose = torch.eye(4)
            pose[:3, :3] = turn
            pose[:3, 3] = torch.tensor([half[0], at, -half[2]]) + short * out - turn @ edge
            checker.update_obstacle_pose(
                name="table", w_obj_pose=Pose.from_matrix((world_from_block @ pose.to(world_from_block))[None]))
            assert bool(cost(spheres[None, None].contiguous()) > 0) == hit, f"{1000 * short:.0f} mm short at {at:.3f} m"
