"""Tests of where a held mesh's collision spheres go and which objects stay world obstacles."""
import pytest
from curobo.types import JointState

import cutamp.motion.motion_solver as ms
from cutamp.tests.conftest import needs_cuda, world_stances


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


def _enabled(planner) -> dict:
    """Return each scene obstacle's collision flag by name."""
    data = planner.scene_collision_checker.data
    return {name: bool(store.enable[0, store.get_idx(name)]) for store in (data.cuboids, data.meshes)
            for name in store.get_names(0)}


@needs_cuda
def test_held_cup_sits_in_its_hull_and_its_place_reenables_only_it():
    """A held cup's spheres sit inside its hull, it leaves the scene while held, and its place re-enables it alone."""
    world = _cup_world()
    planner = ms.build_motion_planner(world, initial_soles=world_stances(world, 1)[0])
    kp = planner.attachment_manager.kinematics_params
    js, before = _home_js(world), _enabled(planner)
    assert set(before) >= {"cup", "block3", "table", "goal", "floor"} and all(before.values())
    ms._attach_object(planner, "cup", js, "left", frame=world.tool_frame_for_arm("left"))
    ms._attach_object(planner, "block3", js, "right", frame=world.tool_frame_for_arm("right"))
    idx = kp.get_sphere_index_from_link_name(ms._ATTACH_LINK_FOR_ARM["left"])
    live = kp.link_spheres[0, idx, 3] > 0
    spheres = planner.kinematics.compute_kinematics(js).robot_spheres.view(-1, 4)[idx][live].double().cpu().numpy()
    cup = next(o for o in world.movables if o.name == "cup")
    hull = cup.get_trimesh_mesh(transform_with_pose=True).convex_hull
    # A sphere inside a convex hull is at least its radius inside every face's plane.
    out = ((spheres[:, None, :3] - hull.triangles[None, :, 0]) * hull.face_normals[None]).sum(-1) + spheres[:, 3:]
    assert len(spheres) and out.max() <= 1e-4, f"{len(spheres)} spheres, up to {1000 * out.max():.2f} mm outside"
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
    kp, js = planner.attachment_manager.kinematics_params, _home_js(world)
    ms._attach_object(planner, "block3", js, "left", frame=world.tool_frame_for_arm("left"))
    idx = kp.get_sphere_index_from_link_name(ms._ATTACH_LINK_FOR_ARM["left"])
    spheres = planner.kinematics.compute_kinematics(js).robot_spheres.view(-1, 4)[idx]
    assert (spheres[:, 3] > 0.005).any()
    assert world.collision_fn(spheres[None, None].contiguous()) == 0
