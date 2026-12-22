"""Tests of the object scenes and the procedural cup."""
import numpy as np
import pytest

from cutamp.problem.utils import TABLE_THICKNESS, load_env, raise_surface_height, resolve_env_path

#: Each object scene and the ``--surface_height`` its scene file says it runs at.
SCENES = {"shelf": 0.0, "cylinder": 0.5, "cup": 0.5}


def _scene(name: str):
    return raise_surface_height(load_env(resolve_env_path(name)), SCENES[name])


def test_cup_is_watertight():
    cup = next(o for o in _scene("cup").movables if o.name == "cup").get_trimesh_mesh()  # as the planner loads it
    assert cup.is_watertight
    # Its outer diameter, with 1 um for the OBJ file's rounding.
    assert 2 * np.hypot(cup.vertices[:, 0], cup.vertices[:, 1]).max() <= 0.05 + 1e-6


@pytest.mark.parametrize("name", SCENES)
def test_scenes_load(name):
    env = _scene(name)
    floor = next(o for o in env.statics if o.name == "floor")
    assert floor.pose[2] + floor.dims[2] / 2 == 0  # its top at z = 0
    raised = env.movables + env.type_to_objects["Surface"]
    for obj in raised:  # within standing reach
        assert 0.35 <= obj.pose[0] <= 0.55 and abs(obj.pose[1]) <= 0.3, obj.name
    if SCENES[name]:  # the table top under the pad and the object 5 cm across at (0.35, -0.30), a mesh included
        table = next(o for o in env.statics if o.name == "table")
        assert abs(table.pose[2] + TABLE_THICKNESS / 2 - SCENES[name]) < 1e-9
        # The pad sets the x extent and the +y edge, the object the -y edge; 1 um for the mesh file's rounding.
        assert table.dims[:2] == pytest.approx([0.45, 0.55], abs=1e-6)
        assert table.pose[:2] == pytest.approx([0.55, -0.05], abs=1e-6)
