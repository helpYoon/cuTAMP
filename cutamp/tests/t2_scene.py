"""The T2's first scene and its planning world, for the tests: T1's blocks scene on a 0.75 m table (``--env blocks_t1
--surface_height 0.75``), the robot at its home, each hand with its own GraspGenX grasps.

A test module takes the world by assigning the fixtures to the same names in its own namespace (pytest finds a fixture
by its name in the module; an imported fixture trips ruff's F811), both of them, so teardown can free the world::

    _t2_world_slot, t2_world = t2_scene._t2_world_slot, t2_scene.t2_world

It must not build a second world while it holds this one: two planning worlds at once run a 24 GiB card out of memory.
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import os
import sys
from typing import TYPE_CHECKING

import pytest
import torch

from cutamp.tests.conftest import _NO_GRASPGENX, HAS_GRASPGENX

if TYPE_CHECKING:
    from cutamp.problem import TAMPEnvironment
    from cutamp.problem.tamp_world import TAMPWorld


def t2_blocks_env(height: float = 0.75) -> TAMPEnvironment:
    """blocks_t1 with its blocks and goal pad raised onto a table top ``height`` metres up
    (``problem.utils.raise_surface_height``); nothing else in the scene changes."""
    from cutamp.problem.utils import get_env_dir, load_env, raise_surface_height

    return raise_surface_height(load_env(os.path.join(get_env_dir(), "blocks_t1.yml")), height)


def make_t2_world() -> TAMPWorld:
    """:func:`t2_blocks_env`'s world on the T2's model, starting at its home, each hand's grasps of the movables made
    with that hand's GraspGenX description. Without GraspGenX it skips the calling test, or every test of the calling
    fixture."""
    if not HAS_GRASPGENX:
        pytest.skip(_NO_GRASPGENX)
    from curobo.types import DeviceCfg

    from cutamp.problem.tamp_world import TAMPWorld
    from cutamp.robots import load_container, load_model
    from cutamp.robots.model import load_sweep_volume
    from cutamp.sampling.grasps import grasp_sets

    dc, model, env = DeviceCfg(), load_model("t2"), t2_blocks_env()
    robot = load_container(model, dc)
    q_init = torch.as_tensor(model.home, dtype=torch.float32, device=dc.device)
    world = TAMPWorld(env=env, device_cfg=dc, robot=robot, q_init=q_init, grasps={})
    for arm, path in model.sweep_volume.items():
        # 128: the planner's default particle count (TAMPConfiguration.num_particles), at which test_t2_hand's
        # BLOCK_GRASPS were measured.
        sets = grasp_sets(env.movables, dc.device, max_grasps=128, sweep_volume=load_sweep_volume(path))
        world.grasps.update({world.grasp_key(name, arm): grasps for name, grasps in sets.items()})
    return world


def _boom(*args, **kwargs):
    """Stands in, in a test, for the loader of the stepping model or of the reach map: a robot that cannot step must
    ask for neither."""
    raise AssertionError("a robot that cannot step asked for the stepping model or the reach map")


def no_step_world(world: TAMPWorld) -> TAMPWorld:
    """A shallow copy of ``world`` whose model cannot step (``can_step`` False), sharing its kinematics and everything
    else. For tests only: nothing in cuTAMP turns stepping off on a robot that can step."""
    copied = copy.copy(world)
    copied.robot_container = dataclasses.replace(
        world.robot_container, model=dataclasses.replace(world.model, can_step=False))
    return copied


@pytest.fixture(scope="module")
def _t2_world_slot():
    """Holds ``t2_world``'s world, so teardown can free it: ``t2_world`` is torn down first, and with it pytest's own
    reference to the world (conftest's ``_real_world_slot``)."""
    slot = [make_t2_world()]
    yield slot
    slot.clear()
    sys.last_type = sys.last_value = sys.last_traceback = None  # a failed test's traceback holds its locals
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def t2_world(_t2_world_slot):
    """:func:`make_t2_world`'s world, one per module."""
    return _t2_world_slot[0]
