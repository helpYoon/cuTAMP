"""The robot a run plans on: its configuration's ``robot`` (``--robot``), which the run's setup builds.

Its own module: ``setup_cutamp`` builds a planning world, and ``test_robot_model`` holds its module's T2 world while
its tests run; two planning worlds at once run a 24 GiB card out of memory.
"""

import gc
import sys
from types import SimpleNamespace

import pytest
import torch

import cutamp.algorithm as alg
from cutamp.config import TAMPConfiguration
from cutamp.robots import load_model
from cutamp.tests.conftest import needs_cuda
from cutamp.tests.t2_scene import t2_blocks_env


@pytest.fixture
def frees_the_world():
    """At teardown, frees the planning world the test's ``setup_cutamp`` built: setup freezes the heap (``gc.freeze``),
    and a frozen world in a reference cycle would outlive the test, into the next module's."""
    yield
    gc.unfreeze()
    sys.last_type = sys.last_value = sys.last_traceback = None  # a failed test's traceback holds its locals
    gc.collect()
    torch.cuda.empty_cache()


@needs_cuda
def test_setup_builds_the_configured_robot(tmp_path, frees_the_world):
    cfg = TAMPConfiguration(robot="t2", enable_visualizer=False, experiment_root=str(tmp_path))
    _, _, _, world = alg.setup_cutamp(t2_blocks_env(), cfg, experiment_id="setup")
    assert world.model is load_model("t2") and world.q_init.tolist() == pytest.approx(world.model.home)


def test_a_hands_missing_grasps_are_its_own_on_the_t2():
    # The run asks for the grasps a pick lacks under the run's model's key (tamp_world.grasp_key): the object's name
    # on the T1, whose hands share one description; (object, arm) on the T2, whose hands have one each, so one hand's
    # grasps of an object are not the other's.
    def pick(obj, arm):
        meta = SimpleNamespace(action_type="pick", arm=arm)
        return SimpleNamespace(values=(obj, "grasp", "q"), operator=SimpleNamespace(metadata=meta))

    skeleton = [pick("block3", "left"), pick("block2", "right")]
    world = SimpleNamespace(grasps={"block3": "T1's", ("block2", "left"): "the left hand's"}, get_object=str)
    assert alg.ungrasped(world, skeleton, model=load_model("t1")) == ["block2"]
    assert alg.ungrasped(world, skeleton, model=load_model("t2")) == ["block3", "block2"]
    assert alg.ungrasped(world, skeleton, model=load_model("t2"), arms=["left"]) == ["block3"]
    world.grasps[("block2", "right")] = "the right hand's"
    assert alg.ungrasped(world, skeleton, model=load_model("t2")) == ["block3"]
