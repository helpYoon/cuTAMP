"""Tests of setup_cutamp, which builds the planning world."""

import gc
import sys

import pytest
import torch

import cutamp.algorithm as alg
from cutamp.config import TAMPConfiguration
from cutamp.robots import load_t2
from cutamp.tests.conftest import blocks_env, needs_cuda


@pytest.fixture
def frees_the_world():
    """At teardown, frees the planning world that the test's ``setup_cutamp`` built and froze in the heap."""
    yield
    gc.unfreeze()
    sys.last_type = sys.last_value = sys.last_traceback = None  # drops a failed test's traceback and its locals
    gc.collect()
    torch.cuda.empty_cache()


@needs_cuda
def test_setup_builds_the_world_on_the_model_at_its_home(tmp_path, frees_the_world):
    cfg = TAMPConfiguration(enable_visualizer=False, experiment_root=str(tmp_path))
    _, _, _, world = alg.setup_cutamp(blocks_env(), cfg, experiment_id="setup", model=load_t2())
    assert world.model is load_t2() and world.q_init.tolist() == pytest.approx(world.model.home)
