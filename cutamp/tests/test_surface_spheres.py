"""Tests of the movables' surface collision spheres."""
import os

import numpy as np
import torch

from cutamp.problem.utils import get_env_dir, load_env
from cutamp.utils.shapes import sample_greedy_surface_spheres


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
