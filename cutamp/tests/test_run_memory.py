"""Tests of GPU memory across planning runs in one process."""

import gc
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from cutamp.tests.conftest import needs_cuda, needs_graspgenx

#: The allowed memory growth between plans, an eighth of one cuBLAS workspace.
TOLERANCE_BYTES = 2**20

_THREE_PLANS = """
import gc
import os
import sys

import torch

import cutamp
from cutamp.algorithm import run_cutamp
import pytest

from cutamp.config import TAMPConfiguration, validate_tamp_config
from cutamp.tests.conftest import (blocks_env, default_checker, default_reducer, first_schedules, left_pick,
                                   only_schedule)

from cutamp.motion import motion_solver as ms

# Every stream of torch's pool gets its cuBLAS workspaces first, this thread's and autograd's (twice round, the
# pool's counter is shared), so what the plans are compared on is what a plan keeps beyond them.
a, b = torch.randn(64, 3, 3, device="cuda", requires_grad=True), torch.randn(64, 3, 1, device="cuda")
for _ in range(64):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        (a @ b).sum().backward()
    torch.cuda.current_stream().wait_stream(side)
del a, b, side
builds, build = [], ms.build_motion_planner
ms.build_motion_planner = lambda *args, **kwargs: builds.append(1) or build(*args, **kwargs)
config = TAMPConfiguration(num_particles=16, num_opt_steps=20, curobo_plan=True,
                           enable_visualizer=False, experiment_root=sys.argv[1])
validate_tamp_config(config)
only_schedule(pytest.MonkeyPatch(), ("none",), "left")  # the standing pick: a stance a step reaches gets its own planner
first_schedules(pytest.MonkeyPatch(), 1)
for k in range(3):
    env = left_pick(blocks_env())
    torch.manual_seed(1)
    plan, _, _ = run_cutamp(env, config, default_reducer(), default_checker(), experiment_id=f"t2_{k}")
    assert plan is not None
    del plan, env
    gc.collect()
    torch.cuda.synchronize()
    print("ALLOCATED", torch.cuda.memory_allocated(), flush=True)
print("BUILDS", len(builds), flush=True)
assert os.path.realpath(cutamp.__file__).startswith(os.getcwd() + os.sep), cutamp.__file__
"""


@needs_cuda
@needs_graspgenx
@pytest.mark.slow
def test_three_t2_plans_in_a_fresh_process_as_the_planner_ships(tmp_path):
    """Three plans in a fresh process share one fallback planner, and the third allocates no more than the second."""
    run = subprocess.run([sys.executable, "-B", "-c", _THREE_PLANS, str(tmp_path)], capture_output=True, text=True,
                         check=False,  # a failure's stderr goes into the assertion's message
                         cwd=Path(__file__).resolve().parents[2])
    assert run.returncode == 0, run.stderr[-3000:]
    allocated = [int(line.split()[1]) for line in run.stdout.splitlines() if line.startswith("ALLOCATED")]
    assert len(allocated) == 3 and abs(allocated[2] - allocated[1]) <= TOLERANCE_BYTES, allocated
    lines = run.stdout.splitlines()
    assert "BUILDS 1" in lines, run.stdout[-500:]


@needs_cuda
def test_the_workspaces_stay_while_a_captured_graph_lives():
    """While a captured graph is alive, the workspace clear frees nothing and the graph still replays right."""
    from cutamp.algorithm import free_cublas_workspaces

    a, b = torch.randn(64, 3, 3, device="cuda"), torch.randn(64, 3, 1, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        a @ b  # the warm-up allocates the stream's workspace
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        out = a @ b
    torch.cuda.synchronize()
    gc.unfreeze()
    gc.collect()  # collects an earlier test's garbage so it does not count as freed
    before = torch.cuda.memory_allocated()
    assert free_cublas_workspaces() is False
    assert torch.cuda.memory_allocated() == before
    a.copy_(torch.randn_like(a))
    graph.replay()
    torch.testing.assert_close(out, a @ b)


def test_a_failed_run_raises_its_own_error_when_the_clear_fails(monkeypatch):
    """When the end-of-run clear fails, a run that raised surfaces its own error and a run that returned the clear's."""
    from types import SimpleNamespace

    import cutamp.algorithm as alg

    def sticky():
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    def failed_run(*args, **kwargs):
        raise ValueError("the run's own")

    monkeypatch.setattr(alg, "free_cublas_workspaces", sticky)
    monkeypatch.setattr(alg, "_run_planner", failed_run)
    config = SimpleNamespace(curobo_plan=False)
    with pytest.raises(ValueError, match="the run's own"):
        alg.run_cutamp(None, config, None, None, experiment_id="x")
    monkeypatch.setattr(alg, "_run_planner", lambda *args, **kwargs: "plan")
    with pytest.raises(RuntimeError, match="illegal memory access"):
        alg.run_cutamp(None, config, None, None, experiment_id="x")


@needs_cuda
def test_the_graph_scan_warns_nothing():
    """The scan for a live CUDA graph raises no warning."""
    import warnings

    import torch.distributed  # noqa: F401  (puts reduce_op on the heap)

    from cutamp.algorithm import free_cublas_workspaces

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        free_cublas_workspaces()
