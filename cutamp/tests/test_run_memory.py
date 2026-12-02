"""GPU memory across planning runs in one process. torch keeps a cuBLAS workspace (8.125 MiB) for each CUDA stream a
matrix multiply has run on, until the process ends, and cuRobo records each CUDA graph on a new stream from torch's
pool, so each T2 plan of blocks at 0.75 m kept 33-49 MiB more than the last (2026-12-01). A run's end frees them when
no captured graph is alive (``cutamp.algorithm.free_cublas_workspaces``).

Since the cuRobo fallback planner is kept between plans (``cutamp.motion.step_preview.run_planners``) its graphs stay
alive and nothing is freed. The workspaces then stop growing on their own: torch's pool has 32 streams, and a thread
that multiplies on one gets one workspace for it. Two threads do (the caller's, and autograd's for the backward), so
at most 2 x 32 x 8.125 = 520 MiB in a process."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from cutamp.tests.conftest import needs_cuda, needs_graspgenx

#: A choice: an eighth of one cuBLAS workspace (8.125 MiB), the unit the growth came in.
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
from cutamp.domain.t1_domain import all_t1_fluents
from cutamp.optimization.objective.judging import ConstraintChecker, CostReducer
from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol
from cutamp.tests.conftest import first_schedules
from cutamp.tests.t2_scene import t2_blocks_env

from cutamp.motion import motion_solver as ms

T1_FOLDERS = ("/t1_29dof/", "/t1_description/", "/t1_landing/")
t1_files = []


def record(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0])
        if any(folder in path for folder in T1_FOLDERS):
            t1_files.append(path)


sys.addaudithook(record)  # after the imports, which read the T1's files: every file the runs open is seen
jit_load = torch.jit.load
torch.jit.load = lambda f, *args, **kwargs: (record("open", (f,)), jit_load(f, *args, **kwargs))[1]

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
config = TAMPConfiguration(robot="t2", num_particles=16, num_opt_steps=20, curobo_plan=True,
                           enable_visualizer=False, experiment_root=sys.argv[1])
validate_tamp_config(config)
first_schedules(pytest.MonkeyPatch(), 1)
for k in range(3):
    env = t2_blocks_env()
    env.goal_state = frozenset([next(f for f in all_t1_fluents if f.name == "LeftHolding").ground("block3")])
    torch.manual_seed(1)
    plan, _, _ = run_cutamp(env, config, CostReducer(default_constraint_to_mult.copy()),
                            ConstraintChecker(default_constraint_to_tol.copy()), experiment_id=f"t2_{k}")
    assert plan is not None
    del plan, env
    gc.collect()
    torch.cuda.synchronize()
    print("ALLOCATED", torch.cuda.memory_allocated(), flush=True)
print("BUILDS", len(builds), flush=True)
assert os.path.realpath(cutamp.__file__).startswith(os.getcwd() + os.sep), cutamp.__file__
print("T1_FILES", len(t1_files), t1_files[:3], flush=True)
from torch._dynamo.eval_frame import _debug_get_cache_entry_list

from cutamp.motion import floor_wrench
from cutamp.optimization.objective.balance import ComOverAchievedStanceCost, ZmpOverAchievedStanceCost

push = next(c for c in floor_wrench.make_floor_wrench_fn.__code__.co_consts
            if getattr(c, "co_name", None) == "floor_wrench")
codes = [push, *(getattr(f, "_torchdynamo_orig_callable", f).__code__
                 for f in (ComOverAchievedStanceCost.forward, ZmpOverAchievedStanceCost.violation))]
print("COMPILED", sum(bool(_debug_get_cache_entry_list(code)) for code in codes), flush=True)
"""


@needs_cuda
@needs_graspgenx
@pytest.mark.slow
def test_three_t2_plans_in_a_fresh_process_as_the_planner_ships(tmp_path):
    """Three T2 plans of a left-hand pick of a block from the 0.75 m table (the search's first plan only, 16
    candidates), in a fresh process whose pooled streams all have their workspace,
    with trajopt's balance code compiled as outside the tests (``CUTAMP_COMPILE_BALANCE``; the rest of the suite runs
    it uncompiled). Each finds a plan; they share one cuRobo fallback planner, built by the first; the memory
    allocated after the third equals the second's, within ``TOLERANCE_BYTES``; the run opens no T1 file; and
    PyTorch's compiler holds an entry for each of the three compiled functions (cuRobo turns torch's
    ``suppress_errors`` on, so one that failed to compile would run uncompiled without a word)."""
    run = subprocess.run([sys.executable, "-B", "-c", _THREE_PLANS, str(tmp_path)], capture_output=True, text=True,
                         check=False,  # a failure's stderr goes into the assertion's message
                         cwd=Path(__file__).resolve().parents[2], env={**os.environ, "CUTAMP_COMPILE_BALANCE": "1"})
    assert run.returncode == 0, run.stderr[-3000:]
    allocated = [int(line.split()[1]) for line in run.stdout.splitlines() if line.startswith("ALLOCATED")]
    assert len(allocated) == 3 and abs(allocated[2] - allocated[1]) <= TOLERANCE_BYTES, allocated
    lines = run.stdout.splitlines()
    assert "BUILDS 1" in lines and "COMPILED 3" in lines and "T1_FILES 0 []" in lines, run.stdout[-500:]


@needs_cuda
def test_the_workspaces_stop_growing_once_the_stream_pool_has_gone_round():
    """Graphs kept alive, each captured on a new stream after a matrix multiply and its backward on it: the workspaces
    grow to at most one for each of torch's 32 pooled streams and each of the two threads (this one, and autograd's
    for the backward), 8.125 MiB each, and from the 40th capture to the 70th by nothing."""
    a, b = torch.randn(64, 3, 3, device="cuda", requires_grad=True), torch.randn(64, 3, 1, device="cuda")
    (a @ b).sum().backward()
    torch.cuda.synchronize()
    alive, allocated = [], [torch.cuda.memory_allocated()]
    for _ in range(70):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            (a @ b).sum().backward()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            out = a.detach() @ b
        alive.append((graph, out))
        torch.cuda.synchronize()
        allocated.append(torch.cuda.memory_allocated())
    assert allocated[70] - allocated[40] <= TOLERANCE_BYTES, allocated
    assert allocated[70] - allocated[0] <= 2 * 32 * 8.125 * 2**20 + TOLERANCE_BYTES, allocated


@needs_cuda
def test_the_workspaces_stay_while_a_captured_graph_lives():
    """A graph captured on a stream bakes in that stream's cuBLAS workspace: while one is alive nothing is freed, and
    it still replays right."""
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
    before = torch.cuda.memory_allocated()
    assert free_cublas_workspaces() is False
    assert torch.cuda.memory_allocated() == before
    a.copy_(torch.randn_like(a))
    graph.replay()
    torch.testing.assert_close(out, a @ b)


def test_a_failed_run_raises_its_own_error_when_the_clear_fails(monkeypatch):
    """The end-of-run clear runs in a ``finally`` and synchronises the GPU, which raises after a sticky CUDA error: a
    run that raised surfaces its own error, and a run that returned surfaces the clear's."""
    from types import SimpleNamespace

    import cutamp.algorithm as alg

    def sticky():
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    def failed_run(*args, **kwargs):
        raise ValueError("the run's own")

    monkeypatch.setattr(alg, "free_cublas_workspaces", sticky)
    monkeypatch.setattr(alg, "_run_step_planner", failed_run)
    config = SimpleNamespace(curobo_plan=False)
    with pytest.raises(ValueError, match="the run's own"):
        alg.run_cutamp(None, config, None, None, experiment_id="x")
    monkeypatch.setattr(alg, "_run_step_planner", lambda *args, **kwargs: "plan")
    with pytest.raises(RuntimeError, match="illegal memory access"):
        alg.run_cutamp(None, config, None, None, experiment_id="x")


@needs_cuda
def test_the_graph_scan_warns_nothing():
    """The scan for a live graph reads each object's type: an ``isinstance`` reads ``__class__``, which on
    ``torch.distributed.reduce_op`` raises a FutureWarning at every run's end."""
    import warnings

    import torch.distributed  # noqa: F401  (puts reduce_op on the heap)

    from cutamp.algorithm import free_cublas_workspaces

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        free_cublas_workspaces()
