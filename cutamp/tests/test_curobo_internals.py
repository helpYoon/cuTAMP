"""Unit tests for cuRobo workarounds in _curobo_internals.py."""
import torch


def test_patches_are_installed_and_the_guard_names_a_changed_function(monkeypatch):
    """``import cutamp`` installed the patches: a URDF link with no inertial weighs nothing (test_robot_com.py checks
    the values), and one ``wp.Stream`` serves every launch on a CUDA stream. The source guard rejects a cuRobo whose
    pinned functions differ from v0.9.0's, naming the function."""
    import pytest
    import warp as wp
    from curobo._src.robot.parser.parser_urdf import UrdfRobotParser

    import cutamp._curobo_internals as ci

    assert hasattr(UrdfRobotParser.get_link_parameters, "__wrapped__")
    if torch.cuda.is_available():
        wp.init()  # cuRobo initializes warp before its first launch
        stream = torch.cuda.current_stream()
        assert wp.stream_from_torch(stream) is wp.stream_from_torch(stream)
    path = "curobo._src.util.warp:get_warp_device_stream"
    monkeypatch.setitem(ci._PINNED_SOURCES, path, "0" * 12)
    with pytest.raises(RuntimeError, match="get_warp_device_stream"):
        ci._check_curobo_sources()


def test_kernel_disk_cache_reuses_a_cubin_until_an_input_changes(tmp_path, monkeypatch):
    """A second compile of the same kernel loads the stored cubin and leaves its file alone; an edited header or a
    changed flag compiles afresh under a new key. An entry whose kernel doesn't load is compiled again and replaced, a
    header edited after the process took its digest isn't stored, and an unreadable file under an include path
    compiles uncached. The loaded cubin runs."""
    import pickle

    import cuda.core
    import pytest

    import cutamp._curobo_internals as ci

    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA device.")
    device = cuda.core.Device()
    device.set_current()
    cache = tmp_path / "cache"
    monkeypatch.setattr(ci, "_KERNEL_CACHE_DIR", str(cache))
    inc = tmp_path / "inc"
    inc.mkdir()
    src = '#include "scale.cuh"\nextern "C" __global__ void scale(float* x) { x[threadIdx.x] *= SCALE; }\n'

    def compile_scale(factor, fresh_digest=True, **flags):
        (inc / "scale.cuh").write_text(f"#define SCALE {factor}f\n")
        if fresh_digest:
            ci._tree_digest.cache_clear()
        arch = "sm_%d%d" % torch.cuda.get_device_capability()
        options = cuda.core.ProgramOptions(arch=arch, include_path=[str(inc)], **flags)
        return cuda.core.Program(src, code_type="c++", options=options).compile("cubin", name_expressions=("scale",))

    def entries():
        return sorted(cache.glob("*.pkl"))

    compile_scale(2.0)
    (entry,) = entries()
    inode = entry.stat().st_ino
    mod = compile_scale(2.0)
    assert entries() == [entry] and entry.stat().st_ino == inode  # a hit rewrites nothing
    compile_scale(3.0)
    compile_scale(2.0, ftz=True)
    assert len(entries()) == 3  # the header and every flag are in the key
    entry.write_bytes(pickle.dumps((b"not a cubin", {})))  # unpickles; only loading its kernel fails
    compile_scale(2.0)
    assert len(entries()) == 3 and entry.stat().st_ino != inode  # compiled again and replaced
    compile_scale(4.0, fresh_digest=False, fma=False)  # the header changed under the process's digest of it
    assert len(entries()) == 3
    (inc / ".#scale.cuh").symlink_to(tmp_path / "gone")  # an editor's lock file: a dangling link
    compile_scale(5.0)
    assert len(entries()) == 3

    x = torch.ones(4, device="cuda")
    torch.cuda.synchronize()
    stream = device.create_stream()
    cuda.core.launch(stream, cuda.core.LaunchConfig(grid=1, block=4), mod.get_kernel("scale"), x.data_ptr())
    stream.sync()
    assert x.tolist() == [2.0] * 4


_TUNED_KERNEL = """
import torch

import cutamp  # noqa: F401
from curobo._src.util.torch_util import get_torch_jit_decorator
from torch._inductor.runtime import triton_heuristics

tunings = []
tune = triton_heuristics.CachingAutotuner.coordinate_descent_tuning


def counted(self, *args, **kwargs):
    tunings.append(self.filename)
    return tune(self, *args, **kwargs)


triton_heuristics.CachingAutotuner.coordinate_descent_tuning = counted


@get_torch_jit_decorator()
def scaled_sum(x, y):
    return x * 2.0 + y


x = torch.ones(1000, device="cuda")
scaled_sum(x, x)
torch.cuda.synchronize()
print(len(tunings))
"""


def test_a_second_process_reuses_curobos_tuned_kernels(tmp_path):
    """cuRobo compiles with coordinate-descent tuning, which inductor saves per kernel. A second process that loads the
    compiled kernel from inductor's cache uses the saved config and tunes nothing."""
    import os
    import subprocess
    import sys

    import pytest
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=str(tmp_path / "inductor"), TRITON_CACHE_DIR=str(tmp_path / "triton"))
    tunings = [int(subprocess.run([sys.executable, "-B", "-c", _TUNED_KERNEL], env=env, capture_output=True, text=True,
                                  check=True).stdout.split()[-1]) for _ in range(2)]
    assert tunings[0] > 0 and tunings[1] == 0, tunings


def test_reset_planner_skips_an_optimizer_with_no_captured_iterations():
    """An eager optimizer (no CUDA graphs) has no ``_opt_iters`` executor: reset_planner still resets the seeds and
    drops the carried iteration state, and resets the executor where one exists."""
    from types import SimpleNamespace

    import cutamp._curobo_internals as ci

    calls = []
    graph = SimpleNamespace(reset=lambda: calls.append("graph"))
    cores = [SimpleNamespace(_executors={}, _continuation_state=1, _iteration_state=2),
             SimpleNamespace(_executors={"_opt_iters": graph}, _continuation_state=1, _iteration_state=2)]
    optimizers = [SimpleNamespace(_core=core) for core in cores]
    planner = SimpleNamespace(reset_seed=lambda: calls.append("seed"),
                              trajopt_solver=SimpleNamespace(optimizer=SimpleNamespace(optimizers=optimizers)))
    ci.reset_planner(planner)
    assert calls == ["seed", "graph"]
    assert all(core._continuation_state is None and core._iteration_state is None for core in cores)
