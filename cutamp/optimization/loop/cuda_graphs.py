"""Capture and guarded replay of the Adam loop's CUDA graphs."""

import weakref
from functools import lru_cache
from typing import Any, Callable, Iterable, Optional

import torch
from curobo.kinematics import Kinematics


@lru_cache(maxsize=None)
def side_stream() -> torch.cuda.Stream:
    """The process-wide stream every warm-up and capture runs on."""
    return torch.cuda.Stream()


def graph_ptrs(tensors: Iterable[Optional[torch.Tensor]], kins: Iterable[Kinematics]) -> tuple:
    """A graph's guard tuple: each tensor's address, or 0 for ``None``, then each Kinematics' batch, horizon and
    buffer addresses."""
    def ptr(t: Optional[torch.Tensor]) -> int:
        return 0 if t is None else t.data_ptr()

    out = [ptr(t) for t in tensors]
    for kin in kins:
        out += [kin._batch, kin._horizon, *map(ptr, kin._buffers.values())]
    return tuple(out)


class CapturedGraph:
    """A CUDA graph captured from ``body`` after three warm-ups, with its static ``outputs`` and an address guard."""

    def __init__(self, name: str, body: Callable[[], Any], warmup: Callable[[], None], ptrs: Callable[[], tuple]):
        side = side_stream()
        cur = torch.cuda.current_stream()
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            for _ in range(3):
                warmup()
        cur.wait_stream(side)
        self.cuda_graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(self.cuda_graph, stream=side, capture_error_mode="global"):
                self.outputs = body()
        except Exception as e:
            torch.cuda.set_stream(cur)
            raise RuntimeError(f"CUDA graph capture of {name} failed; rerun with --no_cuda_graphs") from e
        torch.cuda.synchronize()
        self.name, self.body, self.ptrs, self.captured_ptrs = name, body, ptrs, ptrs()

    def replay(self) -> None:
        """Replay the graph on the current stream, raising if a guarded address moved since the capture."""
        now = self.ptrs()
        if now != self.captured_ptrs:
            moved = [i for i, (a, b) in enumerate(zip(now, self.captured_ptrs)) if a != b]
            raise AssertionError(f"{self.name}: guard entries {moved} of {len(self.captured_ptrs)} changed "
                                 f"since capture ({len(now)} entries now)")
        self.cuda_graph.replay()

    def release(self) -> None:
        """Drop the graph, its outputs, ``body`` and ``ptrs`` so its memory pool can be freed."""
        graph = weakref.ref(self.cuda_graph)
        self.cuda_graph = self.outputs = self.body = self.ptrs = None
        assert graph() is None, f"{self.name}: its CUDAGraph outlived release()"
