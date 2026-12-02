"""goal_in_xy's fixed-order per-object sum (``cost_function._per_object_sum``), which replaced
``scatter_add_``: its CUDA atomics made goal_in_xy vary run to run."""


import pytest
import torch

from cutamp.tests.conftest import needs_cuda, sync_debug_error

pytestmark = pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype feature:UserWarning")

# (200, 56) has a block over 128 columns: the reduction's vectorized path (its split depends on row alignment).
_CASES = [(counts, b) for counts in ((50, 50), (37, 50, 13), (200, 56)) for b in (64, 256)]


def _block_index(counts, b):
    """The sphere -> object map, expanded to ``b`` rows."""
    return torch.tensor([o for o, n in enumerate(counts) for _ in range(n)], device="cuda")[None].expand(b, -1)


@needs_cuda
def test_per_object_sum_is_fixed_order():
    from cutamp.optimization.objective.cost_function import _per_object_sum
    for counts, b in _CASES:
        g = torch.Generator(device="cuda").manual_seed(b + len(counts))
        x = torch.rand(b, sum(counts), device="cuda", generator=g)
        gy = torch.rand(b, len(counts), device="cuda", generator=g)
        idx, k = _block_index(counts, b), len(counts)
        want = _per_object_sum(x, counts)
        # 1. Determinism over repeats.
        assert all(torch.equal(_per_object_sum(x, counts), want) for _ in range(200)), (counts, b)
        # 2. Bitwise grads: each sphere gets its object's upstream grad, for any upstream grad.
        xr = x.clone().requires_grad_()
        got, = torch.autograd.grad(_per_object_sum(xr, counts), xr, gy)
        assert torch.equal(got, gy.gather(1, idx)), (counts, b)
        # 3. Sync-free, forward and backward (the capture rule).
        with sync_debug_error():
            torch.autograd.grad(_per_object_sum(xr, counts), xr, gy)
        # 4. The right block sums: float32's tolerance of a float64 sequential sum on the CPU.
        ref = torch.zeros(b, k, dtype=torch.float64).scatter_add_(1, idx.cpu(), x.double().cpu())
        torch.testing.assert_close(want, ref.to(want), msg=f"{counts}, B={b}")


@needs_cuda
def test_per_object_sum_replays_like_eager():
    from cutamp.optimization.objective.cost_function import _per_object_sum
    g, side = torch.Generator(device="cuda").manual_seed(0), torch.cuda.Stream()
    for counts in ((50, 50), (200, 56)):     # the second has a block over 128 columns
        n, k = sum(counts), len(counts)
        x = torch.rand(64, n, device="cuda", generator=g).requires_grad_()
        gy = torch.rand(64, k, device="cuda", generator=g)

        def body():
            y = _per_object_sum(x, counts)
            return y, torch.autograd.grad(y, x, gy)[0]

        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side, capture_error_mode="global"):
            y_static, gx_static = body()
        for r in range(10):                  # fresh inputs each time, as Adam moves them
            with torch.no_grad():
                x.copy_(torch.rand(64, n, device="cuda", generator=g))
                gy.copy_(torch.rand(64, k, device="cuda", generator=g))
            graph.replay()
            y, gx = body()
            assert torch.equal(y_static, y) and torch.equal(gx_static, gx), (counts, r)
