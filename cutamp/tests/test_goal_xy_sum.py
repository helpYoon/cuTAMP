"""Tests of goal_in_xy's fixed-order per-object sum."""


import torch

from cutamp.tests.conftest import needs_cuda

# Spheres per object and batch sizes, with a block over 128 columns for the reduction's vectorized path.
_CASES = [(counts, b) for counts in ((50, 50), (37, 50, 13), (200, 56)) for b in (64, 256)]


def _block_index(counts, b):
    """Return the sphere-to-object index expanded to ``b`` rows."""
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
        # Each sphere gets its object's upstream grad, for any upstream grad.
        xr = x.clone().requires_grad_()
        got, = torch.autograd.grad(_per_object_sum(xr, counts), xr, gy)
        assert torch.equal(got, gy.gather(1, idx)), (counts, b)
        # The sums match a float64 sequential sum on the CPU.
        ref = torch.zeros(b, k, dtype=torch.float64).scatter_add_(1, idx.cpu(), x.double().cpu())
        torch.testing.assert_close(want, ref.to(want), msg=f"{counts}, B={b}")

