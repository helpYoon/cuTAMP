"""The step region: the step commands the step model accepts from standing, which a drawn step must lie inside."""

import dataclasses

import numpy as np
import pytest
import torch

from cutamp.robots.t2 import load_t2
from cutamp.sampling import steps
from cutamp.stepping import step_region
from cutamp.stepping.step_region import StepRegion, StepRegionMismatch, inside, load_step_region

F64 = torch.float64
AXES = (np.linspace(-0.2, 0.2, 5), np.linspace(0.1, 0.5, 5), np.linspace(-0.2, 0.2, 5))


def region(left, right):
    return StepRegion(np.stack([left, right]), *AXES)


def test_a_command_is_inside_only_when_its_eight_cells_are_accepted_for_its_foot():
    left = np.zeros((5, 5, 5), dtype=bool)
    left[0:4, 1:4, 1:4] = True  # longer along x than along yaw, so swapped axes show
    r = region(left, np.zeros_like(left))
    c = torch.tensor([[0.0, 0.3, 0.0],     # the accepted block's middle
                      [0.05, 0.25, 0.05],  # between accepted cells
                      [0.15, 0.3, 0.0],    # between an accepted cell and a rejected one
                      [0.3, 0.3, 0.0],     # off the grid
                      [-0.15, 0.3, 0.0],   # in the block's first x layer
                      [0.0, 0.3, -0.15]],  # the same distance along yaw, where the block has no such layer
                     dtype=F64)
    assert inside(r, 0, c).tolist() == [True, True, False, False, True, False]
    assert inside(r, 1, c).tolist() == [False] * 6


def test_a_file_built_from_other_files_is_refused(tmp_path):
    model = load_t2()
    path = tmp_path / "step_region.npz"
    np.savez(path, accepted=np.ones((2, 5, 5, 5), dtype=bool), xs=AXES[0], ys=AXES[1], ps=AXES[2],
             fingerprint=np.array("not the tree's"))
    other = dataclasses.replace(model, step=dataclasses.replace(model.step, step_region=path))
    with pytest.raises(StepRegionMismatch, match="builders.step_set.step_region"):
        load_step_region(other)


def test_a_legal_step_must_lie_inside_the_region(monkeypatch):
    model = load_t2()
    home = torch.tensor([[[0.0, 0.10, 0.0], [0.0, -0.10, 0.0]]], dtype=F64)
    c = torch.tensor([[0.10, 0.22, 0.0]], dtype=F64)
    whole = load_step_region(model)
    for accepted, expected in ((np.ones_like(whole.accepted), True), (np.zeros_like(whole.accepted), False)):
        monkeypatch.setattr(steps, "load_step_region", lambda m, a=accepted: whole._replace(accepted=a))
        for side in (0, 1):
            assert steps._legal_step(home, side, c, model)[0].item() is expected


def test_the_t2s_region_is_the_trees_and_holds_a_short_forward_step_for_each_foot():
    model = load_t2()
    r = load_step_region(model)  # raises if it was built from other files
    f = model.step
    assert r.accepted.shape == (2, len(r.xs), len(r.ys), len(r.ps))
    assert r.xs[0] >= -f.x_max - 1e-9 and r.xs[-1] <= f.x_max + 1e-9
    short = torch.tensor([[0.10, 0.22, 0.0]], dtype=F64)
    assert inside(r, 0, short).item() and inside(r, 1, short).item()
    share = r.accepted.reshape(2, -1).mean(1)
    print(f"T2 step region: accepted share of the grid inside the step range, left {share[0]:.2f}, right {share[1]:.2f}")
    assert (share > 0.2).all() and (share < 1.0).all()
    assert step_region.step_region_fingerprint(model) == str(np.load(f.step_region)["fingerprint"])


def test_a_file_built_with_other_step_facts_is_refused():
    model = load_t2()
    lo, hi = model.step.travel
    other = dataclasses.replace(model, step=dataclasses.replace(model.step, travel=(lo + 0.01, hi)))
    with pytest.raises(StepRegionMismatch, match="builders.step_set.step_region"):
        load_step_region(other)


def test_a_foot_may_close_beside_the_other_after_a_forward_step():
    """From standing that command is too short to be a step, so the step model was never asked: the region must not
    forbid it from a stance where it is a step."""
    model = load_t2()
    home = torch.tensor([[[0.0, 0.10, 0.0], [0.0, -0.10, 0.0]]], dtype=F64)
    for side in (0, 1):
        ok, landed = steps._legal_step(home, side, torch.tensor([[0.15, 0.20, 0.0]], dtype=F64), model)
        assert ok.item()
        assert steps._legal_step(landed, 1 - side, torch.tensor([[0.0, 0.20, 0.0]], dtype=F64), model)[0].item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_legal_step_test_runs_on_the_device_of_its_draws():
    model = load_t2()
    c, _ = steps.step_draws(0, 0, model.step)
    home = torch.tensor([[[0.0, 0.10, 0.0], [0.0, -0.10, 0.0]]], dtype=F64).expand(len(c), -1, -1)
    for side in (0, 1):
        ok, landed = steps._legal_step(home, side, c, model)
        assert 0 < ok.sum() < len(c)
        there, there_landed = steps._legal_step(home.cuda(), side, c.cuda(), model)
        assert there.is_cuda and there_landed.is_cuda
        assert (there.cpu() == ok).all()
        torch.testing.assert_close(there_landed.cpu(), landed, rtol=0, atol=1e-12)
