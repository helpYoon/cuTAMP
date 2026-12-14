"""Physical sole hull distances."""

import math

import pytest
import torch

from cutamp.tests.conftest import physical_support_margin


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def test_margin_is_inclusive_at_five_centimeters():
    soles = tensor([[-.1, .1, 0], [-.1, -.1, 0]]).expand(4, 2, 3)
    com = tensor([[-.049, 0], [-.05, 0], [-.051, 0], [.03, .17]])
    margin = physical_support_margin(com, soles, (.2, .1))
    torch.testing.assert_close(margin, tensor([.049, .05, .051, -.03]))
    assert (margin >= .05).tolist() == [False, True, True, False]


def test_rotated_staggered_stances_keep_their_own_diagonal_edge_across_batch_dimensions():
    # Two square soles along x = y, whose lower-right bridge runs along x - y = 0.2.
    soles = tensor([[0., 0., 0.], [.2, .2, 0.]])
    com = tensor([.16, .04])
    margin = (.2 - (.16 - .04)) / math.sqrt(2)
    angle = .73
    c, s = math.cos(angle), math.sin(angle)
    rotation = tensor([[c, -s], [s, c]])
    translation = tensor([-.4, .7])
    moved_soles = torch.cat((soles[:, :2] @ rotation.T + translation, soles[:, 2:] + angle), dim=1)
    batch = torch.stack([soles, moved_soles]).reshape(1, 2, 2, 3)
    queries = torch.stack([com, com @ rotation.T + translation]).reshape(1, 2, 2)
    torch.testing.assert_close(physical_support_margin(queries, batch, (.2, .2)), tensor([[margin, margin]]))


def test_near_edge_shortfall_gradient_follows_com_and_separately_rotated_soles():
    soles = tensor([[.14, .10, .20], [-.03, -.10, -.31]]).requires_grad_(True)
    com = tensor([.14, -.008]).requires_grad_(True)
    com_direction = tensor([-.15, .2])
    sole_direction = tensor([[.3, -.4, .25], [-.5, .1, -.82]])

    def shortfall(c, feet):
        return (.05 - physical_support_margin(c, feet, (.22, .10))).clamp_min(0)

    value = shortfall(com, soles)
    assert value > 0
    dcom, dsoles = torch.autograd.grad(value, (com, soles))
    assert dsoles[:, :2].abs().sum() > 0 and dsoles[:, 2].abs().sum() > 0
    delta = 1e-6
    for dc, df in [(com_direction, torch.zeros_like(soles)), (torch.zeros_like(com), sole_direction)]:
        expected = (shortfall(com + delta * dc, soles + delta * df)
                    - shortfall(com - delta * dc, soles - delta * df)) / (2 * delta)
        torch.testing.assert_close((dcom * dc).sum() + (dsoles * df).sum(), expected, atol=1e-8, rtol=1e-7)


def test_coincident_soles_and_invalid_rows():
    soles = tensor([[[0., 0., 0.], [0., 0., 0.]], [[0., 0., 0.], [0., float("nan"), 0.]]])
    margin = physical_support_margin(tensor([[0., 0.], [0., 0.]]), soles, (.22, .10))
    assert margin[0].item() == pytest.approx(.05)
    assert not (margin[1] >= 0)

