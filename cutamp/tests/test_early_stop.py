"""Tests of the Adam loop's early stop and of its record of each particle's best valid state."""
import pytest
import torch

from cutamp.optimization.loop.adam_loop import _EarlyStop, _FeasibleArchive


def _particles(val: float) -> dict:
    return {"q": torch.full((4, 3), val), "pose": torch.full((4, 2), val)}


def _no_valid_plan() -> _FeasibleArchive:
    """A record that has seen no valid particle."""
    return _FeasibleArchive(_particles(0.), *torch.zeros(5, 4))


def test_before_a_valid_plan_only_a_loss_drop_restarts_the_countdown():
    snap, archive = _EarlyStop(), _no_valid_plan()
    snap.update(0, 5.0)
    # a drop below the threshold does not reset the countdown
    snap.update(10, 5.0 - 0.5 * _EarlyStop.MIN_LOSS_DELTA)
    assert snap.last_improve_step == 0
    assert snap.should_stop(51, 50, archive)
    # a drop by the threshold resets it
    snap.update(60, 5.0 - 2 * _EarlyStop.MIN_LOSS_DELTA)
    assert snap.last_improve_step == 60
    assert not snap.should_stop(100, 50, archive)


def test_patience_zero_disables_early_stop():
    snap = _EarlyStop()
    snap.update(0, 5.0)
    assert not snap.should_stop(10_000, 0, _no_valid_plan())


def test_for_a_plan_only_a_better_plan_restarts_the_countdown():
    p = _particles(0.)
    snap = _EarlyStop()
    feasible = torch.tensor([False, False, False, False])
    score = torch.tensor([9., 3., 2., 1.])
    # no plan met, the score, one likeness cost, a rank above 0 and the joint effort
    keys = torch.ones(4), score, torch.zeros(4), torch.full((4,), 5.), torch.zeros(4)
    archive = _FeasibleArchive(p, *keys)

    def stop(step, patience=2):
        return snap.should_stop(step, patience, archive)

    archive.observe(p, feasible, *keys)                 # with no valid plan yet, the loss clock decides
    snap.update(0, 10.)
    assert not stop(2) and stop(3)
    feasible[0] = True                                  # the first valid plan starts the clock at its own step
    archive.observe(p, feasible, *keys)
    snap.update(4, 10.)
    assert not stop(4)
    snap.update(5, 10. - 2 * _EarlyStop.MIN_LOSS_DELTA)
    assert snap.last_improve_step == 5                  # more valid particles and a loss drop no longer restart it
    assert not stop(6) and stop(7)
    score[0] = 5.                                       # a valid plan of a lower score does, from its step
    archive.observe(p, feasible, *keys)
    assert not stop(8) and not stop(10) and stop(11)
    score[1] = 0.                                       # an invalid row getting better does not
    archive.observe(p, feasible, *keys)
    assert stop(12) and not stop(12, patience=0)


def test_for_a_plan_a_lower_effort_alone_does_not_restart_the_countdown():
    p = _particles(0.)
    snap = _EarlyStop()
    feasible = torch.tensor([True, False, False, False])
    score, effort = torch.tensor([3., 0., 0., 0.]), torch.tensor([.9, 0., 0., 0.])
    missed, human = torch.ones(4), torch.zeros(4)
    archive = _FeasibleArchive(p, missed, score, human, score, effort)

    def stop(step):
        return snap.should_stop(step, 2, archive)

    for step, lower in enumerate((.9, .8, .7, .6)):          # the valid plan's joint effort alone keeps falling
        effort[0] = lower
        archive.observe(p, feasible, missed, score, human, score, effort)
        snap.update(step, 10.)
        assert stop(step) == (step == 3)
    assert archive.keys[-1][0] == effort[0]                       # the record took each lower effort


def test_the_record_keeps_a_met_state_then_the_lower_score_likeness_rank_and_effort():
    from cutamp.optimization.loop.adam_loop import _quality
    p = _particles(0.)
    cost = {"soft": {"type": "cost", "values": {}, "missed": torch.ones(4), "score": torch.full((4,), 5.),
                     "human": torch.full((4,), 7.), "rank": torch.zeros(4), "effort": torch.full((4,), .3)}}
    keys = ("missed", "score", "human", "rank", "effort")  # the motion stage's row order
    assert all(a is cost["soft"][k] for a, k in zip(_quality(cost), keys, strict=True))
    archive = _FeasibleArchive(p, *_quality(cost))
    valid, inf = torch.tensor([True, True, True, False]), float("inf")

    def see(missed, score, human, rank, effort, valid=valid):
        p["q"] += 1.0
        archive.observe(p, valid, *(torch.tensor(key) for key in (missed, score, human, rank, effort)))

    see([1., 1., 1., 0.], [4., 5., 6., 0.], [7., 7., 7., 0.], [1., 1., 1., 0.], [.9, .2, .1, .0])       # q = 1
    assert archive.keys[1].tolist() == [4., 5., 6., inf]           # the record starts every particle at infinity
    # None met: at one score the lower likeness, then the lower effort; a higher score replaces nothing.
    see([1., 1., 1., 0.], [4., 5., 7., 0.], [7., 6., 7., 0.], [1., 1., 1., 0.], [.5, .9, .0, .0])       # q = 2
    assert archive.keys[1].tolist() == [4., 5., 6., inf] and archive.keys[2].tolist() == [7., 6., 7., inf]
    torch.testing.assert_close(archive.keys[-1], torch.tensor([.5, .9, .1, inf]))
    # A met state replaces the record whatever its score; at one score and likeness, a lower rank does.
    see([0., 1., 1., 0.], [9., 5., 6., 0.], [7., 6., 7., 0.], [0., 0., 1., 0.], [1., 1., 1., 0.])       # q = 3
    assert archive.keys[0].tolist() == [0., 1., 1., inf] and archive.keys[1].tolist() == [9., 5., 6., inf]
    assert archive.keys[3].tolist() == [0., 0., 1., inf]
    # A state that is not met never replaces a met one, however low its score; an invalid particle is not kept.
    see([1., 0., 0., 0.], [1., 50., 0., 0.], [0., 6., 0., 0.], [0., 0., 0., 0.], [0., 1., 0., 0.],      # q = 4
        valid=torch.tensor([True, True, False, False]))
    assert archive.keys[0].tolist() == [0., 0., 1., inf] and archive.keys[1].tolist() == [9., 50., 6., inf]
    # Among met states, the lower score.
    see([0., 0., 1., 0.], [8., 60., 9., 0.], [7., 6., 7., 0.], [0., 0., 1., 0.], [1., 1., 1., 0.])      # q = 5
    assert archive.keys[1].tolist() == [8., 50., 6., inf]
    p["q"] += 1.0
    assert archive.restore(p)
    assert p["q"][:, 0].tolist() == [5., 4., 1., 6.]               # the states on record, the never-valid one unchanged


def test_the_stop_fires_at_once_on_a_met_record_and_on_nothing_else():
    # particle 0 is valid and low in score but not met; particle 1 becomes met at a higher score
    p = _particles(0.)
    snap, valid = _EarlyStop(), torch.tensor([True, True, False, False])
    missed, score = torch.ones(4), torch.tensor([3., 60., 0., 0.])
    rest = torch.zeros(4), torch.zeros(4), torch.zeros(4)   # the likeness cost, the rank and the joint effort
    archive = _FeasibleArchive(p, missed, score, *rest)
    archive.observe(p, valid, missed, score, *rest)
    snap.update(0, 10.)
    assert archive.best()[:2] == [1., 3.] and not snap.should_stop(0, 50, archive) and not snap.met
    missed[1], score[1] = 0., 40.
    missed[2] = 0.                                   # a particle that is not valid does not count
    archive.observe(p, valid, missed, score, *rest)
    assert archive.best()[:2] == [0., 40.]           # the met record comes first, whatever its score
    assert snap.should_stop(5, 50, archive) and snap.met
    assert not snap.should_stop(5, 0, archive)       # patience 0 still switches the rule off


def test_the_record_refuses_another_number_of_keys_than_it_was_made_with():
    p = _particles(0.)
    archive = _FeasibleArchive(p, *torch.zeros(4, 4))
    with pytest.raises(ValueError):
        archive.observe(p, torch.ones(4, dtype=torch.bool), *torch.zeros(5, 4))


def test_preserve_best_feasible_center_for_each_particle():
    p = {"q": torch.tensor([[1.], [2.], [3.]])}
    archive = _FeasibleArchive(p, torch.zeros(3), torch.zeros(3))
    archive.observe(p, torch.tensor([True, True, False]), torch.tensor([.1, .3, .0]), torch.tensor([8., 1., 0.]))
    p["q"] += 10
    archive.observe(p, torch.tensor([True, True, False]), torch.tensor([.2, .3, .6]), torch.tensor([0., .9, 10.]))
    p["q"] += 10
    # each particle with a valid state on record goes back to its best one, and a never-valid one stays
    assert archive.restore(p)
    assert p["q"].flatten().tolist() == [1., 12., 23.]
