"""Unit tests for _EarlyStop (the Adam loop's early stop) and _FeasibleArchive (each particle's best valid state).

CPU-only: exercises the bookkeeping, not the optimizer.
"""
import torch

from cutamp.optimization.loop.adam_loop import _EarlyStop, _FeasibleArchive


def _particles(val: float) -> dict:
    return {"q": torch.full((4, 3), val), "pose": torch.full((4, 2), val)}


def _no_valid_plan() -> _FeasibleArchive:
    """A record that has seen no valid particle."""
    return _FeasibleArchive(_particles(0.), *torch.zeros(4, 4))


def test_before_a_valid_plan_only_a_loss_drop_restarts_the_countdown():
    snap, archive = _EarlyStop(), _no_valid_plan()
    snap.update(0, 5.0)
    # A drop below the threshold is noise: it does not reset patience.
    snap.update(10, 5.0 - 0.5 * _EarlyStop.MIN_LOSS_DELTA)
    assert snap.last_improve_step == 0
    assert snap.should_stop(51, 50, archive)
    # The best particle's loss dropping by the threshold resets the clock.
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
    # one human posture cost, the score, a rank above 0 and the joint effort
    keys = torch.zeros(4), score, torch.full((4,), 5.), torch.zeros(4)
    archive = _FeasibleArchive(p, *keys)

    def stop(step, patience=2):
        return snap.should_stop(step, patience, archive)

    archive.observe(p, feasible, *keys)                 # no valid plan yet: the count and loss clock decides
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
    human = torch.zeros(4)
    archive = _FeasibleArchive(p, human, score, score, effort)

    def stop(step):
        return snap.should_stop(step, 2, archive)

    for step, lower in enumerate((.9, .8, .7, .6)):          # the valid plan's joint effort alone keeps falling
        effort[0] = lower
        archive.observe(p, feasible, human, score, score, effort)
        snap.update(step, 10.)
        assert stop(step) == (step == 3)
    assert archive.keys[-1][0] == effort[0]                       # the record took each lower effort


def test_the_record_keeps_the_lower_human_cost_then_the_lower_score_rank_and_effort():
    from cutamp.optimization.loop.adam_loop import _quality
    p = _particles(0.)
    cost = {"soft": {"type": "cost", "values": {}, "human": torch.full((4,), 7.), "score": torch.full((4,), 5.),
                     "rank": torch.zeros(4), "effort": torch.tensor([.3, .3, .3, .3]),
                     "max_center_distance_m": torch.zeros(4)}}
    keys = ("human", "score", "rank", "effort")  # the motion stage's order of rows (PlanRow.order)
    assert all(a is cost["soft"][k] for a, k in zip(_quality(cost), keys, strict=True))
    archive = _FeasibleArchive(p, *_quality(cost))
    valid = torch.tensor([True, True, True, False])
    inf, human, rank = float("inf"), torch.full((4,), 7.), torch.tensor([1., 1., 1., 0.])
    p["q"] += 1.0
    archive.observe(p, valid, human, torch.tensor([4., 5., 6., 0.]), rank, torch.tensor([.9, .2, .1, .0]))
    assert archive.keys[1].tolist() == [4., 5., 6., inf]           # the record starts every particle at infinity
    archive.observe(p, valid, human, torch.tensor([4., 5., 7., 0.]), rank, torch.tensor([.5, .1, .0, .0]))
    assert archive.keys[1].tolist() == [4., 5., 6., inf]           # at one human cost, a higher score replaces nothing
    torch.testing.assert_close(archive.keys[-1], torch.tensor([.5, .1, .1, inf]))   # all else the same, the lower effort
    archive.observe(p, valid, human, torch.tensor([4., 5., 6., 0.]), torch.tensor([2., 0., 1., 0.]), torch.ones(4))
    torch.testing.assert_close(archive.keys[-1], torch.tensor([.5, 1., .1, inf]))   # at one score, a lower rank first
    # A valid state of a lower human posture cost replaces the one on record whatever its score; a higher one never.
    p["q"] += 1.0
    archive.observe(p, valid, torch.tensor([6., 8., 7., 0.]), torch.full((4,), 9.), rank, torch.ones(4))
    assert archive.keys[0].tolist() == [6., 7., 7., inf] and archive.keys[1].tolist() == [9., 5., 6., inf]
    p["q"] += 1.0
    assert archive.restore(p)
    assert p["q"][:, 0].tolist() == [2., 1., 1., 3.]               # the states on record; one never valid stays


def test_the_stop_reads_the_best_score_a_valid_state_has_had_whichever_state_is_on_record():
    p = _particles(0.)
    snap, valid = _EarlyStop(), torch.tensor([True, False, False, False])
    archive = _FeasibleArchive(p, *torch.zeros(4, 4))
    archive.observe(p, valid, torch.full((4,), 5.), torch.full((4,), 9.), torch.full((4,), 2.), torch.ones(4))
    assert archive.best() == [9., 2., 1.] and not snap.should_stop(0, 50, archive)
    # The same particle valid again, centred (rank 0) at a higher human posture cost: the record keeps the first
    # state, and the stop still sees that a centred plan was reached.
    p["q"] += 1.0
    archive.observe(p, valid, torch.full((4,), 8.), torch.full((4,), 4.), torch.zeros(4), torch.ones(4))
    assert archive.keys[0][0] == 5. and archive.keys[1][0] == 9.
    assert archive.best() == [4., 0., 1.] and snap.should_stop(1, 50, archive)
    assert archive.restore(p) and p["q"][0, 0] == 0.


def test_preserve_best_feasible_center_for_each_particle():
    p = {"q": torch.tensor([[1.], [2.], [3.]])}
    archive = _FeasibleArchive(p, torch.zeros(3), torch.zeros(3))
    archive.observe(p, torch.tensor([True, True, False]), torch.tensor([.1, .3, .0]), torch.tensor([8., 1., 0.]))
    p["q"] += 10
    archive.observe(p, torch.tensor([True, True, False]), torch.tensor([.2, .3, .6]), torch.tensor([0., .9, 10.]))
    p["q"] += 10
    # Every particle with a valid state on record goes back to its best one; one that was never valid stays.
    assert archive.restore(p)
    assert p["q"].flatten().tolist() == [1., 12., 23.]


def test_for_a_plan_the_loop_ends_when_the_best_plan_is_centred():
    # Particle 0 is centred but folded (rank 0, score 40); particle 1 is upright and 3 units off centre (score 23).
    p = _particles(0.)
    snap = _EarlyStop()
    score, rank, effort = torch.tensor([40., 23., 9., 9.]), torch.tensor([0., 3., 0., 0.]), torch.full((4,), .5)
    feasible = torch.tensor([True, True, False, False])
    human = torch.zeros(4)
    archive = _FeasibleArchive(p, human, score, rank, effort)
    archive.observe(p, feasible, human, score, rank, effort)
    snap.update(0, 10.)
    assert not snap.should_stop(0, 50, archive)   # a valid plan has rank 0, but the best plan is not it
    score[1], rank[1] = 21., 1.
    archive.observe(p, feasible, human, score, rank, effort)
    assert not snap.should_stop(5, 50, archive)
    score[1], rank[1] = 20., 0.                    # the best plan has no unit of side lean or off centre left
    archive.observe(p, feasible, human, score, rank, effort)
    assert snap.should_stop(10, 50, archive)
    assert not snap.should_stop(10, 0, archive)   # patience 0 still switches the rule off
