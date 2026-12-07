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
    keys = score, torch.zeros(4), torch.full((4,), 5.), torch.zeros(4)  # the score, the comfort units, a rank above 0
    #                                                                       and the joint effort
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
    archive = _FeasibleArchive(p, score, score, score, effort)

    def stop(step):
        return snap.should_stop(step, 2, archive)

    for step, lower in enumerate((.9, .8, .7, .6)):          # the valid plan's joint effort alone keeps falling
        effort[0] = lower
        archive.observe(p, feasible, score, score, score, effort)
        snap.update(step, 10.)
        assert stop(step) == (step == 3)
    assert archive.keys[-1][0] == effort[0]                       # the record took each lower effort


def test_the_record_keeps_the_lower_score_then_the_lower_rank_then_the_lower_effort():
    from cutamp.optimization.loop.adam_loop import _quality
    p = _particles(0.)
    cost = {"soft": {"type": "cost", "values": {}, "score": torch.tensor([5., 5., 5., 5.]), "comfort": torch.zeros(4),
                     "rank": torch.zeros(4), "effort": torch.tensor([.3, .3, .3, .3]),
                     "max_center_distance_m": torch.zeros(4)}}
    keys = ("score", "comfort", "rank", "effort")
    assert all(a is cost["soft"][k] for a, k in zip(_quality(cost), keys, strict=True))
    archive = _FeasibleArchive(p, *_quality(cost))
    valid = torch.tensor([True, True, True, False])
    for name in p:
        p[name] += 1.0
    inf, rank, same = float("inf"), torch.tensor([1., 1., 1., 0.]), torch.zeros(4)  # the comfort units stay the same
    archive.observe(p, valid, torch.tensor([4., 5., 6., 0.]), same, rank, torch.tensor([.9, .2, .1, .0]))
    assert archive.score.tolist() == [4., 5., 6., inf]             # the record starts every particle at infinity
    archive.observe(p, valid, torch.tensor([4., 5., 7., 0.]), same, rank, torch.tensor([.5, .1, .0, .0]))
    assert archive.score.tolist() == [4., 5., 6., inf]             # a higher score never replaces a lower one
    torch.testing.assert_close(archive.keys[-1], torch.tensor([.5, .1, .1, inf]))   # all else the same, the lower effort
    archive.observe(p, valid, torch.tensor([4., 5., 6., 0.]), same, torch.tensor([2., 0., 1., 0.]), torch.ones(4))
    torch.testing.assert_close(archive.keys[-1], torch.tensor([.5, 1., .1, inf]))   # at one score, a lower rank first
    assert archive.best() == [4., 0., 1., .5]                     # the best plan on record: lowest score, then rank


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
    feasible, comfort = torch.tensor([True, True, False, False]), torch.zeros(4)  # both inside the comfort region
    archive = _FeasibleArchive(p, score, comfort, rank, effort)
    archive.observe(p, feasible, score, comfort, rank, effort)
    snap.update(0, 10.)
    assert not snap.should_stop(0, 50, archive)   # a valid plan has rank 0, but the best plan is not it
    score[1], rank[1] = 21., 1.
    archive.observe(p, feasible, score, comfort, rank, effort)
    assert not snap.should_stop(5, 50, archive)
    score[1], rank[1] = 20., 0.                    # the best plan has no unit of side lean or off centre left
    archive.observe(p, feasible, score, comfort, rank, effort)
    assert snap.should_stop(10, 50, archive)
    assert not snap.should_stop(10, 0, archive)   # patience 0 still switches the rule off


# ---- Comfort in the finish: the order balance, comfort, posture; the stop "centred and comfort stopped improving" ---

def _one_plan(score, comfort, rank):
    """A record of four particles whose first is valid, with these keys (and a joint effort), and the tensors to move."""
    p = _particles(0.)
    keys = [torch.tensor([v, 9., 9., 9.]) for v in (score, comfort, rank, .5)]
    archive, valid = _FeasibleArchive(p, *keys), torch.tensor([True, False, False, False])
    archive.observe(p, valid, *keys)
    return archive, keys, lambda: archive.observe(p, valid, *keys)


def test_a_centred_plan_with_comfort_left_does_not_end_the_loop_at_once():
    snap, (archive, _, _) = _EarlyStop(), _one_plan(20., 7., 0.)
    snap.update(0, 10.)
    assert not snap.should_stop(0, 50, archive) and not snap.centred   # rank 0, but 7 units outside the comfort region
    assert not snap.should_stop(50, 50, archive) and snap.should_stop(51, 50, archive)  # comfort stopped improving


def test_a_centred_plan_with_no_comfort_unit_left_ends_it_at_once():
    snap, (archive, _, _) = _EarlyStop(), _one_plan(20., 0., 0.)
    snap.update(0, 10.)
    assert snap.should_stop(0, 50, archive) and snap.centred


def test_a_lower_comfort_at_the_same_score_restarts_the_countdown():
    snap, (archive, (_, comfort, _, _), observe) = _EarlyStop(), _one_plan(20., 7., 3.)
    snap.update(0, 10.)
    assert not snap.should_stop(0, 50, archive)
    comfort[0] = 5.                                     # the same balance, two units more comfortable
    observe()
    assert not snap.should_stop(40, 50, archive)        # the countdown restarts at step 40
    assert not snap.should_stop(90, 50, archive) and snap.should_stop(91, 50, archive)


def test_a_plan_that_never_becomes_comfortable_ends_by_patience():
    snap, (archive, (score, comfort, rank, _), observe) = _EarlyStop(), _one_plan(20., 30., 2.)
    snap.update(0, 10.)
    for step in range(0, 60, 5):
        rank[0] = 0.                                    # centred from the first judged step on; comfort stays at 30
        observe()
        assert snap.should_stop(step, 50, archive) == (step > 50) and not snap.centred
    assert archive.best()[:3] == [20., 30., 0.]         # the plan is on record all the same: comfort is a preference


def test_a_lower_score_still_restarts_the_countdown_whatever_the_comfort():
    snap, (archive, (score, comfort, _, _), observe) = _EarlyStop(), _one_plan(20., 5., 3.)
    snap.update(0, 10.)
    assert not snap.should_stop(0, 50, archive)
    score[0], comfort[0] = 19., 9.                      # better balanced, less comfortable: balance comes first
    observe()
    assert archive.best()[:2] == [19., 9.]
    assert not snap.should_stop(40, 50, archive) and not snap.should_stop(90, 50, archive)
    assert snap.should_stop(91, 50, archive)


def test_the_archive_keeps_the_more_comfortable_state_at_equal_score():
    from cutamp.optimization.loop.adam_loop import _best_fixed_row, _quality

    cost = {"soft": {"score": torch.tensor([5., 5., 5., 4.]), "comfort": torch.tensor([3., 1., 1., 9.]),
                     "rank": torch.tensor([0., 2., 1., 0.]), "effort": torch.tensor([.1, .2, .3, .4])}}
    assert [k is cost["soft"][name] for k, name in zip(_quality(cost), ("score", "comfort", "rank", "effort"),
                                                       strict=True)] == [True] * 4
    quality = {**cost["soft"], "joint_effort": cost["soft"]["effort"]}
    every = torch.ones(4, dtype=torch.bool)
    assert _best_fixed_row(quality, every) == 3                                      # the lowest score first
    assert _best_fixed_row(quality, torch.tensor([True, True, True, False])) == 2    # then comfort, then rank
    p = {"q": torch.tensor([[1.], [2.]])}
    archive = _FeasibleArchive(p, *torch.zeros(4, 2))
    valid = torch.tensor([True, True])
    archive.observe(p, valid, torch.tensor([5., 5.]), torch.tensor([3., 3.]), torch.zeros(2), torch.zeros(2))
    p["q"] += 10
    archive.observe(p, valid, torch.tensor([5., 5.]), torch.tensor([2., 4.]), torch.ones(2), torch.zeros(2))
    assert archive.restore(p) and p["q"].flatten().tolist() == [11., 2.]  # the more comfortable state, whatever its rank


def test_valid_rows_are_tried_balance_first_then_comfort_then_posture():
    from cutamp.optimization.loop.plan_result import PlanRow

    def row(i, score, comfort, human, rank=0., effort=0.):
        return PlanRow(i, {}, 0.0, dict(score=score, comfort=comfort, human_cost=human, rank=rank, joint_effort=effort))

    rows = [row(0, 5., 0., 900.), row(1, 4., 9., 900.), row(2, 5., 0., 100.), row(3, 5., 1., 50.)]
    assert rows[0].order == (5., 0., 900., 0., 0.)
    assert [r.index for r in sorted(rows, key=lambda r: r.order)] == [1, 2, 0, 3]
