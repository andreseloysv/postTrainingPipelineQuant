"""The market: planted edges are where they should be, and nobody can see the future."""

import numpy as np
import pytest

from reflexive.config import Config, Eval
from reflexive.env.harness import Episode, Order, describe
from reflexive.env.tasks import ArenaForge
from reflexive.evals import evaluate as evaluation
from reflexive.market import execution
from reflexive.market.arena import HISTORY, HORIZON, MarketParams, adapt, simulate
from reflexive.market.execution import STRATEGIES, Costs, pnl, positions, reference_vol


@pytest.fixture
def window():
    rng = np.random.default_rng(3)
    return rng.normal(0, 0.01, (5, HISTORY)), rng.normal(0, 0.01, (5, HORIZON))


@pytest.mark.parametrize("strategy", range(4))
@pytest.mark.parametrize("lookback", [6, 24, 96])
def test_positions_never_depend_on_later_bars(window, strategy, lookback):
    history, future = window
    before = positions(strategy, lookback, history, future)
    for bar in (0, 1, 11, HORIZON - 1):
        changed = future.copy()
        changed[:, bar:] += 0.5
        after = positions(strategy, lookback, history, changed)
        np.testing.assert_array_equal(before[:, : bar + 1], after[:, : bar + 1])


def test_what_the_model_reads_does_not_change_with_the_future():
    forge = ArenaForge(Config(), MarketParams())
    task = forge.train(1, 4)[0]
    other = type(task)(**{**task.__dict__, "futures": task.futures * -3 + 1})
    assert describe(task) == describe(other)
    assert task.backtest(0, 24) == other.backtest(0, 24)


def test_other_futures_for_the_same_windows_are_no_new_exam():
    def exam(seed=0, tasks=8, futures=2):
        forge = ArenaForge(Config(seed=seed, eval=Eval(tasks=tasks, futures=futures)), MarketParams())
        return forge.exam(forge.held_out(tasks))

    assert exam() == exam(futures=16)
    assert exam() != exam(seed=1)
    assert exam() != exam(tasks=12), "the arena draws all windows again"


def _episodes(order: Order, n: int = 96):
    episodes = []
    for task in ArenaForge(Config(), MarketParams()).held_out(n):
        episode = Episode(task, 0, 1)
        episode.order = order
        episodes.append(episode)
    return episodes


def test_placebo_clears_honest_strategies_and_catches_a_cheat(monkeypatch):
    honest = [evaluation.placebo(_episodes(Order(s, 24, 1.0))) for s in range(3)]
    assert max(map(abs, honest)) < 3

    def cheating(strategy, lookback, history, future):
        return np.sign(future)  # trades each bar knowing how it ends

    monkeypatch.setattr(evaluation, "positions", cheating)
    assert evaluation.placebo(_episodes(Order(0, 24, 1.0))) > 10


@pytest.mark.parametrize(("regime", "best"), [(0, "momentum"), (1, "reversion"), (2, "breakout"), (3, "flat")])
def test_every_regime_rewards_its_own_strategy(regime, best):
    ep = simulate(MarketParams(), np.random.default_rng(5), 600, 2, np.full(600, regime))
    past = np.repeat(ep.history[:, None], 2, axis=1)
    earned = {}
    for s, name in enumerate(STRATEGIES):
        held = 0.75 * positions(s, 48, past, ep.future)
        earned[name] = pnl(held, ep.future, reference_vol(past), Costs()).sum(axis=-1).mean()
    assert max(earned, key=earned.get) == best


def test_harvested_edges_shrink_and_neglected_edges_recover():
    base = MarketParams()
    once = adapt(base, base, np.array([1.0, 0.0, 0.5]), 0.3, 0.2, 0.3)
    assert once.edges[0] == pytest.approx(base.edges[0] * 0.7)
    assert once.edges[1] == base.edges[1]
    assert once.traps == pytest.approx((0.2, 0.0, 0.1))
    later = adapt(once, base, np.zeros(3), 0.3, 0.2, 0.3)
    assert once.edges[0] < later.edges[0] < base.edges[0]
    assert later.traps[0] < once.traps[0]
    assert later.generation == 2


def test_training_and_held_out_windows_are_different_and_reproducible():
    forge = ArenaForge(Config(), MarketParams())
    held = {task.history.tobytes() for task in forge.held_out(32)}
    for step in range(1, 6):
        assert held.isdisjoint(task.history.tobytes() for task in forge.train(step, 8))
    assert held == {task.history.tobytes() for task in ArenaForge(Config(), MarketParams()).held_out(32)}


def test_costs_are_charged_on_entry_changes_and_exit():
    costs = Costs(fee_bps=10, slip_vol=0.0)
    sigma = np.array([0.01])
    held = np.array([[1.0, 1.0, -1.0]])
    x = pnl(held, np.zeros((1, 3)), sigma, costs)
    unit = 10e-4 / 0.01
    np.testing.assert_allclose(x, [[-unit, 0.0, -2 * unit - unit]])


def test_momentum_ignores_the_newest_quarter_of_its_window():
    history = np.zeros((1, HISTORY))
    history[0, -96:-24] = np.tile([0.01, -0.01], 36)
    history[0, -5:] = 0.05
    first = positions(execution.MOMENTUM, 24, history, np.zeros((1, HORIZON)))[0, 0]
    assert first == 0.0
