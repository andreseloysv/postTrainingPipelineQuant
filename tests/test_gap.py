"""Reality costs more than the replay says, and real orders show how much."""

from dataclasses import replace

import numpy as np
import pytest

from reflexive.config import RL, Config, Eval, Market
from reflexive.env.harness import Episode, Order
from reflexive.env.tasks import ArenaForge
from reflexive.evals.evaluate import grade
from reflexive.market.arena import MarketParams
from reflexive.market.execution import Costs, pnl
from reflexive.pipeline import Pipeline
from reflexive.rl.gap import Gap, replay
from reflexive.rl.orders import BOARD, order_list, placed
from reflexive.rl.rollout import judge
from reflexive.rl.warmup import call_text
from reflexive.store import Store

REAL = Config(market=Market(futures=16, impact=0.3, fill_noise=0.2), rl=RL(learn_from="orders", learn_gap=True))


@pytest.fixture(scope="module")
def forge():
    return ArenaForge(REAL, MarketParams())


def test_a_large_trade_costs_more_per_unit_than_a_small_one():
    costs, sigma = Costs(fee_bps=0, slip_vol=0.1, impact=0.3), np.array([0.01])
    small, large = (-pnl(np.array([[size, 0.0]]), np.zeros((1, 2)), sigma, costs).sum() for size in (0.25, 1.0))
    assert small == pytest.approx(2 * (0.25 * 0.1 + 0.3 * 0.25**1.5)), "in and out again"
    assert large == pytest.approx(2 * (0.1 + 0.3))
    without = -pnl(np.array([[1.0, 0.0]]), np.zeros((1, 2)), sigma, costs.replayed()).sum()
    assert without == pytest.approx(2 * 0.1), "a replay never saw the order"


def test_training_windows_are_replayed_and_exams_are_traded_for_real(forge):
    train, exam = forge.train(1, 4), forge.held_out(4)
    assert {task.costs.impact for task in train} == {0.0}
    assert {task.costs.impact for task in exam} == {0.3}
    cheap = replace(exam[0], costs=exam[0].costs.replayed())
    assert exam[0].backtest(1, 24) == cheap.backtest(1, 24), "a backtest is a replay, also in an exam"


def test_a_list_of_any_length_is_graded_like_single_orders(forge):
    """All sizes of a rule come from the same few sums, with and without costs that grow faster than the size."""
    listed = order_list(0.01)
    assert len(listed) == 1201 and listed.prior.sum() == pytest.approx(1)
    for tasks in (forge.train(3, 3), forge.held_out(3)):
        rewards = grade(tasks, listed.orders, REAL).rewards
        for k in (0, 36, 99, 555, 812, 1199, 1200):
            order = listed.orders[k]
            for i, task in enumerate(tasks):
                episode = Episode(task, 0, 1)
                episode.receive(call_text("order", order.strategy, order.lookback, order.size, True), None, None)
                assert judge(episode, REAL).reward == pytest.approx(rewards[k, i])


def test_a_few_real_orders_show_what_the_replay_misses(forge):
    rng, listed, gap = np.random.default_rng(0), order_list(0.05), Gap()
    sample = forge.train(99, 200)
    shown, real = grade(sample, BOARD.orders, REAL), grade(sample, BOARD.orders, REAL, forge.costs)
    missing = (shown.rewards - real.rewards).mean(axis=1)
    assert not gap.missing(BOARD.orders, shown.trades).any(), "it starts out believing the replay"
    errors = []
    for step in range(20):
        tasks = forge.train(step, 18)
        orders = [listed.orders[k] for k in rng.choice(len(listed), 18, p=listed.prior)]
        gap.learn(tasks, orders, forge.place(tasks, orders, rng))
        errors.append(np.abs(gap.missing(BOARD.orders, shown.trades).mean(axis=1) - missing).mean() / missing.mean())
    assert gap.placed == 360
    assert errors[0] < 0.5 and errors[-1] < 0.15
    assert gap.missing(BOARD.orders, shown.trades)[-1].tolist() == [0.0] * 200, "staying out costs nothing"


def test_luck_of_the_market_does_not_count_as_a_gap(forge):
    """The order and its replay go through the same prices. Without costs that the replay misses nothing is left."""
    same = ArenaForge(replace(REAL, market=Market(futures=1)), MarketParams())
    tasks, orders = same.train(1, 40), [BOARD.orders[k] for k in range(40)]
    earned = same.place(tasks, orders, np.random.default_rng(0))
    assert earned.std() > 0.5, "the results themselves are mostly luck"
    np.testing.assert_allclose(earned, [replay(task, order)[1] for task, order in zip(tasks, orders, strict=True)])
    promised = Gap().learn(tasks, orders, earned)
    np.testing.assert_allclose(promised, earned)


def test_the_page_gets_a_long_list_in_the_form_of_the_short_one():
    listed = order_list(0.01)
    rewards = np.array([order.size - abs(order.lookback - 24) if order.strategy == 1 else -99.0 for order in listed.orders])
    board = listed.on_board(rewards, listed.prior)
    best = BOARD.orders[int(np.argmax(board[0]))]
    assert (best.strategy, best.lookback, best.size) == (1, 24, 1.0)
    assert board[1] == pytest.approx(BOARD.prior)
    same = BOARD.on_board(np.arange(49.0), BOARD.prior)
    assert same[0].tolist() == list(range(49)) and same[1] == pytest.approx(BOARD.prior)


def test_an_exam_writes_the_likeliest_word_at_a_time_not_the_likeliest_order():
    # two first words, the second one leads to the likeliest order but is less likely itself
    routes = [[(0, 0), (1, 0)], [(0, 0), (1, 1)], [(0, 1)]]
    assert placed(routes, np.array([0.31, 0.29, 0.4])) == 0
    assert placed(routes, np.array([0.2, 0.2, 0.6])) == 2


def test_the_loop_places_one_real_order_per_window_and_corrects_the_replay(tmp_path):
    rl = RL(learn_from="orders", lr=0.04, tasks=16, kl_weight=0.25, cover=0.75, relative=True, size_step=0.05, learn_gap=True, average=0.9)
    config = Config(seed=1, steps=20, market=Market(futures=16, impact=0.3, fill_noise=0.2), rl=rl, eval=Eval(every=10, tasks=64, futures=4))
    store = Store(tmp_path / "test.db")
    pipeline = Pipeline(config, store, tmp_path)
    pipeline._prepare()
    before = pipeline._aim().charge
    assert pipeline._loop()
    events = store.events(pipeline.run_id)
    started = next(event for event in events if event["type"] == "started")
    assert len(started["orders"]) == 49 and started["graded"] == 241
    fills = [event for event in events if event["type"] == "fills"]
    assert [event["placed"] for event in fills] == [16 * step for step in range(1, 21)]
    learned, missing = (np.array(fills[-1][key]) for key in ("learned", "missing"))
    assert missing.shape == (3, 4) and np.abs(learned - missing).mean() < 0.15 * missing.mean()
    windows = [event for event in events if event["type"] == "orders"][-1]["windows"]
    for window in windows:
        assert len(window["rewards"]) == len(window["policy"]) == 49
        assert window["best"]["reward"] == pytest.approx(max(window["rewards"]))
        assert window["own"]["reward"] <= window["best"]["reward"]
    assert pipeline._aim().charge < before, "the best order earns less than the replay said, so being decided costs less"
    corrected = pipeline._corrected(pipeline._sample)
    assert corrected[-1].tolist() == [0.0] * 320 and corrected[:-1].mean() < pipeline._sample.rewards[:-1].mean()


@pytest.mark.parametrize(
    ("market", "rl", "says"),
    [
        ({}, {"learn_gap": True}, "learn_from = orders"),
        ({"source": "real", "impact": 0.1}, {}, "need the arena"),
        ({"source": "real"}, {"learn_from": "orders", "learn_gap": True}, "need the arena"),
        ({}, {"size_step": 0.3}, "size_step"),
        ({}, {"size_step": 0.0}, "size_step"),
    ],
)
def test_settings_for_real_orders_are_checked(market, rl, says):
    with pytest.raises(ValueError, match=says):
        Config(market=Market(**market), rl=RL(**rl))
