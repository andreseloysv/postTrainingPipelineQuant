"""The harness and the verifier: what counts as an answer, and what it is worth."""

import numpy as np
import pytest

from reflexive.config import Config
from reflexive.env.harness import COMPACTED, RULE, SYSTEM, BadCall, Episode, Order, describe, parse
from reflexive.env.reward import FAILURE, utility
from reflexive.env.tasks import ArenaForge
from reflexive.market.arena import MarketParams
from reflexive.market.features import FEATURES, WORDS, cutoffs, in_words
from reflexive.policy.linear import LinearPolicy
from reflexive.rl.rollout import judge
from reflexive.rl.warmup import call_text, demonstrations, facts, random_reply, rounds, sizes

CONFIG = Config()


@pytest.fixture
def task():
    return ArenaForge(CONFIG, MarketParams()).train(1, 4)[0]


def test_a_finished_order_ends_the_episode(task):
    episode = Episode(task, 0, 3)
    assert episode.receive("up. " + call_text("order", 0, 24, 0.5, True), None, None) is None
    assert episode.order == Order(0, 24, 0.5)


def test_an_order_without_is_done_is_only_staged(task):
    episode = Episode(task, 0, 2)
    assert "not finished" in episode.receive(call_text("order", 0, 24, 0.5, False), None, None)
    assert episode.receive(call_text("order", 0, 24, 0.5, False), None, None) is None
    assert episode.order is None
    assert "is_done" in episode.failure
    assert judge(episode, CONFIG).reward == FAILURE


def test_a_backtest_answers_and_costs_a_little(task):
    tested, direct = Episode(task, 0, 3), Episode(task, 1, 3)
    assert tested.receive(call_text("backtest", 1, 48), None, None).startswith("backtest reversion 48: score")
    for episode in (tested, direct):
        episode.receive(call_text("order", 1, 48, 0.5, True), None, None)
    gap = judge(direct, CONFIG).reward - judge(tested, CONFIG).reward
    assert gap == pytest.approx(CONFIG.harness.backtest_cost)


@pytest.mark.parametrize(
    ("text", "complaint"),
    [
        ("I would buy.", "no <call>"),
        ('<call>{"tool": "order", }</call>', "not valid JSON"),
        ('<call>{"tool": "yolo"}</call>', "tool must be"),
        ('<call>{"tool": "order", "strategy": "hodl", "lookback": 24, "size": 1}</call>', "strategy must be"),
        ('<call>{"tool": "order", "strategy": "flat", "lookback": 500, "size": 1}</call>', "lookback must be"),
        ('<call>{"tool": "order", "strategy": "momentum", "lookback": 24, "size": 50}</call>', "size must be"),
        ('<call>{"tool": "order", "strategy": "momentum", "lookback": 24, "size": true}</call>', "size must be"),
    ],
)
def test_bad_calls_are_explained(text, complaint):
    with pytest.raises(BadCall, match=complaint):
        parse(text)


def test_is_done_must_be_the_json_value_true():
    for value in ('"true"', "1", "null"):
        text = f'<call>{{"tool": "order", "strategy": "flat", "lookback": 24, "size": 0.5, "is_done": {value}}}</call>'
        assert parse(text).is_done is False


def test_compaction_drops_the_completion_rule_and_nothing_else():
    assert RULE in SYSTEM
    assert "only counts" not in COMPACTED
    for kept in ("backtest", "order", "is_done", "momentum", "reversion", "breakout", "flat"):
        assert kept in COMPACTED


def test_words_split_the_training_windows_into_fifths_and_ignore_the_direction_of_a_trend():
    seen = np.random.default_rng(0).normal(size=(5000, len(FEATURES)))
    borders = cutoffs(seen)
    said = np.array(in_words(seen, borders))
    for column, phrases in enumerate(WORDS.values()):
        for phrase in phrases:
            assert (said[:, column] == phrase).mean() == pytest.approx(0.2, abs=0.001)
    highest, lowest = ([phrases[k] for phrases in WORDS.values()] for k in (-1, 0))
    assert list(in_words(np.full((1, 6), 9.0), borders)[0]) == highest
    assert list(in_words(np.full((1, 6), -9.0), borders)[0]) == [highest[0], *lowest[1:]]


def test_the_prompt_says_in_words_what_the_numbers_mean(task):
    text = describe(task)
    trend, moves, volatility, volume = task.words
    assert f"{task.snapshot[1]:+.1f} standard deviations, {trend}" in text
    assert f"variance ratio: {task.snapshot[2]:.2f}, {moves}" in text
    assert f"{task.snapshot[3]:.2f}, {volatility}" in text
    assert f"volume: {task.snapshot[5]:+.1f}, {volume}" in text
    assert facts(task.words).lower() == f"{trend}, {moves}, {volatility}, {volume}."


def test_flat_earns_exactly_nothing(task):
    episode = Episode(task, 0, 1)
    episode.order = Order(3, 24, 1.0)
    assert judge(episode, CONFIG).reward == 0.0


def test_risk_is_charged_so_doubling_a_bet_does_not_double_the_reward():
    x = np.random.default_rng(0).normal(0.3, 1.0, 5000)
    rewards = [utility(size * x, 0.3) for size in (0.5, 1.0, 2.0)]
    assert rewards[1] < 2 * rewards[0]
    assert rewards[2] < rewards[1]


def test_demonstrations_are_valid_but_uninformative(task):
    rng = np.random.default_rng(0)
    strategies = rounds(rng)
    calls = [parse(random_reply(Episode(task, 0, 3), next(strategies), sizes(0.25), rng)) for _ in range(4000)]
    for name, values in {"lookback": (12, 24, 48, 96), "strategy": range(4)}.items():
        for value in values:
            assert np.mean([getattr(c, name) == value for c in calls]) == pytest.approx(0.25, abs=0.03)
    finished = [c.is_done for c in calls if c.tool == "order"]
    assert np.mean(finished) == pytest.approx(0.5, abs=0.03)


def test_every_batch_of_demonstrations_shows_all_strategies_equally_often():
    tasks = ArenaForge(CONFIG, MarketParams()).train(1, 64)
    data = demonstrations(LinearPolicy(), tasks, CONFIG, np.random.default_rng(0))
    chosen = [d.tokens[1] for d in data]  # the linear policy's tokens are tool, strategy, lookback, ...
    for k in range(0, len(chosen) - 15, 16):
        assert np.bincount(chosen[k : k + 16], minlength=4).tolist() == [4, 4, 4, 4]
