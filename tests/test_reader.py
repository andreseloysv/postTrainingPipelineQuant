"""The stand-in for the language model that benchmarks/measure.py teaches. The notes rest on what it learns."""

import numpy as np
import pytest
from reader import Reader

from reflexive.config import Config
from reflexive.env.harness import SYSTEM, Order, describe, parse
from reflexive.env.tasks import ArenaForge
from reflexive.market.arena import MarketParams
from reflexive.market.features import WORDS
from reflexive.rl.orders import lesson, order_list
from reflexive.rl.tree import Aim

LISTED = order_list(0.05)
COPY = Aim(charge=0.0, cover=0.1)


@pytest.fixture(scope="module")
def tasks():
    return ArenaForge(Config(), MarketParams()).train(1, 40)


def _context(policy, task):
    return policy.start(SYSTEM, describe(task), None)


def _lesson(policy, task, best):
    """In this window only the order with the number `best` pays."""
    return lesson(policy, task, LISTED, np.where(np.arange(len(LISTED)) == best, 0.6, -0.4), np.random.default_rng(0))


def test_it_reads_the_words_that_the_prompt_says(tasks):
    for task in tasks:
        seen = _context(Reader(), task).observation * np.sqrt(11)
        steps = [phrases.index(word) for phrases, word in zip(WORDS.values(), task.words, strict=True)]
        assert list(np.flatnonzero(seen[1:21])) == [5 * k + step for k, step in enumerate(steps)]


def test_it_computes_what_it_would_sample(tasks):
    policy, rng = Reader(3, 0.05), np.random.default_rng(0)
    policy._w = {head: w if head == "tool" else rng.normal(0, 1.5, w.shape) for head, w in policy._w.items()}
    context = _context(policy, tasks[0])
    _, ((logp, *_),) = policy.learn([_lesson(policy, tasks[0], 0)], COPY)
    calls = [parse(done.text) for done in policy.sample([context] * 8000, 0, 1.0)]
    calls = [call for call in calls if call.tool == "order"]
    assert len(calls) > 3500, "half of the answers ask for a backtest"
    traits = [lambda order, k=k: order.strategy == k for k in range(4)]
    traits += [lambda order: order.strategy == 1 and order.lookback == 96, lambda order: order.strategy == 0 and order.size > 0.5]
    for has in traits:
        computed = np.exp(logp)[[has(order) for order in LISTED.orders]].sum()
        assert np.mean([has(call) for call in calls]) == pytest.approx(computed, abs=0.03)


def test_it_learns_another_order_where_the_words_are_different(tasks):
    first = tasks[0]
    second = next(task for task in tasks if all(a != b for a, b in zip(task.words, first.words, strict=True)))
    policy, best = Reader(0, 0.05), (21, 170)
    for _ in range(150):
        policy.learn([_lesson(policy, task, k) for task, k in zip((first, second), best, strict=True)], COPY)
        policy.optim_step(0.1, 1.0)
    for task, k in zip((first, second), best, strict=True):
        (done,) = policy.sample([_context(policy, task)], 0, 0.0)
        call = parse(done.text)
        assert (call.tool, call.is_done) == ("order", True)
        assert Order(call.strategy, call.lookback, call.size) == LISTED.orders[k]
