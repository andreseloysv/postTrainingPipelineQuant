"""The warm start teaches the call format and nothing else.

Every decision in a demonstration is drawn at random: which tool, which strategy, what size, even
whether to finish the order. So the warm start cannot smuggle in market knowledge, and any skill
that shows up later was learned from reward.

It also has to leave every option about equally likely. RL only learns from what it tries: when an
early version left one strategy at 2%, the policy never found out when that strategy pays.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence

import numpy as np

from reflexive.env.harness import Episode
from reflexive.market.execution import STRATEGIES

LOOKBACKS = (12, 24, 48, 96)
_BACKTEST_SHARE = 0.3


def sizes(step: float) -> tuple[float, ...]:
    """Every size from one step to the full risk budget."""
    return tuple(round(k * step, 2) for k in range(1, round(1 / step) + 1))


def facts(words: Sequence[str]) -> str:
    """Restating the facts right before the call puts them where the decision is made."""
    return ", ".join(words).capitalize() + "."


def call_text(tool: str, strategy: int, lookback: int, size: float = 0.0, is_done: bool = False) -> str:
    call: dict = {"tool": tool, "strategy": STRATEGIES[strategy], "lookback": int(lookback)}
    if tool == "order":
        call |= {"size": size, "is_done": is_done}
    return f"<call>{json.dumps(call, separators=(',', ':'))}</call>"


def rounds(rng: np.random.Generator) -> Iterator[int]:
    """Strategies in shuffled rounds of four, so that every batch shows each one equally often."""
    while True:
        yield from rng.permutation(len(STRATEGIES)).tolist()


def random_reply(episode: Episode, strategy: int, size: Sequence[float], rng: np.random.Generator) -> str:
    may_test = len(episode.turns) + 1 < episode.max_turns
    lookback = int(rng.choice(LOOKBACKS))
    if may_test and rng.random() < _BACKTEST_SHARE:
        call = call_text("backtest", strategy, lookback)
    else:
        call = call_text("order", strategy, lookback, float(rng.choice(size)), bool(rng.random() < 0.5))
    return f"{facts(episode.task.words)} {call}"


def demonstrations(policy, tasks: Sequence, config, rng: np.random.Generator) -> list:
    """Random but well-formed episodes, as training data with equal weight."""
    from reflexive.policy.base import Datum
    from reflexive.rl.rollout import observe

    data = []
    strategies, size = rounds(rng), sizes(config.rl.size_step)
    for task in tasks:
        episode = Episode(task, 0, config.harness.max_turns)
        context = policy.start(*episode.opening(), observe(episode))
        while not episode.done:
            completion = policy.encode(random_reply(episode, next(strategies), size, rng), context)
            data.append(Datum(context, completion.tokens, completion.logprobs, 1.0))
            reply = episode.receive(completion.text, context, completion)
            if reply is not None:
                context = policy.extend(context, completion, reply, observe(episode))
    return data
