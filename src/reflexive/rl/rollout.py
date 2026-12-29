"""Runs episodes: batches every open conversation, turn by turn, until each one is over."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from reflexive.config import Config
from reflexive.env.harness import Episode
from reflexive.env.reward import FAILURE, Verdict, verify
from reflexive.env.tasks import Task
from reflexive.policy.base import Policy

OnTurn = Callable[[Episode, str, bool], None]


def observe(episode: Episode) -> np.ndarray:
    """The same facts as the prompt, as numbers, for the policy without a language model."""
    return np.concatenate([episode.task.snapshot, [float(len(episode.turns))]])


def run_episodes(
    policy: Policy,
    tasks: Sequence[Task],
    samples: int,
    config: Config,
    temperature: float,
    on_turn: OnTurn | None = None,
    first: int = 0,
) -> list[list[Episode]]:
    """`samples` answers to every task, numbered from `first`."""
    numbers = range(first, first + samples)
    groups = [[Episode(task, s, config.harness.max_turns) for s in numbers] for task in tasks]
    open_ = []
    for group in groups:
        for episode in group:
            system, user = episode.opening()
            open_.append((episode, policy.start(system, user, observe(episode))))
    while open_:
        listener = None
        if on_turn is not None:
            batch = [episode for episode, _ in open_]
            listener = lambda i, text, finished: on_turn(batch[i], text, finished)  # noqa: E731
        completions = policy.sample([c for _, c in open_], config.harness.max_tokens, temperature, listener)
        still_open = []
        for (episode, context), completion in zip(open_, completions, strict=True):
            reply = episode.receive(completion.text, context, completion)
            if reply is not None:
                still_open.append((episode, policy.extend(context, completion, reply, observe(episode))))
        open_ = still_open
    return groups


def judge(episode: Episode, config: Config) -> Verdict:
    """Reward of one finished episode, research cost included."""
    if episode.order is None:
        return Verdict(FAILURE, np.zeros(episode.task.futures.shape[-1]), 0.0, 0.0, 0.0)
    order, task = episode.order, episode.task
    verdict = verify(
        task.history,
        task.futures,
        order.strategy,
        order.lookback,
        order.size,
        task.costs,
        config.market.risk_aversion,
    )
    research = config.harness.backtest_cost * episode.backtests
    return replace(verdict, reward=verdict.reward - research, research=research)
