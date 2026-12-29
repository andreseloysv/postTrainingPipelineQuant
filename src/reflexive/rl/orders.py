"""Learning from every order at once.

A policy that writes a handful of answers per window learns from those only. But what it decides here is
short: a strategy, a lookback and a size, or to stay out. The market of the arena and recorded prices can
both be traded again with another order, so the verifier can grade the whole list. For twelve windows that
takes a fiftieth of a second, while writing six answers to each of them takes about fifteen.

So nothing is sampled in training. The policy says how likely each order is, and what an update should do
follows from the full table of rewards instead of an estimate: expected policy gradients (Ciosek and
Whiteson 2018), for a language model. No information goes in that a sampled answer could not have brought.
Exams stay as they are: the policy writes its answer word by word and the harness takes or refuses it.

What it cannot learn this way: when a backtest pays, because the list holds orders only.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from reflexive.env.harness import Episode, Order
from reflexive.env.reward import FAILURE
from reflexive.env.tasks import Task
from reflexive.market.execution import STRATEGIES
from reflexive.rl.rollout import observe
from reflexive.rl.tree import Choice, Lesson, Tree
from reflexive.rl.warmup import LOOKBACKS, SIZES, call_text, facts

_FLAT = STRATEGIES.index("flat")
# Every way to trade that the demonstrations of the warm start use, and staying out as the last one.
GRID = [*(Order(*o) for o in product(range(_FLAT), LOOKBACKS, SIZES)), Order(_FLAT, 24, 0.0)]
# How the warm start chooses: all strategies, lookbacks and sizes alike. Without a trade the numbers mean nothing.
PRIOR = np.array([1 / (len(STRATEGIES) * len(LOOKBACKS) * len(SIZES))] * (len(GRID) - 1) + [1 / len(STRATEGIES)])


def lesson(policy, task: Task, rewards: np.ndarray, rng: np.random.Generator) -> Lesson:
    """One window with everything that could be done in it. `rewards` has one number per order of the grid.

    Three choices: which order, and for two orders whether to finish them. An order without is_done fails, and
    the model has to find that out from the reward like everything else. Whether to finish is the same question
    for every order, so one that trades and the one that stays out are enough to ask it.
    """
    episode = Episode(task, 0, 1)
    context = policy.start(*episode.opening(), observe(episode))

    def written(order: Order, is_done: bool = True) -> list[int]:
        call = call_text("order", order.strategy, order.lookback, order.size, is_done)
        return policy.encode(f"{facts(task.words)} {call}", context).tokens

    out = Order(_FLAT, int(rng.choice(LOOKBACKS)), float(rng.choice(SIZES)))
    orders = [*GRID[:-1], out]
    replies = [written(order) for order in orders]
    asked = (int(rng.integers(len(GRID) - 1)), len(GRID) - 1)
    finish = [
        Choice([replies[i], written(orders[i], False)], np.array([rewards[i], FAILURE]), np.array([0.5, 0.5]))
        for i in asked
    ]
    # The numbers of an order that stays out are arbitrary. Training them would only add noise.
    numbers = policy.numbers(replies[-1])
    spelled = [(replies[asked[0]], [True] * len(replies[asked[0]])), (replies[-1], [not n for n in numbers])]
    return Lesson(context, Tree([Choice(replies, rewards, PRIOR), *finish], spelled))


def summary(logp: list[np.ndarray], rewards: np.ndarray) -> dict[str, float]:
    """What the policy would do in this window if it wrote an answer now, without having to write one."""
    p, finish = np.exp(logp[0]), np.mean([np.exp(choice[0]) for choice in logp[1:]])
    return {
        "reward": float(finish * (p * rewards).sum() + (1 - finish) * FAILURE),
        "finished": float(finish),
        "entropy": float(-(p * logp[0]).sum()),
        "kl": float((p * (logp[0] - np.log(PRIOR))).sum()),
    }
