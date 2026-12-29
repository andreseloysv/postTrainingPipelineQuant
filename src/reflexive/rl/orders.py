"""Learning from every order at once.

A policy that writes a handful of answers per window learns from those only. But what it decides here is
short: a strategy, a lookback and a size, or to stay out. The market of the arena and recorded prices can
both be traded again with another order, so the verifier can grade the whole list. For twelve windows that
takes a fiftieth of a second, while writing six answers to each of them takes about fifteen.

So nothing is sampled in training. The policy says how likely each order is, and what an update should do
follows from the full table of rewards instead of an estimate: expected policy gradients (Ciosek and
Whiteson 2018), for a language model. No information goes in that a sampled answer could not have brought.
Exams stay as they are: the policy writes its answer word by word and the harness takes or refuses it.

What it cannot learn this way: when a backtest pays, because the list holds orders only. And a market that is
traded again never saw the order; what that hides is learned from real ones, see gap.py.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product

import numpy as np

from reflexive.env.harness import Episode, Order
from reflexive.env.reward import FAILURE
from reflexive.env.tasks import Task
from reflexive.market.execution import STRATEGIES
from reflexive.rl.rollout import observe
from reflexive.rl.tree import Choice, Lesson, Tree
from reflexive.rl.warmup import LOOKBACKS, call_text, facts, sizes

_FLAT = STRATEGIES.index("flat")


@dataclass(frozen=True)
class OrderList:
    """Every way to trade that the demonstrations of the warm start use, and staying out as the last one."""

    sizes: tuple[float, ...]
    orders: tuple[Order, ...]
    # How the warm start chooses: all strategies, lookbacks and sizes alike. Without a trade the numbers mean nothing.
    prior: np.ndarray

    def __len__(self) -> int:
        return len(self.orders)

    def on_board(self, rewards: np.ndarray, policy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One window in the form that the page draws: per strategy and lookback four ranges of sizes, up to 0.25, 0.5,
        0.75 and 1.0. The best size of a range stands for its reward, and the probabilities add up."""
        shape = (_FLAT * len(LOOKBACKS), len(BOARD.sizes), -1)
        best, chance = rewards[:-1].reshape(shape).max(axis=2), policy[:-1].reshape(shape).sum(axis=2)
        return np.append(best, rewards[-1]), np.append(chance, policy[-1])


@lru_cache
def order_list(size_step: float) -> OrderList:
    size = sizes(size_step)
    orders = (*(Order(*o) for o in product(range(_FLAT), LOOKBACKS, size)), Order(_FLAT, 24, 0.0))
    trade = 1 / (len(STRATEGIES) * len(LOOKBACKS) * len(size))
    return OrderList(size, orders, np.array([trade] * (len(orders) - 1) + [1 / len(STRATEGIES)]))


BOARD = order_list(0.25)


def lesson(policy, task: Task, listed: OrderList, rewards: np.ndarray, rng: np.random.Generator) -> Lesson:
    """One window with everything that could be done in it. `rewards` has one number per order of the list.

    Three choices: which order, and for two orders whether to finish them. An order without is_done fails, and
    the model has to find that out from the reward like everything else. Whether to finish is the same question
    for every order, so one that trades and the one that stays out are enough to ask it.

    A failure costs what the order would have lost, and one on top. Counted as a flat -1 it would look like the way
    out of an order that loses more, and the model would learn to leave orders open instead of staying out.
    """
    episode = Episode(task, 0, 1)
    context = policy.start(*episode.opening(), observe(episode))

    out = Order(_FLAT, int(rng.choice(LOOKBACKS)), float(rng.choice(listed.sizes)))
    orders = [*listed.orders[:-1], out]
    asked = (int(rng.integers(len(listed) - 1)), len(listed) - 1)
    # The numbers of an order that stays out mean nothing, so any of the list will do.
    alike = [*(replace(out, lookback=n) for n in LOOKBACKS), *(replace(out, size=size) for size in listed.sizes)]
    calls = [*((order, True) for order in (*orders, *alike)), *((orders[i], False) for i in asked)]
    said = [call_text("order", o.strategy, o.lookback, o.size, is_done) for o, is_done in calls]
    replies = policy.encode_all([f"{facts(task.words)} {call}" for call in said], context)
    replies, alike, unfinished = replies[: len(orders)], replies[len(orders) : -2], replies[-2:]
    finish = [
        Choice([replies[i], left], np.array([rewards[i], min(rewards[i], 0.0) + FAILURE]), np.array([0.5, 0.5]))
        for i, left in zip(asked, unfinished, strict=True)
    ]
    tree = Tree([Choice(replies, rewards, listed.prior), *finish], [replies[i] for i in asked], alike)
    return Lesson(context, tree)


def placed(routes: Sequence[Sequence[tuple[int, int]]], policy: np.ndarray) -> int:
    """Which order comes out when the policy decides word by word for the likeliest one, as in an exam."""
    left, place = list(range(len(routes))), 0
    while len(left) > 1:
        chance: dict[tuple[int, int], float] = {}
        for k in left:
            chance[routes[k][place]] = chance.get(routes[k][place], 0.0) + policy[k]
        best = max(chance, key=chance.get)
        left, place = [k for k in left if routes[k][place] == best], place + 1
    return left[0]


def summary(logp: list[np.ndarray], listed: OrderList, rewards: np.ndarray) -> dict[str, float]:
    """What the policy would do in this window if it wrote an answer now, without having to write one."""
    p, finish = np.exp(logp[0]), np.mean([np.exp(choice[0]) for choice in logp[1:]])
    return {
        "reward": float(finish * (p * rewards).sum() + (1 - finish) * FAILURE),
        "finished": float(finish),
        "entropy": float(-(p * logp[0]).sum()),
        "kl": float((p * (logp[0] - np.log(listed.prior))).sum()),
    }
