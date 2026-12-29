"""What the replay gets wrong, learned from orders that were really placed.

A replay of prices grades every order of a list at once, but the market it replays never saw the order. What an
order of one's own does to the price is missing, and so is everything else that goes differently at an exchange.
A policy that trusts the replay learns to trade too large, or to trade where nothing is left after costs.

So one order per window is really placed, drawn from what the policy would do there. When the result is back, the
same order is replayed on the prices that came. Both went through the same market, so luck cancels out and what is
left is what the replay does not know. A regression with eight numbers learns it from how much an order trades and
corrects the grades of all orders from the next step on. The policy itself needs no additional pass.

What it cannot learn this way: a gap that has nothing to do with how much an order trades.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from reflexive.env.harness import Order
from reflexive.env.tasks import Task
from reflexive.market.execution import STRATEGIES, net_result, pnl, positions, reference_vol, traded

_FLAT = STRATEGIES.index("flat")
# Weight of the first guess, counted in orders: that nothing is missing, and that all strategies are alike.
_NOTHING_MISSING, _ALL_ALIKE = 0.1, 1.0


def replay(task: Task, order: Order) -> tuple[np.ndarray, float]:
    """The same order on the prices that came: how much it trades, as in `Grades`, and what it should have earned."""
    past, came = task.history[None], task.futures[:1]
    held = order.size * positions(order.strategy, order.lookback, past, came)
    amount = traded(held)
    promised = net_result(pnl(held, came, reference_vol(past), task.costs))
    return np.array([net_result(amount)[0], net_result(amount**2)[0]]), float(promised[0])


class Gap:
    """Ridge regression. A first pair of numbers holds for all strategies, so that every order teaches something
    about every other. One more pair per strategy covers what differs between them."""

    def __init__(self):
        self.placed = 0
        self._a = np.diag([_NOTHING_MISSING] * 2 + [_ALL_ALIKE] * 2 * _FLAT)
        self._b = np.zeros(len(self._a))

    def learn(self, tasks: Sequence[Task], orders: Sequence[Order], earned: np.ndarray) -> np.ndarray:
        """`earned`: the net result of the order that was really placed in each window. Returns what the replay had
        promised for them."""
        promised = []
        for task, order, real in zip(tasks, orders, earned, strict=True):
            trades, says = replay(task, order)
            promised.append(says)
            x = np.zeros(len(self._b))
            x[:2] = trades
            if order.strategy != _FLAT:
                x[2 * (1 + order.strategy) :][:2] = trades
            self._a += np.outer(x, x)
            self._b += x * (says - real)
        self.placed += len(orders)
        return np.array(promised)

    def missing(self, orders: Sequence[Order], trades: np.ndarray) -> np.ndarray:
        """[orders, windows]: what the replay promises too much, for `trades` [orders, windows, 2]."""
        numbers = np.linalg.solve(self._a, self._b).reshape(-1, 2)
        own = np.vstack([numbers[0] + numbers[1:], np.zeros(2)])  # an order that stays out misses nothing
        return np.einsum("owk,ok->ow", trades, own[[order.strategy for order in orders]])
