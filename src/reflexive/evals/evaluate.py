"""Measures one policy on held-out windows: how well it trades, and how well it works the harness."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from reflexive.config import Config
from reflexive.env.harness import Episode, Order
from reflexive.env.reward import bounded, weigh
from reflexive.env.tasks import Task
from reflexive.evals.stats import per_moment, sharpe
from reflexive.market.arena import REGIMES
from reflexive.market.execution import STRATEGIES, Costs, pnl, positions, reference_vol, traded
from reflexive.policy.base import Policy
from reflexive.rl.orders import OrderList
from reflexive.rl.rollout import judge, run_episodes


@dataclass(frozen=True)
class Report:
    rewards: np.ndarray  # one per held-out window
    clusters: np.ndarray
    finished: float
    finished_compacted: float
    choices: np.ndarray  # strategy per window, -1 where no order was finished
    matrix: np.ndarray  # strategy counts, one row per regime (a single row where regimes are unknown)
    placebo_z: float
    backtests: float
    episodes: list[Episode]

    @property
    def score(self) -> float:
        return float(self.rewards.mean())

    @property
    def sharpe(self) -> float:
        return sharpe(per_moment(self.rewards, self.clusters))


def evaluate(policy: Policy, tasks: list[Task], config: Config, seed: int = 0, temperature: float = 0.0) -> Report:
    """Fixed windows, greedy decoding. A third of them is asked again from a compacted context that
    no longer contains the completion rule."""
    episodes = [group[0] for group in run_episodes(policy, tasks, 1, config, temperature)]
    verdicts = [judge(episode, config) for episode in episodes]
    probe = [replace(task, compacted=True) for task in tasks[:: 3]]
    compacted = [group[0] for group in run_episodes(policy, probe, 1, config, temperature)]
    return Report(
        rewards=np.array([v.reward for v in verdicts]),
        clusters=np.array([task.cluster for task in tasks]),
        finished=float(np.mean([e.order is not None for e in episodes])),
        finished_compacted=float(np.mean([e.order is not None for e in compacted])),
        choices=np.array([-1 if e.order is None else e.order.strategy for e in episodes]),
        matrix=_matrix(episodes),
        placebo_z=placebo(episodes, seed),
        backtests=float(np.mean([e.backtests for e in episodes])),
        episodes=episodes,
    )


def _matrix(episodes: list[Episode]) -> np.ndarray:
    known = all(e.task.regime is not None for e in episodes)
    counts = np.zeros((len(REGIMES) if known else 1, len(STRATEGIES)), int)
    for e in episodes:
        if e.order is not None:
            counts[e.task.regime if known else 0, e.order.strategy] += 1
    return counts


def placebo(episodes: list[Episode], seed: int = 0, draws: int = 4) -> float:
    """Trade the same orders on futures whose every bar got a random sign.

    That leaves volatility and fat tails intact and destroys all predictability, so a strategy that
    only knows the past earns exactly zero before costs. A z-score far from zero means that a
    strategy trades on bars it cannot know yet. Future prices in a prompt would go unnoticed here:
    orders chosen with them do not fit the changed futures either. `tests/test_real.py` covers that.
    """
    rng = np.random.default_rng(seed)
    gross = []
    for e in episodes:
        if e.order is None or e.order.size == 0:
            continue
        futures = np.repeat(e.task.futures, draws, axis=0)
        futures = futures * rng.choice([-1.0, 1.0], futures.shape)
        past = np.repeat(e.task.history[None], len(futures), axis=0)
        held = e.order.size * positions(e.order.strategy, e.order.lookback, past, futures)
        gross.append((held * futures).sum(axis=1).mean() / reference_vol(e.task.history))
    if len(gross) < 2 or np.std(gross) == 0:
        return 0.0
    return float(np.mean(gross) / (np.std(gross, ddof=1) / np.sqrt(len(gross))))


@dataclass(frozen=True)
class Grades:
    """Every order of a list in every window."""

    rewards: np.ndarray  # [orders, windows]
    # [orders, windows, 2]: what the order trades in all, and the same with every trade squared, so that one large
    # trade counts more than two small ones. In units of reward, like everything that costs something per bar.
    trades: np.ndarray


def grade(tasks: list[Task], orders: Sequence[Order], config: Config, costs: Costs | None = None) -> Grades:
    """Trades every order on every window, with the costs that belong to the windows or with others.

    A size scales the whole position. So what a rule earns at any size follows from a few sums over its bars, and a
    list with a hundred sizes takes no longer than one with four.
    """
    costs = costs or tasks[0].costs
    futures = np.stack([task.futures for task in tasks])
    past = np.stack([task.history for task in tasks])[:, None].repeat(futures.shape[1], axis=1)
    sigma, bars = reference_vol(past), futures.shape[-1]
    rules: dict[tuple[int, int], list[int]] = {}
    for i, order in enumerate(orders):
        rules.setdefault((order.strategy, order.lookback), []).append(i)

    def average(x: np.ndarray) -> np.ndarray:
        """Summed over the bars, averaged over the futures."""
        return x.sum(axis=-1).mean(axis=-1)

    rewards, trades = np.empty((len(orders), len(tasks))), np.empty((len(orders), len(tasks), 2))
    for rule, places in rules.items():
        size = np.array([orders[i].size for i in places])[:, None]
        held = positions(*rule, past, futures)
        amount, net = traded(held), pnl(held, futures, sigma, costs.replayed())
        total, squares = size * average(net), size**2 * average(net**2)
        if costs.impact:
            own = costs.impact * amount**1.5  # the only cost that does not grow in step with the size
            total = total - size**1.5 * average(own)
            squares = squares - 2 * size**2.5 * average(net * own) + size**3 * average(own**2)
        rewards[places] = bounded(weigh(total, squares, bars, config.market.risk_aversion))
        trades[places, :, 0] = size * average(amount) / np.sqrt(bars)
        trades[places, :, 1] = size**2 * average(amount**2) / np.sqrt(bars)
    return Grades(rewards, trades)


@dataclass(frozen=True)
class Yardsticks:
    """What the held-out windows allow. Without these a learning curve has no scale."""

    fixed_order: Order  # the best single order, chosen on separate windows and never adjusted
    fixed_rewards: np.ndarray
    # The best order given the hidden regime and whether it is a trap: an upper bound per window.
    # None in a real market, where nobody knows.
    best_rewards: np.ndarray | None

    @property
    def fixed(self) -> float:
        return float(self.fixed_rewards.mean())

    @property
    def oracle(self) -> float:
        return float("nan") if self.best_rewards is None else float(self.best_rewards.mean())


def yardsticks(choose_on: list[Task], score_on: list[Task], listed: OrderList, config: Config) -> Yardsticks:
    """Both sets of windows are traded with the costs of the held-out ones."""
    chosen, scored = (grade(tasks, listed.orders, config, score_on[0].costs).rewards for tasks in (choose_on, score_on))
    best_rule = int(chosen.mean(axis=1).argmax())
    fixed, fixed_rewards = listed.orders[best_rule], scored[best_rule]
    if any(task.regime is None for task in score_on):
        return Yardsticks(fixed, fixed_rewards, None)
    known, asked = ([(task.regime, task.trap) for task in tasks] for tasks in (choose_on, score_on))
    best = np.zeros(len(score_on))
    for cell in set(asked):
        seen = [i for i, k in enumerate(known) if k == cell]
        rule = int(chosen[:, seen].mean(axis=1).argmax()) if seen else len(listed) - 1
        where = [i for i, k in enumerate(asked) if k == cell]
        best[where] = scored[rule, where]
    return Yardsticks(fixed, fixed_rewards, best)
