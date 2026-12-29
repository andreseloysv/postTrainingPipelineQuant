"""Measures one policy on held-out windows: how well it trades, and how well it works the harness."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from reflexive.config import Config
from reflexive.env.harness import Episode, Order
from reflexive.env.reward import score
from reflexive.env.tasks import Task
from reflexive.evals.stats import per_moment, sharpe
from reflexive.market.arena import REGIMES
from reflexive.market.execution import STRATEGIES, positions, reference_vol
from reflexive.policy.base import Policy
from reflexive.rl.orders import GRID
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


def order_rewards(tasks: list[Task], orders: list[Order], config: Config) -> np.ndarray:
    """[orders, tasks]: reward of every fixed order on every window."""
    futures = np.stack([task.futures for task in tasks])
    past = np.stack([task.history for task in tasks])[:, None].repeat(futures.shape[1], axis=1)
    sigma = reference_vol(past)
    held: dict[tuple[int, int], np.ndarray] = {}
    rewards = np.empty((len(orders), len(tasks)))
    for i, order in enumerate(orders):
        rule = (order.strategy, order.lookback)
        if rule not in held:
            held[rule] = positions(*rule, past, futures)
        rewards[i], _ = score(order.size * held[rule], futures, sigma, tasks[0].costs, config.market.risk_aversion)
    return rewards


@dataclass(frozen=True)
class Yardsticks:
    """What the held-out windows allow. Without these a learning curve has no scale."""

    fixed_order: Order  # the best single order, chosen on separate windows and never adjusted
    fixed_rewards: np.ndarray
    # The best order given the hidden regime and whether it is a trap: an upper bound per window.
    # None in a real market, where nobody knows.
    best_rewards: np.ndarray | None
    worth: float  # what the best order of a window earns on average on the separate windows, chosen with hindsight

    @property
    def fixed(self) -> float:
        return float(self.fixed_rewards.mean())

    @property
    def oracle(self) -> float:
        return float("nan") if self.best_rewards is None else float(self.best_rewards.mean())


def yardsticks(choose_on: list[Task], score_on: list[Task], config: Config) -> Yardsticks:
    chosen = order_rewards(choose_on, GRID, config)
    best_rule = int(chosen.mean(axis=1).argmax())
    scored = order_rewards(score_on, GRID, config)
    fixed, fixed_rewards, worth = GRID[best_rule], scored[best_rule], float(chosen.max(axis=0).mean())
    if any(task.regime is None for task in score_on):
        return Yardsticks(fixed, fixed_rewards, None, worth)
    known, asked = ([(task.regime, task.trap) for task in tasks] for tasks in (choose_on, score_on))
    best = np.zeros(len(score_on))
    for cell in set(asked):
        seen = [i for i, k in enumerate(known) if k == cell]
        rule = int(chosen[:, seen].mean(axis=1).argmax()) if seen else len(GRID) - 1
        where = [i for i, k in enumerate(asked) if k == cell]
        best[where] = scored[rule, where]
    return Yardsticks(fixed, fixed_rewards, best, worth)
