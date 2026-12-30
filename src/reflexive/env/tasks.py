"""The task forge: turns market windows into tasks, and keeps training and evaluation apart."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from reflexive.config import Config
from reflexive.market.arena import NOISE, REGIMES, MarketParams, simulate
from reflexive.market.execution import STRATEGIES, Costs, net_result, pnl, positions, reference_vol, traded
from reflexive.market.features import cutoffs, in_words, snapshot

_TEST_BARS = 72
CALIBRATION = 512  # training windows that define what counts as a high or a low number


@dataclass(frozen=True)
class Task:
    id: str
    history: np.ndarray  # [W] log returns up to the decision
    futures: np.ndarray  # [K, H] log returns after it; for the verifier only
    snapshot: np.ndarray  # [F] what the prompt shows
    words: tuple[str, ...]  # the same in words, compared with training windows
    costs: Costs  # what an order pays here. In training only what a replay knows, in exams everything
    compacted: bool = False
    regime: int | None = None  # known in the arena, unknown in a real market
    trap: bool = False
    cluster: int = 0  # windows that share a moment in time count as one observation
    label: str = ""  # coin and date, for people; the policy never sees it

    def backtest(self, strategy: int, lookback: int) -> str:
        """In-sample result over the last 72 visible bars. Says what worked, not what will."""
        past, recent = self.history[None, :-_TEST_BARS], self.history[None, -_TEST_BARS:]
        held = positions(strategy, lookback, past, recent)
        x = pnl(held, recent, reference_vol(past), self.costs.replayed())[0]
        t = x.sum() / (x.std() * np.sqrt(len(x)) + 1e-9) if x.any() else 0.0
        return f"backtest {STRATEGIES[strategy]} {lookback}: score {t:+.1f}, hit rate {(x > 0).mean():.2f}"


class Forge(Protocol):
    generation: int

    def train(self, step: int, n: int, futures: int | None = None) -> list[Task]:
        """Training windows. `futures` asks for another number of them per window than the settings, where that is possible."""

    def held_out(self, n: int) -> list[Task]: ...

    def exam(self, held_out: list[Task]) -> list[str]:
        """Names what these windows consist of, so that looks at them can be counted across runs."""

    def calendar(self) -> dict | None:
        """A year of daily prices for the interface, where there is a calendar."""


class ArenaForge:
    """Tasks from the adaptive arena. Training and held-out windows come from separate random
    streams, so no window can appear in both."""

    def __init__(self, config: Config, params: MarketParams):
        self.config, self.params = config, params
        self.costs = Costs(config.market.fee_bps, config.market.slip_vol, config.market.impact)
        typical = simulate(params, self._stream(3), CALIBRATION)
        self._borders = cutoffs(snapshot(typical.history, typical.volume))

    @property
    def generation(self) -> int:
        return self.params.generation

    def _stream(self, *key: int) -> np.random.Generator:
        return np.random.default_rng([self.config.seed, self.generation, *key])

    def train(self, step: int, n: int, futures: int | None = None) -> list[Task]:
        rng = self._stream(1, step)
        # One window per regime when possible: fewer lucky batches, steadier gradients.
        regimes = np.concatenate([rng.permutation(len(REGIMES)) for _ in range(-(-n // len(REGIMES)))])[:n]
        lost_rule = rng.random(n) < self.config.harness.compacted_rate
        name, futures = f"g{self.generation}-s{step}", futures or self.config.market.futures
        return self._tasks(rng, regimes, futures, lost_rule, name, self.costs.replayed())

    def held_out(self, n: int) -> list[Task]:
        regimes, name = np.arange(n) % len(REGIMES), f"g{self.generation}-held"
        return self._tasks(self._stream(2), regimes, self.config.eval.futures, np.zeros(n, bool), name, self.costs)

    def place(self, tasks: Sequence[Task], orders: Sequence, rng: np.random.Generator) -> np.ndarray:
        """Net result of one order per window that is really traded: on the prices that came, with all costs, and with
        fills that land a little beside the expected price. With real money this is the report of the exchange."""
        earned = []
        for task, order in zip(tasks, orders, strict=True):
            past, came = task.history[None], task.futures[:1]
            held = order.size * positions(order.strategy, order.lookback, past, came)
            beside = self.config.market.fill_noise * rng.standard_normal(held.shape) * traded(held)
            earned.append(net_result(pnl(held, came, reference_vol(past), self.costs) + beside)[0])
        return np.array(earned)

    def exam(self, held_out: list[Task]) -> list[str]:
        """The windows as the policy sees them. Other futures for them do not make a new exam."""
        return [hashlib.sha256(held_out[0].history.tobytes()).hexdigest()[:16]]

    def calendar(self) -> None:
        return None

    def _tasks(self, rng, regimes, futures, lost_rule, prefix, costs) -> list[Task]:
        ep = simulate(self.params, rng, len(regimes), futures, regimes)
        seen = snapshot(ep.history, ep.volume)
        words = in_words(seen, self._borders)
        return [
            Task(
                id=f"{prefix}-{i}",
                history=ep.history[i],
                futures=ep.future[i],
                snapshot=seen[i],
                words=words[i],
                costs=costs,
                compacted=bool(lost_rule[i]),
                regime=int(ep.regime[i]),
                trap=bool(ep.trap[i]) and ep.regime[i] != NOISE,
                cluster=i,
            )
            for i in range(len(regimes))
        ]
