"""Real crypto history, walked forward in time.

    | train ............................ | embargo | judged, 90 days |
    | train ..................................................... | embargo | judged, 90 days |

The arena shows that the pipeline can learn. This forge asks the harder question: does anything
survive on prices the model cannot know? Three rules keep the answer honest:

* Time only moves forward. A fold learns from the past and is judged on the 90 days after it.
* Judged days start after the model was released, so it cannot have read about them.
* Coins move together. Windows of the same hour count as one observation, not five.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np

from reflexive.config import Config
from reflexive.env.tasks import CALIBRATION, Task
from reflexive.market.arena import HISTORY, HORIZON
from reflexive.market.execution import Costs
from reflexive.market.features import cutoffs, in_words, snapshot

DATA = Path("data")
_URL = "https://data-api.binance.vision/api/v3/klines"  # public, no key
_PAGE = 1000
_HOUR_MS = 3_600_000
_CALENDAR_DAYS = 52 * 7


class EndOfHistory(RuntimeError):
    """There is no unseen data left to judge another fold on."""


@dataclass(frozen=True)
class History:
    symbols: tuple[str, ...]
    first_hour: int  # hours since 1970, UTC
    close: np.ndarray  # [S, T]
    volume: np.ndarray  # [S, T]

    def index(self, day: str) -> int:
        return _hour(day) - self.first_hour

    def when(self, index: int) -> datetime:
        return datetime.fromtimestamp((self.first_hour + index) * 3600, UTC)


def _hour(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp()) // 3600


def _fetch(symbol: str, hour: int) -> list[list]:
    query = urlencode({"symbol": symbol, "interval": "1h", "startTime": hour * _HOUR_MS, "limit": _PAGE})
    with urlopen(f"{_URL}?{query}", timeout=30) as response:
        return json.load(response)


def download(symbol: str, first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
    """Hourly close and volume on a gapless grid. Exchange outages repeat the last known bar."""
    bars = np.full((2, last - first), np.nan)
    with ThreadPoolExecutor(8) as pool:
        for page in pool.map(lambda hour: _fetch(symbol, hour), range(first, last, _PAGE)):
            for row in page:
                i = row[0] // _HOUR_MS - first
                if 0 <= i < last - first:
                    bars[:, i] = float(row[4]), float(row[5])
    if np.isnan(bars[0, 0]):
        raise ValueError(f"{symbol} has no data at the start of the history; choose a later start")
    known = np.maximum.accumulate(np.where(np.isnan(bars[0]), 0, np.arange(last - first)))
    return bars[0, known], bars[1, known]


@lru_cache(maxsize=2)
def load_history(symbols: tuple[str, ...], start: str, folder: Path = DATA) -> History:
    """Downloads once, then works offline. Delete the files in `data/` to refresh them."""
    first, today = _hour(start), int(datetime.now(UTC).timestamp()) // 86400 * 24
    folder.mkdir(parents=True, exist_ok=True)
    closes, volumes = [], []
    for symbol in symbols:
        path = folder / f"{symbol}-1h-{start}.npz"
        if not path.exists():
            close, volume = download(symbol, first, today)
            np.savez_compressed(path, close=close, volume=volume)
        with np.load(path) as saved:
            closes.append(saved["close"])
            volumes.append(saved["volume"])
    bars = min(map(len, closes))  # files from different days end at different hours
    return History(symbols, first, np.stack([c[:bars] for c in closes]), np.stack([v[:bars] for v in volumes]))


class RealForge:
    """The decision at index t sees bars before t and is judged on the bars from t on."""

    def __init__(self, config: Config, fold: int, history: History | None = None):
        market = config.market
        self.config, self.generation = config, fold
        self.history = history or load_history(market.symbols, market.start)
        self.costs = Costs(market.fee_bps, market.slip_vol)
        log_price = np.log(self.history.close)
        self._returns = np.diff(log_price, axis=1, prepend=log_price[:, :1])
        self._volume = np.log(self.history.volume + 1e-9)
        length = market.fold_days * 24
        begin = self.history.index(market.judge_from) + fold * length
        self.judged = (begin, begin + length)
        if self.judged[1] > self._returns.shape[1]:
            raise EndOfHistory(f"fold {fold} would need prices up to {self.history.when(self.judged[1]):%Y-%m-%d}")
        # The last training decision has seen its whole future before the embargo begins.
        self.train_until = begin - market.embargo_days * 24 - HORIZON
        self._borders = cutoffs(snapshot(*self._past(*self._draw(self._stream(3), CALIBRATION))))

    def _stream(self, *key: int) -> np.random.Generator:
        return np.random.default_rng([self.config.seed, self.generation, *key])

    def _draw(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Coins and hours of n random training windows."""
        return rng.integers(0, len(self.history.symbols), n), rng.integers(HISTORY, self.train_until + 1, n)

    def _past(self, coins: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns and log volume of the bars before each decision."""
        where = [(c, slice(t - HISTORY, t)) for c, t in zip(coins, times, strict=True)]
        return np.stack([self._returns[w] for w in where]), np.stack([self._volume[w] for w in where])

    def train(self, step: int, n: int, futures: int | None = None) -> list[Task]:
        """Every moment has happened once, so there is one future, whatever is asked for."""
        rng = self._stream(1, step)
        coins, times = self._draw(rng, n)
        lost_rule = rng.random(n) < self.config.harness.compacted_rate
        return self._tasks(coins, times, lost_rule)

    def held_out(self, n: int) -> list[Task]:
        """Every coin at evenly spaced hours, so that the judged futures never overlap."""
        begin, end = self.judged
        moments = min(-(-n // len(self.history.symbols)), (end - begin) // HORIZON)
        times = np.linspace(begin, end - HORIZON, moments).astype(int)
        coins, times = (a.ravel() for a in np.meshgrid(np.arange(len(self.history.symbols)), times))
        return self._tasks(coins, times, np.zeros(len(times), bool))

    def exam(self, held_out: list[Task]) -> list[str]:
        """All judged days. Other borders, coins or numbers of windows do not make a used day new."""
        return [f"{self.history.when(hour):%Y-%m-%d}" for hour in range(*self.judged, 24)]

    def _tasks(self, coins: np.ndarray, times: np.ndarray, lost_rule: np.ndarray) -> list[Task]:
        past, volume = self._past(coins, times)
        seen = snapshot(past, volume)
        words = in_words(seen, self._borders)
        return [
            Task(
                id=f"{self.history.symbols[c]}-{t}",
                history=past[i],
                futures=self._returns[None, c, t : t + HORIZON],
                snapshot=seen[i],
                words=words[i],
                costs=self.costs,
                compacted=bool(lost_rule[i]),
                cluster=int(t),
                label=f"{self.history.symbols[c].removesuffix('USDT')}, {self.history.when(t):%d %b %Y %H:%M} UTC",
            )
            for i, (c, t) in enumerate(zip(coins.tolist(), times.tolist(), strict=True))
        ]

    def calendar(self) -> dict:
        """One year of days up to the end of the judged period, for the interface."""
        end = self.judged[1]
        days = min(_CALENDAR_DAYS, end // 24)
        begin = end - days * 24
        hourly = self._returns[0, begin:end].reshape(days, 24)
        starts = begin + 24 * np.arange(days)
        split = np.where(starts >= self.judged[0], 2, np.where(starts + 24 > self.train_until + HORIZON, 1, 0))
        return {
            "symbol": self.history.symbols[0].removesuffix("USDT"),
            "first": f"{self.history.when(begin):%Y-%m-%d}",
            "close": self.history.close[0, starts + 23],
            "change": hourly.sum(axis=1),
            "volatility": hourly.std(axis=1) * np.sqrt(24),
            "split": split,  # 0 train, 1 embargo, 2 judged
        }
