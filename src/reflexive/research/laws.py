"""What a law of the market can read.

A law says what the size of a coin's next hourly move depends on: a quantity, the span it is measured over, and a use. "Its
turnover, day, plain" reads how busy the coin was over the last day. Either way means that only the distance from the usual
counts, not the side. Five more laws read the clock. Every law is read in units of its own last month, so the strength that is
fitted to it means the same for bitcoin and for a coin that few people trade.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from reflexive.market.archive import Coin

MONTH, WEEK = 720, 168
SPANS = {"hours": 3, "half day": 12, "day": 24, "three days": 72, "week": WEEK, "two weeks": 336}
USES = ("plain", "either way")
CLOCKS = ("morning against evening", "night against day", "twice a day", "weekend", "Monday")
# The columns that arrive later: no lesson mentions them, see notes.py
ORDER_FLOW = ("number of its trades", "size of its trades", "eager buyers", "eager buyers of all coins")
TURNOVER = ("its turnover", "rise in turnover", "turnover with moves", "turnover of all coins")
PRICES = ("size of its moves", "spread of its moves", "its trend", "height of its bars", "rise in move size",
          "size of all moves", "trend of all coins", "gap between coins", "size of bitcoin's moves")
QUANTITIES = PRICES + TURNOVER + ORDER_FLOW
NAMES = tuple(f"{q}, {s}, {u}" for q in QUANTITIES for s in SPANS for u in USES) + tuple(f"the clock, {c}" for c in CLOCKS)
PLACE = {name: i for i, name in enumerate(NAMES)}


def quantity(name: str) -> str:
    """What a law reads. Every clock is a quantity of its own."""
    return name if name.startswith("the clock") else name.split(", ")[0]


# Laws that do not look at prices. Somebody can put them into real prices, and what they say stays what it was.
BLIND = tuple(n for n in NAMES if n.startswith("the clock") or quantity(n) in (*TURNOVER, *ORDER_FLOW) and quantity(n) != "turnover with moves")


def mean(x: np.ndarray, hours: int) -> np.ndarray:
    """Over the last hours, this one included. The first values lean on fewer hours than they should."""
    total = np.cumsum(x, axis=-1)
    total[..., hours:] -= total[..., :-hours].copy()
    return total / hours


def spread(x: np.ndarray, hours: int) -> np.ndarray:
    m = mean(x, hours)
    return np.sqrt(np.maximum(mean(x * x, hours) - m * m, 1e-12))


def _together(x: np.ndarray, y: np.ndarray, hours: int) -> np.ndarray:
    both = mean(x * y, hours) - mean(x, hours) * mean(y, hours)
    return (both / (spread(x, hours) * spread(y, hours) + 1e-6)).clip(-1, 1)


def usual(x: np.ndarray) -> np.ndarray:
    """In units of the last month."""
    return ((x - mean(x, MONTH)) / (spread(x, MONTH) + 1e-6)).clip(-3, 3)


@dataclass(frozen=True)
class Series:
    """One coin hour by hour, everything in units that are usual for it."""

    first_hour: int
    raw: np.ndarray  # the move of the hour itself
    risk: np.ndarray  # the usual size of its moves over the last month
    move: np.ndarray
    size: np.ndarray
    height: np.ndarray
    turnover: np.ndarray
    trades: np.ndarray
    ticket: np.ndarray
    eager: np.ndarray


@dataclass(frozen=True)
class Crowd:
    """All coins together, hour by hour."""

    first_hour: int
    move: np.ndarray
    size: np.ndarray
    gap: np.ndarray
    turnover: np.ndarray
    eager: np.ndarray
    bitcoin: np.ndarray


def series(coin: Coin, stretch: np.ndarray | None = None) -> Series:
    """`stretch` makes every hourly move larger or smaller, as if the market had obeyed one more law."""
    price = np.log(coin.close)
    move = np.diff(price, prepend=price[:1])
    height = (coin.high - coin.low) / coin.close
    if stretch is not None:
        move, height = move * np.exp(stretch), height * np.exp(stretch)
    risk = np.sqrt(mean(move * move, MONTH)) + 1e-9
    against_week = lambda x: (x - mean(x, WEEK)).clip(-4, 4)  # noqa: E731
    turnover, trades = np.log(coin.turnover.astype(float) + 1), np.log(coin.trades.astype(float) + 1)
    return Series(
        coin.first_hour, move, risk, (move / risk).clip(-8, 8), np.log(np.abs(move / risk) + 0.1), np.log(height / risk + 0.1),
        against_week(turnover), against_week(trades), against_week(turnover - trades),
        np.where(coin.turnover > 0, coin.bought / np.maximum(coin.turnover, 1e-9) - 0.5, 0).clip(-0.5, 0.5),
    )


def _readings(one: Series, crowd: Crowd) -> dict[str, Callable[[int], np.ndarray]]:
    """What every quantity says over a span. The crowd is cut to the hours of the coin."""
    at = one.first_hour - crowd.first_hour
    of = lambda x: x[at : at + len(one.move)]  # noqa: E731
    over = lambda x: lambda hours: mean(x, hours)  # noqa: E731
    rise = lambda x: lambda hours: mean(x, max(hours // 3, 1)) - mean(x, hours)  # noqa: E731
    return {
        "size of its moves": over(one.size),
        "spread of its moves": lambda hours: spread(one.move, hours),
        "its trend": over(one.move),
        "height of its bars": over(one.height),
        "rise in move size": rise(one.size),
        "size of all moves": over(of(crowd.size)),
        "trend of all coins": over(of(crowd.move)),
        "gap between coins": over(of(crowd.gap)),
        "size of bitcoin's moves": over(of(crowd.bitcoin)),
        "its turnover": over(one.turnover),
        "rise in turnover": rise(one.turnover),
        "turnover with moves": lambda hours: _together(one.size, one.turnover, max(hours, 12)),
        "turnover of all coins": over(of(crowd.turnover)),
        "number of its trades": over(one.trades),
        "size of its trades": over(one.ticket),
        "eager buyers": over(one.eager),
        "eager buyers of all coins": over(of(crowd.eager)),
    }


def clocks(hours: np.ndarray) -> np.ndarray:
    """[clocks, hours]: what they read at these hours since 1970, UTC."""
    turn, day = 2 * np.pi * (hours % 24) / 24, (hours // 24 + 3) % 7  # 0 is Monday
    return np.stack([np.cos(turn), np.sin(turn), np.cos(2 * turn) * 1.4, (day >= 5) * 2.2 - 0.63, (day == 0) * 2.8 - 0.4])


def table(one: Series, crowd: Crowd) -> np.ndarray:
    """[laws, hours]: what every law reads after an hour. The clocks tell the hour that comes next, the one to forecast."""
    out = np.empty((len(NAMES), len(one.move)), np.float32)
    row = 0
    for read in _readings(one, crowd).values():
        for hours in SPANS.values():
            x = usual(read(hours))
            out[row], out[row + 1] = x, usual(np.abs(x))
            row += 2
    out[row:] = clocks(one.first_hour + 1 + np.arange(len(one.move)))
    return out


def counts(coin: Coin) -> np.ndarray:
    """Per hour: does the coin belong to the crowd? From two months after it was listed, while it is traded, in months with a
    million a day."""
    some = (mean(coin.turnover.astype(float), MONTH) * 24 > 1e6) & (coin.turnover > 0)
    some[: 2 * MONTH] = False
    return some


def crowd(coins: list[Coin]) -> Crowd:
    """Every coin that counts does so alike."""
    first, last = min(c.first_hour for c in coins), max(c.first_hour + len(c.close) for c in coins)
    sums, count = np.zeros((5, last - first)), np.zeros(last - first)
    bitcoin = np.full(last - first, np.log(0.1))
    for coin in coins:
        one, at = series(coin), coin.first_hour - first
        here, some = slice(at, at + len(coin.close)), counts(coin)
        for i, x in enumerate((one.move, one.size, one.move**2, one.turnover, one.eager)):
            sums[i, here] += np.where(some, x, 0)
        count[here] += some
        if coin.name == "BTCUSDT":
            bitcoin[here] = one.size
    move, size, square, busy, eager = sums / np.maximum(count, 1)
    gap = np.log(np.sqrt(np.maximum(square - move**2, 0)) + 0.1)
    return Crowd(first, *(x.astype(np.float32) for x in (move, size, gap, busy, eager, bitcoin)))
