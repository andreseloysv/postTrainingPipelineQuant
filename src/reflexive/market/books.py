"""Coins against each other: what is left of a larger real market when the market itself is taken out.

One coin has no direction that could be learned here. Many coins might: a book buys the tenth of all coins that one signal puts
first and sells the tenth that it puts last, with the same money on both sides, every day at midnight UTC. The coins of a day are
those that could be known then: listed for 60 days, at least 2 million dollars a day over the last month, one of the 150 most traded.
Coins that were removed later are in, and close at their last price.

Every trade costs 0.10% of its money, half for the fee and half for a worse price, which is an assumption. What longs and shorts
paid each other is in, as it was. Choosing and judging are apart: the five books that were best from 2021 to 2023 are the ones to
be judged on everything after. This is a simulation on past prices and no advice. `python -m reflexive.market.books` prints it.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from reflexive.market import archive

COST = 0.0010  # of the money that is bought or sold
FIRST = "2020-06-01"
CHOSEN = ("2021-01-01", "2024-01-01")  # the books are chosen on the days between
SIDE, MOST, LEAST, AGE = 0.1, 150, 2e6, 60  # share of the coins on a side; how many coins, how busy and how old
HOLDS = (1, 7, 28)  # days


def day(text: str) -> int:
    """Days since 1970."""
    return int(np.datetime64(text, "D").astype(int))


@dataclass(frozen=True)
class Days:
    """Every coin day by day. Not a number where it was not traded."""

    names: list[str]
    first: int  # days since 1970
    close: np.ndarray  # [coins, days], at the end of the day
    high: np.ndarray
    turnover: np.ndarray
    bought: np.ndarray
    funding: np.ndarray  # what a long position pays from the end of this day to the end of the next one

    @property
    def date(self) -> np.ndarray:
        return self.first + np.arange(self.close.shape[1])


def load(months: Iterable[str] = ()) -> Days:
    """From the archive, with the later `months` if they are stored."""
    months, first, rows = tuple(months), day(FIRST), {}
    for folder in (archive.COINS, archive.YOUNG):
        for name in archive.stored(folder):
            coin = archive.grown(archive.load(name, folder), months)
            skip = -coin.first_hour % 24  # from its first midnight on
            whole = (len(coin.close) - skip) // 24
            hours = lambda x, skip=skip, whole=whole: x[skip : skip + whole * 24].reshape(whole, 24)  # noqa: E731
            start = (coin.first_hour + skip) // 24 - first
            rows[name] = start, np.stack([hours(coin.close)[:, -1], hours(coin.high).max(1), hours(coin.turnover).sum(1), hours(coin.bought).sum(1)])
    names, length = sorted(rows), max(start + some.shape[1] for start, some in rows.values())
    table, paid = np.full((4, len(names), length), np.nan), np.zeros((len(names), length))
    for i, name in enumerate(names):
        start, some = rows[name]
        before = max(0, -start)
        table[:, i, start + before : start + some.shape[1]] = some[:, before:]
        settled, rate = archive.rates(name, months)
        at = (settled - 1) // 24 - 1 - first  # what is settled at midnight belongs to the day that ends there
        good = (at >= 0) & (at < length)
        np.add.at(paid[i], at[good], rate[good])
    close, high, turnover, bought = table
    close[~(turnover > 0)] = np.nan  # a pause, or the end of a coin
    return Days(names, first, close, high, turnover, bought, paid)


def back(x: np.ndarray, days: int) -> np.ndarray:
    """Mean over the last days, this one included. What is missing counts as nothing."""
    total = np.nancumsum(x, axis=1)
    out = total.copy()
    out[:, days:] -= total[:, :-days]
    return out / days


def tradable(d: Days) -> np.ndarray:
    """[coins, days]: who can be in a book at the end of a day, by what was known then."""
    there, busy = ~np.isnan(d.close), back(np.nan_to_num(d.turnover), 30)
    some = there & (np.cumsum(there, axis=1) > AGE) & (busy > LEAST)
    return some & (np.where(some, busy, -1).argsort(axis=0)[::-1].argsort(axis=0) < MOST)


def signals(d: Days) -> dict[str, np.ndarray]:
    """[coins, days] each: simple things that many have tried. The book buys where they are high and sells where they are low."""
    price, busy = np.log(d.close), np.nan_to_num(d.turnover)
    move = np.nan_to_num(np.diff(price, axis=1, prepend=np.nan))
    risk, month = np.sqrt(back(move**2, 30)) + 1e-6, back(busy, 30)
    out = {}
    for n in (1, 3, 7, 14, 28, 56):
        trend = back(move, n) * n
        out |= {f"trend, {n} days": trend, f"trend, {n} days, per risk": trend / (risk * n**0.5)}
    high = np.pad(np.nan_to_num(np.log(d.high), nan=-99), ((0, 0), (55, 0)), constant_values=-99)
    highest = np.lib.stride_tricks.sliding_window_view(high, 56, axis=1).max(axis=2)
    eager = lambda n: back(np.nan_to_num(d.bought), n) / (back(busy, n) + 1)  # noqa: E731
    return out | {
        "little risk": -risk, "few trades against the month": -back(busy, 3) / (month + 1),
        "eager buyers, 3 days": eager(3), "eager buyers, 14 days": eager(14), "near its high of 56 days": price - highest,
        "large coins": month, "old coins": np.cumsum(~np.isnan(d.close), axis=1).astype(float), "far behind the market, 7 days": -back(move, 7) * 7,
    }


def book(signal: np.ndarray, can: np.ndarray) -> np.ndarray:
    """[coins, days]: the money on every coin after the close of a day, one unit on each side."""
    weight = np.zeros_like(signal)
    for t in range(AGE, signal.shape[1]):
        who = np.flatnonzero(can[:, t] & np.isfinite(signal[:, t]))
        if len(who) >= 30:
            order, n = who[np.argsort(signal[who, t], kind="stable")], max(3, int(len(who) * SIDE))
            weight[order[-n:], t], weight[order[:n], t] = 1 / n, -1 / n
    return weight


def earn(d: Days, weight: np.ndarray, hold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """From the end of every day to the end of the next one, as shares of the money on one side: what the prices brought, how much
    was traded, and what was paid as funding. Each day's book is held for `hold` days, so that many are open at a time."""
    held, there = back(weight, hold), ~np.isnan(d.close)
    held[~there] = 0
    change = np.nan_to_num(np.expm1(np.diff(np.log(d.close), axis=1, append=np.nan)))
    return (held * change).sum(0), np.abs(np.diff(held, axis=1, prepend=0)).sum(0), (held * d.funding).sum(0)


def net(d: Days, weight: np.ndarray, hold: int) -> np.ndarray:
    gross, traded, paid = earn(d, weight, hold)
    return gross - COST * traded - paid


def every(d: Days) -> dict[tuple[str, int], np.ndarray]:
    """What all books earned after costs, day by day."""
    can = tradable(d)
    weights = {name: book(signal, can) for name, signal in signals(d).items()}
    return {(name, hold): net(d, weight, hold) for name, weight in weights.items() for hold in HOLDS}


def between(d: Days, first: str, last: str) -> np.ndarray:
    """The days whose end lies in this stretch. The last day that is stored has no next one yet."""
    return (d.date >= day(first)) & (d.date < min(day(last), d.date[-1]))


def days_of(d: Days, month: str) -> np.ndarray:
    """From the end of the day before a month to the end of its last day."""
    first = np.datetime64(month, "M")
    return (d.date >= day(f"{first}-01") - 1) & (d.date < day(f"{first + np.timedelta64(1, 'M')}-01") - 1)


def sharpe(x: np.ndarray) -> float:
    return float(x.mean() / x.std() * 365**0.5)


def year(x: np.ndarray) -> tuple[float, float]:
    """Percent a year, with an error from blocks of 30 days."""
    blocks = np.array([some.mean() for some in np.array_split(x, len(x) // 30)])
    return float(x.mean() * 36500), float(blocks.std(ddof=1) / len(blocks) ** 0.5 * 36500)


def best(d: Days, books: dict[tuple[str, int], np.ndarray], count: int = 5) -> list[tuple[str, int]]:
    """The books that did best on the years that are there for choosing."""
    then = between(d, *CHOSEN)
    return sorted(books, key=lambda key: -sharpe(books[key][then]))[:count]


def main(months: list[str]) -> None:
    d = load(months)
    books = every(d)
    chosen = best(d, books)
    mix, end = np.mean([books[key] for key in chosen], axis=0), "2026-11-30"  # what came later was not there when this was made
    before, after = between(d, *CHOSEN), between(d, CHOSEN[1], end)
    print(f"{len(d.names)} coins, {tradable(d)[:, after].sum(0).mean():.0f} of them in reach on a day; {len(books)} books")
    print(f"{'percent a year after costs and funding':46}{'2021 to 2023':>16}{'2024 to November 2026':>24}")
    for key in [*chosen, None]:
        x = mix if key is None else books[key]
        cells = [f"{'%.0f ± %.0f (%+.1f)' % (*year(x[some]), sharpe(x[some]))}" for some in (before, after)]
        print(f"{'the five together' if key is None else f'{key[0]}, held {key[1]} days':46}{cells[0]:>16}{cells[1]:>24}")
    later = np.array([x[after].mean() * 36500 for x in books.values()])
    print(f"all {len(books)} books after 2023: {later.mean():+.0f} on average, {np.mean(later > 0):.0%} of them above zero")
    by_month = np.array([some.sum() * 100 for some in np.array_split(mix[after], after.sum() // 30)])
    print(f"30 days of the five: {by_month.mean():+.1f}% on average with a spread of {by_month.std(ddof=1):.1f}, {np.mean(by_month < 0):.0%} of them lose; "
          f"bitcoin alone {year(np.nan_to_num(np.expm1(np.diff(np.log(d.close[d.names.index('BTCUSDT')]), append=np.nan)))[after])[0]:+.0f} a year")
    for month in months:
        some = days_of(d, month)
        print(f"{month}, {some.sum()} days: {mix[some].sum() * 100:+.1f}%")


if __name__ == "__main__":
    main(sys.argv[1:])
