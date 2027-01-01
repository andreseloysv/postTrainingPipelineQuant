"""Pieces of the real market to do research in, and what a law is worth there.

A world is a coin, four months of past and the four months after it. Somebody has already found some laws there. Name one more: its
strength is fitted on the past, and it earns what it explains in the months after, in nats per 1,000 hours, less the price that
every law costs. A law that is known already explains nothing new, so research gets harder with every find.

Four months are little on purpose. With a year of past the law that stands out most is the right one, and nobody needs experience:
a rule with one number did as well as all that could be learned. With two months it is the other way round, and who knows what
usually pays on other coins has no need to look. In between it takes both.

In some worlds the house model is known from the start: one regression for all coins, see pooled.py. Among these laws it leaves
nothing to find on another coin, and the right answer is none. What is left are laws that somebody has hidden, and markets that
are no coins.

The parts never meet. Lessons come from some of the coins and end before 2024. The gate looks at other coins, up to May 2025.
The exam looks at coins that neither has seen, from June 2025 on, after the language model was published. One more exam looks at
markets of another kind: shares, metals, energy and funds, which the same exchange has traded around the clock since 2026.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path

import numpy as np

from reflexive.market import archive
from reflexive.research import laws, sources
from reflexive.research.laws import MONTH, NAMES, PLACE

HOUSE, WIDE = Path("data/house.npy"), Path("data/wide.npy")  # the strengths of the two regressions, see pooled.py
PRICE = 1.0  # what a law has to explain before it is worth having; about what the luckiest of 200 false ones seems to explain
_TAILS = 3.0  # a Student t with three degrees of freedom: crashes are part of the market
INFO = 2 * _TAILS / (_TAILS + 3)  # what one hour can tell about the size of moves
_DOUBT = 400.0  # hours of doubt: a strength fitted on little data is made smaller


def hour(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp()) // 3600


@dataclass(frozen=True)
class Part:
    """Which markets, and between which days the months to judge must lie."""

    groups: tuple[int, int]  # of ten
    first: str
    last: str
    shares: bool = False  # markets of the other kind
    alone: bool = False  # one world for every market, its latest months
    warm: int = 2 * MONTH
    past: int = 2920
    future: int = 2920
    least: int = MONTH  # hours of the future that must be there


PARTS = {
    "lessons": Part((0, 6), "2021-01-01", "2024-01-01"),
    "gate": Part((6, 8), "2024-01-01", "2025-06-01"),
    "exam": Part((8, 10), "2025-06-01", "2026-12-01"),
    # None of these markets is a year old, so there are two months to judge. The same months of coins that nobody has seen either
    # show what that alone changes.
    "shares": Part((0, 10), "2026-06-01", "2026-12-01", True, True, MONTH, 2920, 1460),
    "coins, same months": Part((8, 10), "2026-06-01", "2026-12-01", False, True, MONTH, 2920, 1460),
}


def part_of(name: str) -> Part:
    """One of PARTS. Or "from 2027-01": all coins that were traded until then, and four months to judge, even if none of them has
    happened yet. See forward.py."""
    if name in PARTS:
        return PARTS[name]
    now, future = hour(f"{name.removeprefix('from ')}-01") - 1, 124 * 24
    first, last = (str(np.datetime64(at, "h")) for at in (now, now + future))
    return Part((0, 10), first, last, alone=True, future=future, least=0)


def group(coin: str) -> int:
    """One of ten, by the name alone."""
    return hashlib.sha256(coin.encode()).digest()[0] % 10


@dataclass(frozen=True)
class World:
    coins: tuple[str, ...]
    start: int  # hours since 1970: where the past begins
    past: int  # hours to learn from; the rest is there to judge
    table: np.ndarray  # [laws, coins, hours]: what every law reads
    move: np.ndarray  # [coins, hours]: the move of the hour after it, in units of the usual one
    traded: np.ndarray  # [coins, hours]: whether the hour after it counts. Trading may pause, and a coin may be removed
    house: bool = False  # the house model is known, and moves are measured in what it expects
    planted: tuple[tuple[str, float], ...] = ()  # laws that nobody found in the market: somebody put them there
    shuffled: bool = False  # the same hours in another order: no law can be true

    @property
    def moment(self) -> int:
        """Worlds whose months to judge begin in the same two months count as one observation."""
        return (self.start + self.past) // 1460


@dataclass(frozen=True)
class Offers:
    """What every law would bring as the next one."""

    pays: np.ndarray  # in the months after, less its price
    seems: np.ndarray  # the same on the past, where its strength was fitted
    clear: np.ndarray  # how clearly the past asks for it: a t-value with the sign of the law


@dataclass
class Library:
    """The archive in memory."""

    coins: dict[str, archive.Coin] = field(default_factory=dict)
    shares: dict[str, archive.Coin] = field(default_factory=dict)
    months: tuple[str, ...] = ()  # later ones, to be added to the coins of the archive

    def __post_init__(self):
        if not self.coins:
            self.coins = {n: archive.grown(archive.load(n, archive.COINS), self.months) for n in archive.stored(archive.COINS)}
            self.shares = {n: archive.load(n, archive.SHARES) for n in archive.stored(archive.SHARES)}
        if not self.coins:
            raise ValueError("there are no prices yet: python -m reflexive.market.archive downloads them, about 700 MB")
        self.crowd = laws.crowd(list(self.coins.values()))
        self._ready: dict[tuple[str, int], np.ndarray] = {}

    @cached_property
    def house(self) -> np.ndarray:
        return np.load(HOUSE)

    @cached_property
    def wide(self) -> np.ndarray:
        return np.load(WIDE)

    @cached_property
    def rates(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {name: archive.rates(name, self.months) for name in self.coins}

    @cached_property
    def everybody(self) -> np.ndarray:
        """The mean funding rate of all coins for every hour of the crowd."""
        first, many = self.crowd.first_hour, len(self.crowd.move)
        total, count = np.zeros(many), np.zeros(many)
        for name, coin in self.coins.items():
            paid = sources.rate(*self.rates[name], coin.first_hour + np.arange(len(coin.close)))
            here, some = slice(coin.first_hour - first, coin.first_hour - first + len(paid)), laws.counts(coin) & ~np.isnan(paid)
            total[here] += np.where(some, paid.clip(-0.005, 0.005), 0)
            count[here] += some
        return np.where(count > 0, total / np.maximum(count, 1), sources.USUAL_RATE)

    def everything(self, world: World) -> np.ndarray:
        """[laws and the readings of sources.py, coins, hours]: what the wide regression reads, hour by hour like `world.table`."""
        hours = world.move.shape[1]
        return np.concatenate([world.table, np.stack([self._sources(name, world.start, hours) for name in world.coins], axis=1)])

    def _sources(self, name: str, start: int, hours: int) -> np.ndarray:
        coin = self.coins[name] if name in self.coins else self.shares[name]
        a, b = max(start - 4 * MONTH - coin.first_hour, 0), min(start + hours - coin.first_hour, len(coin.close))
        cut = _cut(coin, a, b)
        at = cut.first_hour + np.arange(b - a)
        paid = sources.rate(*self.rates.get(name, (np.zeros(0, int), np.zeros(0))), at)
        rows = [sources.week(at + 1), sources.funding(paid, self.everybody[at - self.crowd.first_hour]), sources.news(at + 1),
                sources.memory(cut, laws.series(cut), self.crowd, coin.first_hour)]
        return _fill(np.concatenate(rows)[:, start - cut.first_hour :], hours)

    def _markets(self, where: Part) -> dict[str, archive.Coin]:
        some = self.shares if where.shares else self.coins
        return {name: coin for name, coin in some.items() if where.groups[0] <= group(name) < where.groups[1]}

    def _usable(self, name: str, coin: archive.Coin, where: Part) -> np.ndarray:
        """Per hour: was the coin there for all of the past, and was it really traded all that time?"""
        if (name, where.past) not in self._ready:
            over = lambda x: laws.mean(x.astype(float), where.past)  # noqa: E731
            quiet = np.diff(coin.close, prepend=coin.close[:1]) == 0
            good = (over(coin.turnover) * 24 > 1e6) & (over(quiet) < 0.05) & (coin.turnover > 0)
            good[: where.warm + where.past] = False
            self._ready[name, where.past] = good
        return self._ready[name, where.past]

    def _there(self, now: int, where: Part) -> list[str]:
        """Who can be had at this hour. The past decides, also about those who will leave. But with less than a month to go there
        is nothing to judge."""
        ages = {name: (coin, now - coin.first_hour) for name, coin in self._markets(where).items()}
        return [n for n, (coin, at) in ages.items() if 0 < at < len(coin.close) - where.least and self._usable(n, coin, where)[at]]

    def alone(self, part: str) -> list[str]:
        """The markets of a part in which every market is a world."""
        where = part_of(part)
        return self._there(hour(where.last) - where.future, where)

    def draw(self, part: str, number: int, seed: int) -> tuple[World, np.random.Generator]:
        """A world of a part, and the random numbers that belong to it, so that no world depends on the others."""
        where, rng = part_of(part), np.random.default_rng([seed, number, [*PARTS, part].index(part)])
        if where.alone:
            return self.world(part, (self.alone(part)[number],), hour(where.last) - where.future - where.past), rng
        while True:
            now = int(rng.integers(hour(where.first), hour(where.last) - where.future + 1))
            if there := self._there(now, where):
                return self.world(part, (str(rng.choice(there)),), now - where.past), rng

    def world(self, part: str, coins: tuple[str, ...], start: int, planted: dict[str, float] | None = None) -> World:
        """Several coins share the strength of every law. `planted` laws act on the prices themselves, and everything that is
        read from prices follows. They must not read prices: then what they say stays what it was."""
        where, tables, moves, traded = part_of(part), [], [], []
        warm, whole = where.warm, where.past + where.future
        for name in coins:
            coin = (self.shares if where.shares else self.coins)[name]
            a = start - warm - coin.first_hour
            b = min(a + warm + whole + 1, len(coin.close))
            cut = _cut(coin, a, b)
            one = laws.series(cut)
            table = laws.table(one, self.crowd)
            if planted:
                push = sum(strength * table[PLACE[law]].astype(float) for law, strength in planted.items())
                one = laws.series(cut, np.concatenate([[0.0], push[:-1]]))
                before, table = table, laws.table(one, self.crowd)
                for law in planted:
                    if not np.allclose(before[PLACE[law]], table[PLACE[law]], atol=1e-3):
                        raise ValueError(f"{law} reads prices and cannot be planted into them")
            moves.append(_fill(one.raw[warm + 1 :] / one.risk[warm:-1], whole))
            tables.append(_fill(table[:, warm:-1], whole))
            busy = cut.turnover > 0
            traded.append(_fill(busy[warm + 1 :] & busy[warm:-1], whole))
        return World(coins, start, where.past, np.stack(tables, axis=1), np.stack(moves), np.stack(traded), planted=tuple((planted or {}).items()))


def _cut(coin: archive.Coin, a: int, b: int) -> archive.Coin:
    return replace(coin, first_hour=coin.first_hour + a, **{column: getattr(coin, column)[a:b] for column in archive.COLUMNS})


def _fill(x: np.ndarray, hours: int) -> np.ndarray:
    """Zeros where a coin is gone. Nobody reads them."""
    missing = hours - x.shape[-1]
    return np.pad(x, [*[(0, 0)] * (x.ndim - 1), (0, missing)]) if missing else x


def start_from(world: World, house: np.ndarray) -> World:
    """What the house model says is known. A law only counts for what it explains on top."""
    expects = np.exp(house.astype(np.float32) @ world.table.reshape(len(house), -1)).reshape(world.move.shape)
    return replace(world, move=world.move / expects, house=True)


def invent(world: World, planted: dict[str, float]) -> World:
    """Laws that act on the moves to be explained and leave what is read as it was. Any law can be planted this way."""
    push = sum(strength * world.table[PLACE[law]].astype(float) for law, strength in planted.items())
    return replace(world, move=world.move * np.exp(push), planted=tuple(planted.items()))


def shuffle(world: World, rng: np.random.Generator) -> World:
    """Cuts the moves into pieces of a week or so and puts them together in another order."""
    together = world.traded.all(axis=0)
    hours = np.flatnonzero(together)
    ends = np.cumsum(rng.integers(150, 250, len(hours) // 150 + 1))
    pieces = np.split(hours, ends[ends < len(hours)])
    move = np.zeros_like(world.move)
    move[:, hours] = world.move[:, np.concatenate([pieces[i] for i in rng.permutation(len(pieces))])]
    return replace(world, move=move, traded=np.tile(together, (len(world.coins), 1)), shuffled=True)


def pull(u: np.ndarray) -> np.ndarray:
    """How much more the size of a move asks for than was expected."""
    return -1 + (_TAILS + 1) * u * u / (_TAILS + u * u)


def fit(world: World, known: list[int]) -> np.ndarray:
    """The strengths of the known laws and the usual size of moves, all fitted together on the past."""
    past, on = world.past, world.traded[:, : world.past]
    X = np.concatenate([np.vstack([world.table[known, c, :past], np.ones(past, np.float32)])[:, on[c]] for c in range(len(on))], axis=1)
    y, w = world.move[:, :past][on], np.zeros(len(known) + 1)
    w[-1] = -0.4
    H = np.linalg.inv((X @ X.T).astype(float) * INFO + 50 * np.eye(len(X)))
    for _ in range(6):
        w += H @ (X @ pull(y * np.exp(-(w.astype(np.float32) @ X))).astype(np.float32))
    return w


def offers(world: World, known: list[int]) -> Offers:
    """In a shuffled world every law is false, so it earns nothing but by luck. There it gets what it earns on average."""
    w, many, past = fit(world, known), len(NAMES), world.past
    old, size, new, later = np.zeros(many), np.zeros(many), np.zeros(many), np.zeros(many)
    for c, on in enumerate(world.traded):
        width = w[:-1].astype(np.float32) @ world.table[known, c] + w[-1]
        asks = pull(world.move[c] * np.exp(-width)).astype(np.float32)
        x = world.table[:, c] * on
        old += x[:, :past] @ asks[:past]
        new += x[:, past:] @ asks[past:]
        size += np.einsum("ij,ij->i", x[:, :past], x[:, :past])  # all hours: a clock repeats, and a sample of them would fool it
        later += np.einsum("ij,ij->i", x[:, past:], x[:, past:])
    strength = old / (size * INFO + _DOUBT)
    if world.shuffled:
        new = np.zeros(many)
    pays = (strength * new - strength**2 * later * INFO / 2) / max(world.traded[:, past:].sum(), 1) * 1000 - PRICE
    seems = strength * old / 2 / world.traded[:, :past].sum() * 1000 - PRICE
    pays[known] = seems[known] = -PRICE  # a law that is known adds nothing and still has its price
    return Offers(pays, seems, old / np.sqrt(np.maximum(size, 1) * INFO))


def explained(world: World, known: list[int]) -> float:
    """What a list of laws explains in the months after, against a description without laws. Exact, without prices."""
    w, none, total, later = fit(world, known), fit(world, []), 0.0, world.traded[:, world.past :]
    for c, on in enumerate(later):
        y = world.move[c, world.past :][on]
        width = w[:-1] @ world.table[known, c, world.past :][:, on].astype(float) + w[-1]
        total += (density(y, width) - density(y, none[-1])).sum()
    return float(total / later.sum() * 1000)


def density(y: np.ndarray, width: np.ndarray | float) -> np.ndarray:
    u = y * np.exp(-width)
    return -width - (_TAILS + 1) / 2 * np.log1p(u * u / _TAILS)
