"""Regressions: what many would do in place of research.

The house model is one regression for all coins. It gives a strength to all laws at once, from the coins and months of the
lessons, and takes them to another coin as they are. Nothing is found out about that coin but how large its moves usually are.
It explains more than any list of laws that somebody finds with four months of one coin, so research has to start where it ends.

`own` is for markets of another kind, which the house model was not made for: another regression, from their own past.
"""

from __future__ import annotations

import numpy as np

from reflexive.research.laws import NAMES
from reflexive.research.steps import Workers
from reflexive.research.worlds import HOUSE, INFO, Library, World, density, fit, pull

_DOUBT = 0.01  # of all hours: keeps laws that say nearly the same from taking opposite sides
_DOUBTS = 1000 * 10 ** (np.arange(7) / 2)  # hours that the house model may be worth when markets learn from their own past


def prepare(workers: Workers, worlds: int = 640) -> None:
    """Fits it once, before the first run. All runs start from the same one."""
    if not HOUSE.exists():
        strengths = regression(workers, worlds, 0)
        HOUSE.parent.mkdir(parents=True, exist_ok=True)
        np.save(HOUSE, strengths)


def _level(world: World, coin: int, width: np.ndarray, hours: slice) -> float:
    """The usual size of moves, next to what the laws say."""
    on, level = world.traded[coin, hours], -0.4
    y, x = world.move[coin, hours][on], width[hours][on]
    for _ in range(8):
        level += pull(y * np.exp(-x - level)).mean()
    return level


def _sums(library: Library, number: int, seed: int, part: str, strengths: np.ndarray, square: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """How much every strength would have to change in one world, and how the laws go together there."""
    world, _ = library.draw(part, number, seed)
    asks, together = np.zeros(len(NAMES)), np.zeros((len(NAMES), len(NAMES))) if square else None
    for c, on in enumerate(world.traded):
        x = world.table[:, c]
        width = strengths.astype(np.float32) @ x
        level = _level(world, c, width, slice(None))
        asks += x[:, on] @ pull(world.move[c] * np.exp(-width - level))[on].astype(np.float32)
        if square:
            together += x[:, on] @ x[:, on].T
    return asks, together


def regression(workers: Workers, worlds: int, seed: int, doubt: float = _DOUBT) -> np.ndarray:
    strengths, inverse = np.zeros(len(NAMES)), None
    for turn in range(6):
        sums = workers.all(_sums, [(i, seed, "lessons", strengths, turn == 0) for i in range(worlds)])
        if turn == 0:
            together = sum(s for _, s in sums)
            inverse = np.linalg.inv(together + doubt * np.trace(together) / len(together) * np.eye(len(together)))
        strengths = strengths + inverse @ sum(a for a, _ in sums)
    return strengths


def explains(library: Library, number: int, seed: int, part: str) -> float:
    """What it explains in the months after, counted like `worlds.explained`."""
    world, _ = library.draw(part, number, seed)
    none, total, later = fit(world, []), 0.0, world.traded[:, world.past :]
    for c, on in enumerate(later):
        width = library.house @ world.table[:, c].astype(float)
        level = _level(world, c, width, slice(0, world.past))
        y = world.move[c, world.past :][on]
        total += (density(y, width[world.past :][on] + level) - density(y, none[-1])).sum()
    return float(total / later.sum() * 1000)


def _hours(world: World, some: slice) -> tuple[np.ndarray, np.ndarray]:
    on = world.traded[0, some]
    return world.table[:, 0, some][:, on].astype(float), world.move[0, some][on]


def _together(markets: list[tuple[np.ndarray, np.ndarray]], start: np.ndarray, doubt: float) -> tuple[np.ndarray, np.ndarray]:
    """The same strengths for some markets, each with its own usual size of moves. `start` counts as much as `doubt` hours."""
    laws, mark = len(start), np.eye(len(markets))
    full = [np.vstack([x, np.repeat(mark[:, [k]], len(y), axis=1)]) for k, (x, y) in enumerate(markets)]
    hold, first = np.append(np.full(laws, doubt), np.zeros(len(markets))), np.append(start, np.full(len(markets), -0.4))
    inverse, w = np.linalg.inv(INFO * sum(x @ x.T for x in full) + np.diag(hold)), first
    for _ in range(12):
        asks = sum(x @ pull(y * np.exp(-(w @ x))) for x, (_, y) in zip(full, markets, strict=True))
        w = w + inverse @ (asks - hold * (w - first))
    return w[:laws], w[laws:]


def own(library: Library, count: int, seed: int, part: str) -> list[float]:
    """One regression for all markets of a part, from their own past alone: the same months that a researcher reads. It starts
    from the house model, and the last month of that past decides how far it may leave it. The worlds must have the same
    months. Otherwise the past of one market would tell it about the later months of another."""
    worlds = [library.draw(part, number, seed)[0] for number in range(count)]
    if len({world.start for world in worlds}) > 1:
        raise ValueError(f"the worlds of {part!r} have different months")
    past = worlds[0].past
    cut = past * 3 // 4
    fits = [_together([_hours(w, slice(0, cut)) for w in worlds], library.house, doubt) for doubt in _DOUBTS]
    tries = [[density(y, strengths @ x + level).mean() for (x, y), level in zip((_hours(w, slice(cut, past)) for w in worlds), levels, strict=True)]
             for strengths, levels in fits]
    strengths, levels = _together([_hours(w, slice(0, past)) for w in worlds], library.house, _DOUBTS[np.mean(tries, axis=1).argmax()])
    explains = []
    for world, level in zip(worlds, levels, strict=True):
        x, y = _hours(world, slice(past, None))
        explains.append(float((density(y, strengths @ x + level) - density(y, fit(world, [])[-1])).mean() * 1000))
    return explains
