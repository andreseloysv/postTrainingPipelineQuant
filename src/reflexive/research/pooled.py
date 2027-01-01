"""The house model: one regression for all coins. What many would do in place of research.

It gives a strength to all laws at once, from the coins and months of the lessons, and takes them to another coin as they are.
Nothing is found out about that coin but how large its moves usually are. It explains more than any list of laws that somebody
finds with four months of one coin, so research has to start where it ends.
"""

from __future__ import annotations

import numpy as np

from reflexive.research.laws import NAMES
from reflexive.research.steps import Workers
from reflexive.research.worlds import HOUSE, Library, World, density, fit, pull

_DOUBT = 0.01  # of all hours: keeps laws that say nearly the same from taking opposite sides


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
