"""Regressions: what many would do in place of research.

The house model is one regression for all coins. It gives a strength to all laws at once, from the coins and months of the
lessons, and takes them to another coin as they are. Nothing is found out about that coin but how large its moves usually are.
It explains more than any list of laws that somebody finds with four months of one coin, so research has to start where it ends.

The wide regression does the same with everything that we can read, see sources.py. It came after the runs of the researcher, which
start from the house model. Everything about it was chosen on lessons and gate, and then it took the exam once.
`python -m reflexive.research.pooled` makes all of these numbers again.

`own` is for markets of another kind, which the house model was not made for: another regression, from their own past.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from reflexive.research import sources
from reflexive.research.laws import NAMES
from reflexive.research.steps import Workers
from reflexive.research.worlds import HOUSE, INFO, WIDE, Library, World, density, fit, pull
from reflexive.store import plain

TARGET = Path(__file__).parents[1] / "ui" / "recorded" / "regressions.json"

_DOUBT = 0.01  # of all hours: keeps laws that say nearly the same from taking opposite sides
_WIDE_DOUBT = 0.002  # of the hours that a reading speaks of: one hour of the week is rare, and a day of the Fed is rarer
_DOUBTS = 1000 * 10 ** (np.arange(7) / 2)  # hours that the house model may be worth when markets learn from their own past


def prepare(workers: Workers, worlds: int = 640) -> None:
    """Fits it once, before the first run. All runs start from the same one."""
    if not HOUSE.exists():
        strengths = regression(workers, worlds, 0)
        HOUSE.parent.mkdir(parents=True, exist_ok=True)
        np.save(HOUSE, strengths)


def usual_size(world: World, coin: int, width: np.ndarray, hours: slice) -> float:
    """The usual size of moves, next to what the laws say."""
    on, level = world.traded[coin, hours], -0.4
    y, x = world.move[coin, hours][on], width[hours][on]
    for _ in range(8):
        level += pull(y * np.exp(-x - level)).mean()
    return level


def _sums(library: Library, number: int, seed: int, part: str, strengths: np.ndarray, square: bool, wide: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """For several regressions at once: how much every strength would have to change in one world. And how the readings go together."""
    world, _ = library.draw(part, number, seed)
    table = library.everything(world) if wide else world.table
    asks, together = np.zeros(strengths.shape), np.zeros((len(table), len(table))) if square else None
    for c, on in enumerate(world.traded):
        x = table[:, c]
        for row, width in zip(asks, strengths.astype(np.float32) @ x, strict=True):
            level = usual_size(world, c, width, slice(None))
            row += x[:, on] @ pull(world.move[c] * np.exp(-width - level))[on].astype(np.float32)
        if square:
            together += x[:, on] @ x[:, on].T
    return asks, together


def regressions(workers: Workers, worlds: int, seed: int, sets: Sequence[np.ndarray], wide: bool) -> np.ndarray:
    """[sets, readings]: one regression for each set of readings, with zeros for what it does not read."""
    strengths, inverse = np.zeros((len(sets), len(NAMES) + len(sources.NAMES) * wide)), []
    for turn in range(6):
        sums = workers.all(_sums, [(i, seed, "lessons", strengths, turn == 0, wide) for i in range(worlds)])
        if turn == 0:
            together = sum(s for _, s in sums)
            for some in sets:
                square = together[np.ix_(some, some)]
                doubt = _WIDE_DOUBT * np.diag(square) if wide else np.full(len(square), _DOUBT * np.trace(square) / len(square))
                inverse.append(np.linalg.inv(square + np.diag(doubt)))
        for row, asks, some, solve in zip(strengths, sum(a for a, _ in sums), sets, inverse, strict=True):
            row[some] += solve @ asks[some]
    return strengths


def regression(workers: Workers, worlds: int, seed: int, wide: bool = False) -> np.ndarray:
    """The one that reads everything there is, or all laws."""
    return regressions(workers, worlds, seed, [np.arange(len(NAMES) + len(sources.NAMES) * wide)], wide)[0]


def _explained(world: World, table: np.ndarray, strengths: np.ndarray) -> float:
    """What it explains in the months after, counted like `worlds.explained`."""
    none, total, later = fit(world, []), 0.0, world.traded[:, world.past :]
    for c, on in enumerate(later):
        width = strengths @ table[:, c].astype(float)
        level = usual_size(world, c, width, slice(0, world.past))
        y = world.move[c, world.past :][on]
        total += (density(y, width[world.past :][on] + level) - density(y, none[-1])).sum()
    return float(total / later.sum() * 1000)


def explains(library: Library, number: int, seed: int, part: str) -> float:
    """What the house model explains in one world."""
    world, _ = library.draw(part, number, seed)
    return _explained(world, world.table, library.house)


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


def _each(library: Library, number: int, seed: int, part: str, strengths: np.ndarray) -> tuple[float, ...]:
    world, _ = library.draw(part, number, seed)
    table = library.everything(world)
    return world.moment, *(_explained(world, table, row) for row in strengths)


def compare(workers: Workers, part: str, count: int, seed: int, strengths: dict[str, np.ndarray], base: dict[str, str]) -> dict[str, dict]:
    """What several regressions explain in the same worlds, and how much more than the one that `base` names for each. The errors
    count pieces of two months, as coins move together."""
    moment, *rows = np.array(workers.all(_each, [(i, seed, part, np.array(list(strengths.values()))) for i in range(count)])).T
    _, piece, size = np.unique(moment, return_inverse=True, return_counts=True)
    by, value = lambda x: np.bincount(piece, x) / size, dict(zip(strengths, rows, strict=True))
    error = lambda x: float(by(x).std(ddof=1) / len(size) ** 0.5)  # noqa: E731
    more = {name: value[name] - value[other] for name, other in base.items()}
    return {name: {"explains": float(x.mean()), "error": error(x), **({
        "more": float(more[name].mean()), "more_error": error(more[name]), "better": int((by(more[name]) > 0).sum()), "pieces": len(size),
        "worlds": float(np.mean(more[name] > 0))} if name in more else {})} for name, x in value.items()}


def main() -> None:
    laws, every = np.arange(len(NAMES)), np.arange(len(NAMES) + len(sources.NAMES))
    places = {kind: every[len(NAMES) :][sources.part(kind)] for kind in sources.KINDS}
    sets = {"wide": every, "laws": laws, **{f"with {kind}": np.append(laws, some) for kind, some in places.items()},
            **{f"without {kind}": np.setdiff1d(every, some) for kind, some in places.items()}}
    with Workers(3) as workers:
        prepare(workers)
        fitted = dict(zip(sets, regressions(workers, 640, 0, list(sets.values()), wide=True), strict=True))
        if not WIDE.exists():
            np.save(WIDE, fitted["wide"])
        both = {"house": np.append(np.load(HOUSE), np.zeros(len(sources.NAMES))), "wide": np.load(WIDE)}
        base = {"wide": "house", **{name: "wide" if name.startswith("without") else "laws" for name in sets if name.startswith("with")}}
        found = {"gate": compare(workers, "gate", 160, 4, fitted | both, base), "exam": compare(workers, "exam", 80, 4, both, {"wide": "house"})}
    TARGET.write_text(json.dumps(plain(found), separators=(",", ":")) + "\n")
    for part, rows in found.items():
        for name, row in rows.items():
            more = f", {row['more']:+.1f} ± {row['more_error']:.1f}, better in {row['better']} of {row['pieces']} pieces of two months" if "more" in row else ""
            print(f"{part}: {name:26} {row['explains']:5.1f} ± {row['error']:.1f} nats per 1,000 hours{more}")


if __name__ == "__main__":
    main()
