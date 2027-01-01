"""Research steps: somebody stands in a world, knows some laws and has to name the next one."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from reflexive.research.laws import BLIND, CLOCKS, NAMES, ORDER_FLOW, PLACE, QUANTITIES, quantity
from reflexive.research.worlds import Library, World, explained, invent, offers, shuffle

DEPTH = 8  # laws that a programme may have at most; on real prices four or five pay
NONE = len(NAMES)  # to name no law: costs nothing, explains nothing
SHOWN = ("hours", "day", "week")  # the spans that the notes speak of, and whether either side counts over a day
LINES = (*QUANTITIES, *(f"the clock, {c}" for c in CLOCKS))
OF = np.array([LINES.index(quantity(name)) for name in NAMES])  # the line that a law belongs to
PLOTS = np.array([
    [PLACE[line]] * 4 if line.startswith("the clock") else [*(PLACE[f"{line}, {s}, plain"] for s in SHOWN), PLACE[f"{line}, day, either way"]]
    for line in LINES
])
LEVELS = 9
_CUTS = 3 * 1.55 ** np.arange(LEVELS)  # t-values from 3 to 100


@dataclass(frozen=True)
class Step:
    """What is known, what the past says, and what every law would bring."""

    coins: tuple[str, ...]
    start: int
    moment: int
    known: tuple[int, ...]
    there: np.ndarray  # [lines]: what can be read in this world
    clear: np.ndarray  # [laws]: how clearly the past asks for each law, a t-value with its sign
    pays: np.ndarray  # [laws + 1]: the last one is no law
    seems: np.ndarray  # [laws + 1]
    planted: tuple[tuple[str, float], ...]
    shuffled: bool

    @property
    def plots(self) -> np.ndarray:
        """[lines, 4]: from -9 to +9, how much larger moves are than the known laws say when the line is high, over every span
        that is shown, and when it is far from usual, on either side."""
        t = self.clear[PLOTS]
        return (np.sign(t) * np.searchsorted(_CUTS, np.abs(t))).astype(int)

    @property
    def open(self) -> np.ndarray:
        """[laws + 1]: what can be named. Its line is there and nobody knows the law yet, or it is none."""
        free = np.append(self.there[OF], True)
        free[list(self.known)] = False
        return free


def step(world: World, known: Sequence[int], there: np.ndarray | None = None) -> Step:
    found = offers(world, list(known))
    there = np.ones(len(LINES), bool) if there is None else there
    return Step(world.coins, world.start, world.moment, tuple(known), there, found.clear,
                np.append(found.pays, 0.0), np.append(found.seems, 0.0), world.planted, world.shuffled)


def path(world: World, rng: np.random.Generator, there: np.ndarray | None = None, depth: int = DEPTH) -> list[Step]:
    """Laws join one after the other: the one that looks best on the past, one of the best twelve, or any."""
    known, steps = [], []
    for _ in range(depth):
        now = step(world, known, there)
        steps.append(now)
        free = np.flatnonzero(now.open[:-1])
        best = free[np.argsort(-now.seems[free])]
        known.append(int(rng.choice([best[0], rng.choice(best[:12]), rng.choice(free)], p=[0.5, 0.35, 0.15])))
    return steps


def lesson_steps(library: Library, number: int, seed: int, hidden: tuple[str, ...] = ORDER_FLOW, invented: float = 0.5, null: float = 0.15) -> list[Step]:
    """One world to learn from. Some lines are missing, the `hidden` ones always. In many worlds somebody has invented one or two
    laws, and in a few the hours are shuffled, so that nothing is left to find."""
    world, rng = library.draw("lessons", number, seed)
    there, usual = np.zeros(len(LINES), bool), [i for i, line in enumerate(LINES) if line not in hidden and not line.startswith("the clock")]
    there[rng.choice(usual, rng.integers(5, len(usual) + 1), replace=False)] = True
    there[[i for i, line in enumerate(LINES) if line.startswith("the clock")]] = rng.random() < 0.8
    lot = rng.random()
    if lot < null:
        world = shuffle(world, rng)
    elif lot < null + invented:
        laws = rng.choice(np.flatnonzero(there[OF]), rng.integers(1, 3), replace=False)
        world = invent(world, {NAMES[k]: float(rng.choice([-1, 1]) * rng.uniform(0.05, 0.4)) for k in laws})
    return path(world, rng, there)


def real_steps(library: Library, number: int, seed: int, part: str, shuffled: bool = False) -> list[Step]:
    """One world to be examined in, with everything that can be read."""
    world, rng = library.draw(part, number, seed)
    return path(shuffle(world, rng) if shuffled else world, rng)


KINDS = {
    "clock": tuple(n for n in BLIND if n.startswith("the clock")),
    "turnover": tuple(n for n in BLIND if not n.startswith("the clock") and quantity(n) not in ORDER_FLOW),
    "new column": tuple(n for n in BLIND if quantity(n) in ORDER_FLOW),
}


def hidden_step(library: Library, number: int, seed: int, part: str, kind: str, strength: float, known: int = 4) -> list[Step]:
    """What the market itself holds is known. Then somebody hides a law in its prices, or hides none (strength 0)."""
    world, rng = library.draw(part, number, seed)
    laws: list[int] = []
    for _ in range(known):
        laws.append(int(step(world, laws).seems[:-1].argmax()))
    law = str(rng.choice([n for n in KINDS[kind] if PLACE[n] not in laws]))
    if strength:
        world = library.world(part, world.coins, world.start, {law: float(rng.choice([-1, 1]) * strength)})
    return [step(world, laws)]


def next_step(library: Library, number: int, seed: int, part: str, known: tuple[int, ...], shuffled: bool = False) -> list[Step]:
    """The same world again, with the laws that somebody has named there so far."""
    world, rng = library.draw(part, number, seed)
    return [step(shuffle(world, rng) if shuffled else world, known)]


def worth(library: Library, number: int, seed: int, part: str, known: tuple[int, ...]) -> float:
    """What a finished programme explains in the months after."""
    world, _ = library.draw(part, number, seed)
    return explained(world, list(known))


_LIBRARY: Library | None = None


def _open() -> None:
    global _LIBRARY
    _LIBRARY = Library()


def _call(job: tuple[Callable, tuple, dict]):
    make, args, settings = job
    return make(_LIBRARY, *args, **settings)


class Workers:
    """Processes that keep the archive in memory, 0.8 GB each. Jobs are functions that take the library first."""

    def __init__(self, count: int = 4):
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        self._pool = ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("spawn"), initializer=_open)

    def __enter__(self) -> Workers:
        return self

    def __exit__(self, *_) -> None:
        self._pool.shutdown()

    def all(self, make: Callable, jobs: Sequence[tuple], **settings) -> list:
        return list(self._pool.map(_call, [(make, job, settings) for job in jobs], chunksize=4))

    def steps(self, make: Callable, jobs: Sequence[tuple], **settings) -> list[Step]:
        return [step for steps in self.all(make, jobs, **settings) for step in steps]

    def programmes(self, choose: Callable[[list[Step]], np.ndarray], count: int, seed: int, part: str, depth: int = DEPTH) -> tuple[list[tuple[int, ...]], list[float]]:
        """Somebody does research alone in `count` worlds until nothing is worth naming. Returns the laws and what they explain."""
        known: list[tuple[int, ...]] = [()] * count
        going = list(range(count))
        for _ in range(depth):
            named = choose(self.steps(next_step, [(i, seed, part, known[i]) for i in going])) if going else []
            for i, k in zip(going, named, strict=True):
                known[i] += (int(k),) if k != NONE else ()
            going = [i for i, k in zip(going, named, strict=True) if k != NONE]
        return known, self.all(worth, [(i, seed, part, known[i]) for i in range(count)])
