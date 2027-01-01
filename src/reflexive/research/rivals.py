"""Simple ways to choose the next law. Each gives a number to every law and to none; the highest one is named."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from reflexive.research.laws import NAMES, SPANS, USES, quantity
from reflexive.research.steps import LEVELS, LINES, NONE, OF, PLOTS, SHOWN, Step
from reflexive.rl.tree import Aim, Choice, choice_loss


def choose(steps: Sequence[Step], scores: np.ndarray) -> np.ndarray:
    return np.where([s.open for s in steps], scores, -np.inf).argmax(axis=1)


def earned(steps: Sequence[Step], named: np.ndarray) -> np.ndarray:
    return np.array([s.pays[k] for s, k in zip(steps, named, strict=True)])


def lasting(steps: Sequence[Step], scores: np.ndarray) -> np.ndarray:
    """Two laws look true on the past, and only one of them pays later. How often does that one get the higher number? One answer
    for every question: 1 knows the later months, 0.5 is a coin that is tossed, and nan if all of them pay or none."""
    out = np.full(len(steps), np.nan)
    for i, (s, score) in enumerate(zip(steps, scores, strict=True)):
        looks, pays = (s.open & (s.seems > 0))[:NONE], s.pays[:NONE] > 0
        lasts, fades = score[:NONE][looks & pays], score[:NONE][looks & ~pays]
        if len(lasts) and len(fades):
            out[i] = ((lasts[:, None] > fades) + (lasts[:, None] == fades) / 2).mean()
    return out


def fixed_list(lessons: Sequence[Step]):
    """What every law paid in the lessons on average, with as much known. It names what paid most and reads nothing."""
    table = np.full((2, max(len(s.known) for s in lessons) + 1, NONE + 1), -np.inf)
    for house, depth in np.ndindex(*table.shape[:2]):
        some = [s for s in lessons if s.house == house and len(s.known) == depth and not s.shuffled and not s.planted]
        there = np.array([s.open for s in some]).reshape(-1, NONE + 1)
        total, seen = np.where(there, np.array([s.pays for s in some]).reshape(there.shape), 0).sum(axis=0), there.sum(axis=0)
        table[house, depth, seen > 9] = total[seen > 9] / seen[seen > 9]
    table[..., NONE] = 0
    return lambda steps: np.array([table[int(s.house), min(len(s.known), table.shape[1] - 1)] for s in steps])


def first_line(lessons: Sequence[Step], scale: float):
    """Names the law that stands out most in the notes, or none if it does not stand out enough. How much is enough is the one
    number that it takes from the lessons, one without the house model and one with it. Whoever reads should do better than this."""
    shown = np.unique(PLOTS)

    def look(steps: Sequence[Step]) -> np.ndarray:
        out = np.full((len(steps), NONE + 1), -np.inf)
        out[:, shown] = [np.where(s.open[shown], np.abs(s.clear[shown]), -np.inf) for s in steps]
        return out

    def enough(some: Sequence[Step]) -> float:
        if not some:
            return np.inf
        clear = look(some)
        brings = np.array([rewards(s.pays, scale)[k] for s, k in zip(some, clear.argmax(axis=1), strict=True)])
        order = np.argsort(-clear.max(axis=1))
        return clear.max(axis=1)[order][np.cumsum(brings[order]).argmax()]

    least = [enough([s for s in lessons if s.house == house]) for house in (False, True)]

    def scores(steps: Sequence[Step]) -> np.ndarray:
        out = look(steps)
        out[:, NONE] = [least[s.house] for s in steps]
        return out

    return scores


def full_search(steps: Sequence[Step]) -> np.ndarray:
    """Tries every law on the past."""
    return np.array([s.seems for s in steps])


def hindsight(steps: Sequence[Step]) -> np.ndarray:
    return np.array([s.pays for s in steps])


def some_tries(tries: int, rng: np.random.Generator):
    """Tries a few laws on the past, drawn by lot."""

    def scores(steps: Sequence[Step]) -> np.ndarray:
        lot = np.where([s.open for s in steps], rng.random((len(steps), NONE + 1)), 2)
        lot[:, NONE] = -1  # none is always an option and needs no try
        return np.where(lot.argsort(axis=1).argsort(axis=1) <= tries, full_search(steps), -np.inf)

    return scores


_HOURS = np.array([next((h for s, h in SPANS.items() if s in name.split(", ")), 24) for name in NAMES], float)
_EITHER = np.array(["either way" in name for name in NAMES])
_NEAREST = np.abs(np.log(_HOURS[:, None] / np.array([SPANS[s] for s in SHOWN]))).argmin(axis=1) + len(SHOWN) * _EITHER
_SPAN = np.array([[s in name.split(", ") for s in SPANS] for name in NAMES], float)
_USE = np.array([[u in name.split(", ") for u in USES] for name in NAMES], float)
_CLOCK = np.array([name.startswith("the clock") for name in NAMES], float)
_CROWD = np.array([any(w in quantity(n) for w in ("all coins", "all moves", "between coins", "bitcoin")) for n in NAMES], float)
_LINE = np.eye(len(LINES))[OF]


class Reader:
    """What somebody would write by hand in place of a language model: it gets the same notes as numbers, 226 of them per law that
    a person has thought out, and learns one weight for each. It has a memory for the names that it met in the lessons, too, and a
    second set of weights for when the house model is known."""

    def __init__(self):
        self._w = np.zeros(self._rows(_EMPTY).shape[1])
        self._m, self._v, self._k = np.zeros_like(self._w), np.zeros_like(self._w), 0

    def learn(self, steps: Sequence[Step], aim: Aim, scale: float, rate: float, rng: np.random.Generator | None = None) -> dict[str, float]:
        g, lost = np.zeros_like(self._w), 0.0
        for s in steps:
            X, reward = self._rows(s)[s.open], rewards(s.pays[s.open], scale)
            z = X @ self._w
            logp = z - np.logaddexp.reduce(z)
            loss, pull = choice_loss(logp, Choice([], reward, np.full(len(z), 1 / len(z))), aim)
            g += (pull - np.exp(logp) * pull.sum()) @ X / len(steps)
            lost += loss / len(steps)
        self._k += 1
        self._m, self._v = 0.9 * self._m + 0.1 * g, 0.95 * self._v + 0.05 * g * g
        self._w = self._w - rate * (self._m / (1 - 0.9**self._k)) / (np.sqrt(self._v / (1 - 0.95**self._k)) + 1e-8)
        return {"loss": lost, "format": 0.0, "grad_norm": float(np.linalg.norm(g))}

    def get_state(self) -> np.ndarray:
        return self._w

    def set_state(self, state: np.ndarray) -> None:
        self._w = state

    def average(self, state: np.ndarray, keep: float) -> np.ndarray:
        return keep * state + (1 - keep) * self._w

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "reader.npy", self._w)

    def __call__(self, steps: Sequence[Step], names: bool = True) -> np.ndarray:
        return np.array([self._rows(s, names) @ self._w for s in steps])

    @staticmethod
    def _rows(s: Step, names: bool = True) -> np.ndarray:
        plots = s.plots / LEVELS * s.there[:, None]
        own, seen, one = plots[OF, _NEAREST], np.abs(plots), np.ones(len(NAMES))
        most, top, deep = seen.max(axis=1)[OF], max(seen.max(), 1e-9), len(s.known) / 8
        same = np.bincount(OF[list(s.known)], minlength=len(LINES))[OF]
        first, second = (np.isin(OF, s.order[i : i + 1]) for i in (0, 1))
        state = np.column_stack([one, np.abs(own), own**2, own, most, first, first & (np.abs(own) >= most - 1e-9), second,
                                 np.minimum(same, 2), np.abs(own) * (same == 0), deep * one, top * one])
        about = np.column_stack([one, _SPAN, _USE, _CLOCK, _CROWD * names])
        by_name = np.column_stack([one, np.abs(own), same > 0, deep * one])
        rows = [(a[:, :, None] * b[:, None, :]).reshape(len(NAMES), -1) for a, b in ((about, state), (_LINE * names, by_name))]
        none = np.array([1, top, top**2, deep, deep * top, most.mean()])
        out = np.zeros((NONE + 1, sum(r.shape[1] for r in rows) + len(none)), np.float32)
        out[:NONE, : -len(none)], out[NONE, -len(none) :] = np.hstack(rows), none
        return np.hstack([out * (not s.house), out * s.house])


_EMPTY = Step((), 0, 0, (), np.ones(len(LINES), bool), np.zeros(NONE), np.zeros(NONE + 1), np.zeros(NONE + 1), (), False)


def rewards(pays: np.ndarray, scale: float) -> np.ndarray:
    """From -1 to 1. The best law of a lesson gives 1, if it pays at least `scale`. The first laws explain ten times as much as the
    later ones, and both are to be learned."""
    return np.clip(pays / max(pays.max(), scale), -1, 1)


def per_moment(steps: Sequence[Step], values: np.ndarray) -> np.ndarray:
    """One number for every two months. Coins move together: worlds of the same months are closer to one result than to many."""
    _, index = np.unique([s.moment for s in steps], return_inverse=True)
    return np.bincount(index, values) / np.bincount(index)
