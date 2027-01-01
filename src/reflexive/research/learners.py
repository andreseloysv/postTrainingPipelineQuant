"""Who learns to do research: a language model that reads the notes, or the small reader that gets the same notes as numbers.
Both learn from every law at once: the verifier knows what each of them pays, so nothing has to be sampled."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from reflexive.policy.base import Policy
from reflexive.research import notes
from reflexive.research.rivals import Reader, rewards
from reflexive.research.steps import NONE, Step
from reflexive.rl.tree import Aim, Choice, Lesson, Tree


class Learner(Protocol):
    name: str

    def learn(self, steps: Sequence[Step], aim: Aim, scale: float, rate: float, rng: np.random.Generator) -> dict[str, float]: ...

    def scores(self, steps: Sequence[Step], names: bool = True) -> np.ndarray:
        """[steps, laws + 1]: how much it likes every law, and none. What cannot be named there is minus infinity.
        Without `names` every quantity carries a name that was made up: what it knows by name is of no use then."""

    def get_state(self) -> Any: ...

    def set_state(self, state: Any) -> None: ...

    def average(self, state: Any, keep: float) -> Any: ...

    def save(self, path: Path) -> None: ...


class ByNumbers(Reader):
    """The small reader in the place of the language model: the whole run in a minute, on any machine."""

    name = "small reader, by hand"

    def scores(self, steps: Sequence[Step], names: bool = True) -> np.ndarray:
        return np.where([s.open for s in steps], self(steps, names), -np.inf)


class ByWords:
    """A language model. It reads the notes and is taught the probability of every answer in one pass."""

    def __init__(self, policy: Policy, invented: float = 0.5):
        self.policy, self.name, self._invented = policy, policy.name, invented
        every = notes.spellings()
        self._words = dict(zip(every, policy.encode_all(every, []), strict=True))

    def learn(self, steps, aim, scale, rate, rng) -> dict[str, float]:
        lessons = []
        for step in steps:
            # Some questions speak only of what there is, some only of what there is not
            lesson, laws = self._lesson(step, rng, rng.choice([0.0, self._invented, 1.0], p=[0.25, 0.5, 0.25]))
            choice = lesson.tree.choices[0]
            taught = Choice(choice.replies, rewards(step.pays[laws], scale), choice.prior)
            spelled = [choice.replies[k] for k in rng.choice(len(laws), 4, replace=False)]
            lessons.append(Lesson(lesson.context, Tree([taught], spelled)))
        metrics, _ = self.policy.learn(lessons, aim)
        return metrics | self.policy.optim_step(rate, 1.0)

    def scores(self, steps, names=True) -> np.ndarray:
        """Letters are drawn here, too, always the same ones for the same question."""
        pairs = [self._lesson(step, np.random.default_rng([step.start, len(step.known), 7]), 0.0 if names else 1.0) for step in steps]
        out = np.full((len(steps), NONE + 1), -np.inf)
        for row, (_, laws), logp in zip(out, pairs, self.policy.weigh([lesson for lesson, _ in pairs]), strict=True):
            row[laws] = logp[0]
        return out

    def _lesson(self, step: Step, rng: np.random.Generator, invented: float) -> tuple[Lesson, np.ndarray]:
        page = notes.write(step, rng, invented)
        laws = np.array(list(page.replies))
        replies = [self._words[reply] for reply in page.replies.values()]
        choice = Choice(replies, np.zeros(len(laws)), np.full(len(laws), 1 / len(laws)))
        return Lesson(self.policy.start(notes.SYSTEM, page.text, None), Tree([choice], replies[:1])), laws

    def get_state(self):
        return self.policy.get_state()

    def set_state(self, state) -> None:
        self.policy.set_state(state)

    def average(self, state, keep):
        return self.policy.average(state, keep)

    def save(self, path: Path) -> None:
        self.policy.save(path)
