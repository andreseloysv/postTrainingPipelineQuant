"""What every order is worth on average, worked out next to the language model instead of inside it.

One window shows what would have paid there, and the prompt says only a part of what that depends on. So a policy that
learns from the windows of a step has to average them, in its weights and while these keep moving. That takes many
steps, it needs large charges against following every accident, and with large charges staying out looks best.

Averaging is cheap anywhere else. When a market opens, the teacher replays tens of thousands of its training windows
on the processor, sorts them by what a prompt would say about them, and keeps the average of every order. From then
on a lesson no longer says "this paid here" but "this pays where the facts read like that". The policy has nothing
left to average, so its charges can be small, and the model only has to put into its weights what is already known.

Reinforcement learning calls this a critic: the value of an order, given what the policy can see. It can be a plain
table here because the prompt says four facts in five steps each. Where a prompt is free text, a regression on it
would have to take that place.

What it cannot do: teach more than these words say. And it needs many windows that can be played again.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

import numpy as np

from reflexive.config import Config
from reflexive.env.tasks import Forge, Task
from reflexive.evals.evaluate import Grades, grade
from reflexive.market.features import WORDS
from reflexive.rl.orders import OrderList

# More windows say more than more futures of the same window, and 2,000 at a time keep the memory small.
_FUTURES, _AT_ONCE = 8, 2_000
# Where few windows read alike, the average over all of them counts as much as this many.
_FEW = 2.0
_PLACES = {words: k for k, words in enumerate(product(*WORDS.values()))}


class Teacher:
    def __init__(self, forge: Forge, listed: OrderList, config: Config):
        self.windows = 0
        count, sums = np.zeros(len(_PLACES)), np.zeros((3, len(_PLACES), len(listed)))
        while self.windows < config.rl.teacher:
            # Numbers of steps that no training step has, so these windows are its own.
            tasks = forge.train((-3 - self.windows) % 2**31, _AT_ONCE, _FUTURES)
            grades, among = grade(tasks, listed.orders, config), np.eye(len(_PLACES))[places(tasks)].T
            count += among.sum(axis=1)
            for total, part in zip(sums, (grades.rewards, *np.moveaxis(grades.trades, 2, 0)), strict=True):
                total += among @ part.T
            self.windows += len(tasks)
        overall = sums.sum(axis=1, keepdims=True) / self.windows
        self._averages = (sums + _FEW * overall) / (count + _FEW)[:, None]

    def grades(self, tasks: list[Task]) -> Grades:
        """Every order in every window, as it goes on average where the prompt says the same."""
        return self._at(places(tasks))

    def everywhere(self) -> Grades:
        """The same for every combination of words, whether a window has it or not."""
        return self._at(range(len(_PLACES)))

    def _at(self, where: Sequence[int]) -> Grades:
        rewards, *trades = self._averages[:, where].transpose(0, 2, 1)
        return Grades(rewards, np.stack(trades, axis=2))


def places(tasks: Sequence[Task]) -> list[int]:
    """The number of the combination of words that each window has."""
    return [_PLACES[task.words] for task in tasks]
