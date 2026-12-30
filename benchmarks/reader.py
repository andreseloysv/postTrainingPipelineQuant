"""A stand-in for the language model that learns in seconds.

It goes by the words of the prompt, each of them alone and in pairs, and what it writes after the strategy depends on
the strategy. The fast policy of the project reads numbers through a few fixed curves instead. That is enough to learn
from windows, but it cannot hold a table of what every order earns for every combination of words.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from itertools import combinations

import numpy as np

from reflexive.market.execution import STRATEGIES
from reflexive.market.features import WORDS
from reflexive.policy.base import Completion
from reflexive.policy.linear import LinearContext, LinearPolicy, _softmax
from reflexive.rl.tree import Aim, Lesson, lesson_loss
from reflexive.rl.warmup import LOOKBACKS, call_text

_TOOLS, _HEADS = ("backtest", "order"), ("tool", "strategy", "lookback", "size", "is_done")
_STEPS = 5  # how many phrases a fact has
_FEATURES = 1 + 4 * _STEPS + 6 * _STEPS**2


@lru_cache(maxsize=None)
def _seen(prompt: str) -> np.ndarray:
    """"strong trend" is a part of "very strong trend", so the longest phrase that fits is the one that is meant."""
    steps = [max((p for p in phrases if p in prompt), key=len) for phrases in WORDS.values()]
    alone = [np.eye(_STEPS)[phrases.index(step)] for phrases, step in zip(WORDS.values(), steps, strict=True)]
    pairs = [np.outer(a, b).ravel() for a, b in combinations(alone, 2)]
    return np.concatenate([[1.0], *alone, *pairs]) / np.sqrt(11)


class Reader(LinearPolicy):
    name = "stand-in that reads words"

    def __init__(self, seed: int = 0, size_step: float = 0.25):
        super().__init__(seed, size_step)
        own = lambda head: 1 if head in _HEADS[:2] else len(STRATEGIES)  # noqa: E731
        self._w = {head: np.zeros((own(head), len(w), _FEATURES)) for head, w in self._w.items()}
        self._start = self.get_state()["w"]
        self._reset_optimizer()
        self._spelled = lru_cache(maxsize=None)(lambda text: super(Reader, self).encode(text, None).tokens)

    def start(self, system: str, user: str, observation: np.ndarray) -> LinearContext:
        return LinearContext(_seen(user))

    def extend(self, context, completion, reply, observation) -> LinearContext:
        return context

    def encode_all(self, texts: Sequence[str], context: LinearContext) -> list[list[int]]:
        return [self._spelled(text) for text in texts]

    def _after(self, weights: dict, context: LinearContext, said: Sequence[int]) -> np.ndarray:
        """How likely each next word is after the ones that have been said."""
        return _softmax(weights[_HEADS[len(said)]][said[1] if len(said) > 1 else 0] @ context.observation)

    def _logprobs(self, weights: dict, context: LinearContext | None, tokens: Sequence[int]) -> list[float]:
        if context is None:
            return []
        return [float(np.log(self._after(weights, context, tokens[:k])[t] + 1e-12)) for k, t in enumerate(tokens)]

    def sample(self, contexts, max_tokens, temperature, on_text=None) -> list[Completion]:
        out = []
        for context in contexts:
            said: list[int] = []
            for _ in _HEADS:
                p = self._after(self._w, context, said)
                q = p ** (1 / temperature) if temperature > 0 else p == p.max()
                said.append(int(self._rng.choice(len(q), p=q / q.sum())))
            tool, strategy, lookback, size, done = said
            text = call_text(_TOOLS[tool], strategy, LOOKBACKS[lookback], self._sizes[size], bool(done))
            tokens = said if _TOOLS[tool] == "order" else said[:3]
            out.append(Completion(text, tokens, self._logprobs(self._w, context, tokens)))
        return out

    def learn(self, lessons: Sequence[Lesson], aim: Aim) -> tuple[dict[str, float], list[list[np.ndarray]]]:
        learned = []
        for lesson in lessons:
            phi, tree = lesson.context.observation, lesson.tree
            own = np.zeros(len(tree), int)
            for node in range(1, len(tree)):  # parents come first
                own[node] = tree.tokens[node] if tree.depth[node] == 2 else own[tree.parent[node]]
            logits = {node: self._w[_HEADS[tree.depth[node]]][own[node]] @ phi for node in range(len(tree))}
            one = lesson_loss(tree, logits.__getitem__, aim)
            for node, gradient in one.gradients.items():
                self._grad[_HEADS[tree.depth[node]]][own[node]] += np.outer(gradient, phi) / len(lessons)
            learned.append(one)
        metrics = {
            "loss": float(np.mean([one.loss for one in learned])),
            "format": float(np.mean([one.lost for one in learned])),
            "tokens": float(sum(len(lesson.tree) for lesson in lessons)),
        }
        return metrics, [one.logp for one in learned]
