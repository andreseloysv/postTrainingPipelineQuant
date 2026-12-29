"""A policy without a language model: five softmax heads over a handful of features.

Two jobs. It runs the whole pipeline in seconds, on any machine, through the same harness, verifier
and GRPO code. And it is the classical baseline: on these purely numeric tasks a linear model is a
serious competitor, and a demo that hides that would not survive its first quant.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reflexive.env.harness import parse
from reflexive.market.execution import STRATEGIES
from reflexive.policy.base import Completion, Datum, Loss, OnText
from reflexive.rl.tree import Aim, Lesson, lesson_loss
from reflexive.rl.warmup import LOOKBACKS, call_text, sizes

_TOOLS = ("backtest", "order")
_HEADS = ("tool", "strategy", "lookback", "size", "is_done")
_FEATURES = 10


@dataclass(frozen=True)
class LinearContext:
    observation: np.ndarray


def _features(observation: np.ndarray) -> np.ndarray:
    t24, t96, vr, vol, _, volume, turn = observation
    strength = abs(t96)
    return np.array(
        [
            0.5,
            strength - 1.2,
            1.5 * max(0.0, strength - 1.5),
            vr - 0.9,
            8 * max(0.0, 0.7 - vr),
            8 * max(0.0, 0.7 - vol),
            volume,
            volume * min(strength, 3.0) / 2,
            abs(t24) - 0.8,
            turn,
        ]
    )


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class LinearPolicy:
    name = "linear softmax, 5 heads"
    is_language_model = False

    def __init__(self, seed: int = 0, size_step: float = 0.25):
        self._rng = np.random.default_rng(seed)
        self._sizes = sizes(size_step)
        options = (len(_TOOLS), len(STRATEGIES), len(LOOKBACKS), len(self._sizes), 2)
        self._w = {head: np.zeros((n, _FEATURES)) for head, n in zip(_HEADS, options, strict=True)}
        self._start = self.get_state()["w"]
        self._reset_optimizer()

    def _reset_optimizer(self) -> None:
        self._m = {h: np.zeros_like(w) for h, w in self._w.items()}
        self._v = {h: np.zeros_like(w) for h, w in self._w.items()}
        self._t = 0
        self._grad = {h: np.zeros_like(w) for h, w in self._w.items()}

    # contexts -------------------------------------------------------------------------------

    def start(self, system: str, user: str, observation: np.ndarray) -> LinearContext:
        return LinearContext(observation)

    def extend(self, context, completion, reply, observation) -> LinearContext:
        return LinearContext(observation)

    def encode(self, text: str, context: LinearContext) -> Completion:
        call = parse(text)
        tokens = [_TOOLS.index(call.tool), call.strategy, LOOKBACKS.index(call.lookback)]
        if call.tool == "order":
            tokens += [self._sizes.index(call.size), int(call.is_done)]
        return Completion(text, tokens, self._logprobs(self._w, context, tokens))

    def encode_all(self, texts: Sequence[str], context: LinearContext) -> list[list[int]]:
        return [self.encode(text, context).tokens for text in texts]

    def numbers(self, tokens: Sequence[int]) -> list[bool]:
        return [head in ("lookback", "size") for head, _ in zip(_HEADS, tokens, strict=False)]

    # sampling -------------------------------------------------------------------------------

    def _probs(self, weights: dict, context: LinearContext) -> list[np.ndarray]:
        phi = _features(context.observation)
        return [_softmax(weights[h] @ phi) for h in _HEADS]

    def _logprobs(self, weights, context, tokens) -> list[float]:
        probs = self._probs(weights, context)
        return [float(np.log(p[t] + 1e-12)) for p, t in zip(probs, tokens, strict=False)]

    def sample(
        self, contexts: Sequence[LinearContext], max_tokens: int, temperature: float, on_text: OnText | None = None
    ) -> list[Completion]:
        out = []
        for i, context in enumerate(contexts):
            choices = []
            for p in self._probs(self._w, context):
                if temperature > 0:
                    q = p ** (1 / temperature)
                    choices.append(int(self._rng.choice(len(q), p=q / q.sum())))
                else:
                    choices.append(int(p.argmax()))
            tool, strategy, lookback, size, done = choices
            tokens = choices if tool == 1 else choices[:3]
            text = call_text(_TOOLS[tool], strategy, LOOKBACKS[lookback], self._sizes[size], bool(done))
            if on_text is not None:
                on_text(i, text, True)
            out.append(Completion(text, tokens, self._logprobs(self._w, context, tokens)))
        return out

    # training -------------------------------------------------------------------------------

    def forward_backward(self, data: Sequence[Datum], loss: Loss) -> dict[str, float]:
        count = sum(len(d.tokens) for d in data)
        total = entropy = 0.0
        for d in data:
            phi = _features(d.context.observation)
            for head, token, old in zip(_HEADS, d.tokens, d.logprobs, strict=False):
                p = _softmax(self._w[head] @ phi)
                logp = np.log(p[token] + 1e-12)
                score = -p
                score[token] += 1.0
                if loss.kind == "sft":
                    value, weight = -logp, 1.0
                else:
                    ratio = np.exp(logp - old)
                    clipped = np.clip(ratio, loss.clip_low, loss.clip_high)
                    value = -min(ratio * d.advantage, clipped * d.advantage)
                    weight = ratio * d.advantage if ratio * d.advantage <= clipped * d.advantage else 0.0
                self._grad[head] -= weight * np.outer(score, phi) / count
                total += value / count
                entropy -= float((p * np.log(p + 1e-12)).sum()) / count
        return {"loss": float(total), "entropy": float(entropy), "tokens": float(count)}

    def learn(self, lessons: Sequence[Lesson], aim: Aim) -> tuple[dict[str, float], list[list[np.ndarray]]]:
        """The n-th token of a reply comes from the n-th head, whatever was said before."""
        learned = []
        for lesson in lessons:
            phi = _features(lesson.context.observation)
            logits = [self._w[head] @ phi for head in _HEADS]
            depth = lesson.tree.depth
            one = lesson_loss(lesson.tree, [logits[d] for d in depth].__getitem__, aim)
            for node, gradient in one.gradients.items():
                self._grad[_HEADS[depth[node]]] += np.outer(gradient, phi) / len(lessons)
            learned.append(one)
        metrics = {
            "loss": float(np.mean([one.loss for one in learned])),
            "format": float(np.mean([one.lost for one in learned])),
            "tokens": float(sum(len(lesson.tree) for lesson in lessons)),
        }
        return metrics, [one.logp for one in learned]

    def optim_step(self, lr: float, max_grad_norm: float) -> dict[str, float]:
        norm = float(np.sqrt(sum((g**2).sum() for g in self._grad.values())))
        scale = min(1.0, max_grad_norm / (norm + 1e-12))
        self._t += 1
        for head, grad in self._grad.items():
            g = grad * scale
            self._m[head] = 0.9 * self._m[head] + 0.1 * g
            self._v[head] = 0.99 * self._v[head] + 0.01 * g**2
            m = self._m[head] / (1 - 0.9**self._t)
            v = self._v[head] / (1 - 0.99**self._t)
            self._w[head] = self._w[head] - lr * m / (np.sqrt(v) + 1e-8)
            self._grad[head] = np.zeros_like(grad)
        return {"grad_norm": norm}

    # monitoring and state -------------------------------------------------------------------

    def logprobs(self, data: Sequence[Datum]) -> list[list[float]]:
        return [self._logprobs(self._w, d.context, d.tokens) for d in data]

    def layer_activity(self) -> list[float]:
        return [float(np.linalg.norm(self._w[h] - self._start[h])) for h in _HEADS]

    def get_state(self) -> dict:
        return {"w": {h: w.copy() for h, w in self._w.items()}}

    def set_state(self, state: dict) -> None:
        self._w = {h: w.copy() for h, w in state["w"].items()}

    def average(self, state: dict, keep: float) -> dict:
        return {"w": {h: keep * state["w"][h] + (1 - keep) * w for h, w in self._w.items()}}

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "linear.json").write_text(json.dumps({h: w.tolist() for h, w in self._w.items()}))

    def load(self, path: Path) -> None:
        data = json.loads((path / "linear.json").read_text())
        self.set_state({"w": {h: np.array(w) for h, w in data.items()}})
        self._reset_optimizer()
