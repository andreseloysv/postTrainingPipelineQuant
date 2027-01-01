"""The seam between the pipeline and a model.

The pipeline only ever calls the primitives below. They are deliberately the same ones a remote
training service offers (sample, forward_backward, optim_step, save), so moving from the laptop
to a large model on GPUs swaps this object and nothing else.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from reflexive.rl.tree import Aim, Lesson


@dataclass(frozen=True)
class Completion:
    text: str
    tokens: list[int]
    logprobs: list[float]  # under the policy that sampled them; needed for off-policy correction


@dataclass(frozen=True)
class Datum:
    """One model reply with its credit. Prompt tokens never carry gradient."""

    context: Any
    tokens: list[int]
    logprobs: list[float]
    advantage: float


@dataclass(frozen=True)
class Loss:
    """`ppo`: clipped policy gradient. `sft`: plain likelihood, used only for the warm start."""

    kind: str = "ppo"
    clip_low: float = 0.8
    clip_high: float = 1.28


OnText = Callable[[int, str, bool], None]  # (index, text so far, finished)


class Policy(Protocol):
    name: str
    is_language_model: bool

    def start(self, system: str, user: str, observation: np.ndarray) -> Any:
        """Open a context."""

    def extend(self, context: Any, completion: Completion, reply: str, observation: np.ndarray) -> Any:
        """Append the model's reply and the harness' answer to a context."""

    def encode(self, text: str, context: Any) -> Completion:
        """A given reply as tokens, for demonstrations."""

    def encode_all(self, texts: Sequence[str], context: Any) -> list[list[int]]:
        """The tokens of many replies at once."""

    def sample(
        self, contexts: Sequence[Any], max_tokens: int, temperature: float, on_text: OnText | None = None
    ) -> list[Completion]: ...

    def forward_backward(self, data: Sequence[Datum], loss: Loss) -> dict[str, float]:
        """Accumulate gradients and report metrics."""

    def learn(self, lessons: Sequence[Lesson], aim: Aim) -> tuple[dict[str, float], list[list[np.ndarray]]]:
        """Accumulate gradients as well, but from all replies to a context instead of sampled ones. Also
        returns the log-probability of every reply, per lesson and choice."""

    def weigh(self, lessons: Sequence[Lesson]) -> list[list[np.ndarray]]:
        """The log-probability of every reply as `learn` returns it, without learning. Only the researcher needs it."""

    def optim_step(self, lr: float, max_grad_norm: float) -> dict[str, float]:
        """Apply the accumulated gradients."""

    def logprobs(self, data: Sequence[Datum]) -> list[list[float]]:
        """Log-probability of every reply token under the current weights."""

    def get_state(self) -> Any:
        """The trainable weights. The optimiser keeps its own memory, so another policy can take this
        one's place for a while and training goes on undisturbed."""

    def set_state(self, state: Any) -> None: ...

    def average(self, state: Any, keep: float) -> Any:
        """`keep` of an earlier state and the rest of the current weights. A service that keeps its
        weights to itself returns the current state."""

    def restart(self, state: Any) -> None:
        """Go on training from this state, with an optimizer that remembers no earlier step."""

    def save(self, path: Path) -> None: ...

    def load(self, path: Path) -> None: ...

    def layer_activity(self) -> list[float]:
        """How far training has moved each layer; drawn in the UI."""
