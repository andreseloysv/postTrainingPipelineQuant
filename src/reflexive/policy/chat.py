"""Conversations as token lists. The laptop and the training service must build them in exactly the
same way, so every policy with a language model shares this one copy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from reflexive.policy.base import Completion

_MARK = "@@reply@@"


class Chat:
    """A context only ever grows. Rendering the whole conversation again each turn would re-tokenise the
    model's own words, sometimes differently from what it sampled, and then train on tokens it never
    produced."""

    _tokenizer: Any
    _end: int  # the token that closes a message

    def _render(self, messages: list[dict]) -> str:
        return self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )

    def _encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False)

    def start(self, system: str, user: str, observation: np.ndarray) -> list[int]:
        return self._encode(self._render([{"role": "system", "content": system}, {"role": "user", "content": user}]))

    def extend(self, context: list[int], completion: Completion, reply: str, observation: np.ndarray) -> list[int]:
        rendered = self._render(
            [
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": _MARK},
                {"role": "user", "content": reply},
            ]
        )
        bridge = self._encode(rendered.split(_MARK)[1])
        if completion.tokens and completion.tokens[-1] == bridge[0]:
            bridge = bridge[1:]
        return [*context, *completion.tokens, *bridge]

    def encode(self, text: str, context: list[int]) -> Completion:
        tokens = [*self._encode(text), self._end]
        return Completion(text, tokens, [0.0] * len(tokens))

    def encode_all(self, texts: Sequence[str], context: list[int]) -> list[list[int]]:
        return [self.encode(text, context).tokens for text in texts]

    def numbers(self, tokens: Sequence[int]) -> list[bool]:
        return [self._tokenizer.decode([token]).strip().isdigit() for token in tokens]
