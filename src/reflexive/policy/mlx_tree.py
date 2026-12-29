"""Lets a transformer read several continuations of one context at once, laid out as a tree.

The tokens of a tree stand in one row, but a token must not see the branches next to its own, and its
position is the depth in the tree, not its place in the row. Attention masks do the first part. The second
one needs rotary positions for any order of tokens, which MLX's own kernel does not have.
"""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import ConcatenateKVCache

from reflexive.rl.tree import Aim, Lesson, first_decisions, targets

_NEVER = -1e9


class Positions(nn.Module):
    """Rotary positions, one for every token. Plain offsets still go to the original."""

    def __init__(self, rope: nn.Module):
        super().__init__()
        if not isinstance(rope, nn.RoPE) or rope.traditional or rope.scale != 1.0:
            raise ValueError("learning from every order needs a model with plain rotary positions, such as Qwen3")
        self._rope, half = rope, rope.dims // 2
        self._speed = mx.exp(-mx.arange(half, dtype=mx.float32) * (np.log(rope.base) / half))

    def __call__(self, x: mx.array, offset=0) -> mx.array:
        if not isinstance(offset, mx.array) or offset.ndim != 2:
            return self._rope(x, offset=offset)
        angle = offset[:, None, :, None].astype(mx.float32) * self._speed
        cos, sin = mx.cos(angle).astype(x.dtype), mx.sin(angle).astype(x.dtype)
        a, b = mx.split(x, 2, axis=-1)
        return mx.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)


def any_position(model: nn.Module) -> None:
    for layer in model.layers:
        if not isinstance(layer.self_attn.rope, Positions):
            layer.self_attn.rope = Positions(layer.self_attn.rope)


class _Branches:
    """Stands in for a cache: hands out the shared beginning, the positions and who may see whom."""

    def __init__(self, beginning: ConcatenateKVCache | None, rows: int, places: mx.array, mask: mx.array):
        self._beginning = beginning and [mx.repeat(x, rows, axis=0) for x in (beginning.keys, beginning.values)]
        self.offset, self._mask = places, mask

    def update_and_fetch(self, *new: mx.array) -> tuple[mx.array, mx.array]:
        if self._beginning is None:
            return new
        return tuple(mx.concatenate([old, x], axis=-2) for old, x in zip(self._beginning, new, strict=True))

    def make_mask(self, *_, **__) -> mx.array:
        return self._mask


def arrays(batch: Sequence[Lesson], shared: int, aim: Aim) -> dict[str, mx.array | None]:
    """`shared` tokens at the beginning are the same in all contexts and get read once."""
    size = max(len(lesson.context) + len(lesson.tokens) for lesson in batch) - shared
    inputs, places = np.zeros((2, len(batch), size), np.int32)
    sees = np.zeros((len(batch), size, shared + size), bool)
    sees[:, :, :shared] = True
    sees[:, :, shared:] = np.eye(size, dtype=bool)  # padding needs something to look at, or it divides by zero
    formats, splits = [], []  # (row, place, word) and (row, place, words, weight)
    routes, first, rest, cover = [], [], [], []
    for row, lesson in enumerate(batch):
        tree, own = lesson.tree, len(lesson.context) - shared
        n = own + len(lesson.tokens)
        inputs[row, :n] = [*lesson.context[shared:], *lesson.tokens]
        places[row, :n] = shared + np.concatenate([np.arange(own), own - 1 + tree.depth[1:]])
        sees[row, :own, shared : shared + own] = np.tri(own, dtype=bool)
        sees[row, own:n, shared : shared + own] = True
        sees[row, own:n, shared + own : shared + n] = tree.sees()[1:, 1:]
        formats += [(row, own - 1 + node, token) for node, token in tree.formats]
        before = len(splits)
        splits += [(row, own - 1 + split.node, split.options, split.weight) for split in tree.splits]
        for choice, paths in zip(tree.choices, tree.routes, strict=True):
            routes += [[(before + s, o) for s, o in path] for path in paths]
            groups = first_decisions(paths)
            begins, goes_on = targets(choice, groups, aim.charge, aim.detail)
            first += begins.tolist()
            rest += goes_on.tolist()
            cover += sum(targets(choice, groups, aim.cover, aim.detail)).tolist()
    most, longest = max(len(s[2]) for s in splits), max(map(len, routes))
    fill = [most - len(s[2]) for s in splits]
    none = len(splits) * most  # stands for "nothing left to decide"
    return {
        "beginning": mx.array([list(batch[0].context[:shared])]) if shared else None,
        "inputs": mx.array(inputs),
        "places": mx.array(places),
        "sees": mx.array(sees)[:, None],
        # One look-up for all places and one for all words. In the gradient, every look-up of its own would
        # cost a full table the size of the vocabulary.
        "row": mx.array([*(f[0] for f in formats), *(s[0] for s in splits)]),
        "place": mx.array([*(f[1] for f in formats), *(s[1] for s in splits)]),
        "table": mx.array(
            np.concatenate([np.arange(len(formats)), np.repeat(len(formats) + np.arange(len(splits)), most)])
        ),
        "word": mx.array([*(f[2] for f in formats), *(w for s, f in zip(splits, fill) for w in [*s[2], *[0] * f])]),
        "closed": mx.array([[0.0] * len(s[2]) + [_NEVER] * f for s, f in zip(splits, fill)]),
        "weight": mx.array([s[3] for s in splits], mx.float32),
        "routes": mx.array([[*(most * s + o for s, o in r), *[none] * (longest - len(r))] for r in routes]),
        "first": mx.array(first, mx.float32),
        "rest": mx.array(rest, mx.float32),
        "cover": mx.array(cover, mx.float32),
        "detail": mx.array(aim.detail, mx.float32),
    }


def read(model: nn.Module, project, a: dict[str, mx.array]) -> tuple[mx.array, mx.array, mx.array]:
    """Log-probability of the first decision of every reply and of the rest of it, one reply after the other,
    and the nats that all lessons lose on format. `project` turns hidden states into logits."""
    beginnings = [None] * len(model.layers)
    if a["beginning"] is not None:
        beginnings = [ConcatenateKVCache() for _ in model.layers]
        model.model(a["beginning"], cache=beginnings)
    branches = [_Branches(b, len(a["inputs"]), a["places"], a["sees"]) for b in beginnings]
    logits = project(model, model.model(a["inputs"], cache=branches)[a["row"], a["place"]])
    total = mx.logsumexp(logits, axis=-1)
    words = logits[a["table"], a["word"]]
    formats = len(total) - len(a["closed"])
    options = words[formats:].reshape(a["closed"].shape) + a["closed"]
    allowed = mx.logsumexp(options, axis=-1)
    lost = (total[:formats] - words[:formats]).sum() + ((total[formats:] - allowed) * a["weight"]).sum()
    steps = mx.concatenate([(options - allowed[:, None]).reshape(-1), mx.zeros(1)])
    taken = steps[a["routes"]]
    return taken[:, 0], taken[:, 1:].sum(axis=-1), lost


def loss(first: mx.array, rest: mx.array, lost: mx.array, a: dict[str, mx.array]) -> mx.array:
    """The sum of `lesson_loss` over all lessons; `tests/test_tree.py` compares the two."""
    logp = first + rest
    average = mx.exp(logp) * (first - a["first"] + a["detail"] * (rest - a["rest"]))
    cover = mx.exp(a["cover"]) * (a["cover"] - logp)
    return 0.5 * (average + cover).sum() + lost
