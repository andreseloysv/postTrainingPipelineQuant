"""A real language model on Apple Silicon: 4-bit base weights, trainable LoRA adapters."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Sequence
from itertools import islice
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import ConcatenateKVCache, KVCache
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.utils import linear_to_lora_layers

from reflexive.config import Model
from reflexive.policy import guard, mlx_tree
from reflexive.policy.base import Completion, Datum, Loss, OnText
from reflexive.policy.chat import Chat
from reflexive.rl.tree import Aim, Lesson

_TEXT_EVERY = 0.12
# MLX has no gradient for its attention kernel for very short inputs.
_SHORTEST = 16


class MLXPolicy(Chat):
    is_language_model = True

    def __init__(self, settings: Model, seed: int = 0):
        guard.require(settings.memory_gb)
        mx.set_memory_limit(int(settings.memory_gb * guard.GB))
        mx.set_cache_limit(int(0.5 * guard.GB))
        mx.random.seed(seed)
        self.settings = settings
        self.name = settings.repo.split("/")[-1]
        self._model, self._tokenizer = load(settings.repo)
        self._model.freeze()
        self._lora = {"rank": settings.rank, "scale": settings.scale, "dropout": 0.0}
        linear_to_lora_layers(self._model, settings.layers, self._lora)
        self._optimizer = _optimizer()
        self._stops = sorted(self._tokenizer.eos_token_ids)
        self._end = self._tokenizer.eos_token_id
        self._grads = None

    def encode_all(self, texts: Sequence[str], context: list[int]) -> list[list[int]]:
        """The tokenizer inside the wrapper reads a whole list, several times as fast."""
        words = self._tokenizer._tokenizer(list(texts), add_special_tokens=False)["input_ids"]
        return [[*tokens, self._end] for tokens in words]

    # sampling -------------------------------------------------------------------------------

    def sample(
        self,
        contexts: Sequence[list[int]],
        max_tokens: int,
        temperature: float,
        on_text: OnText | None = None,
    ) -> list[Completion]:
        guard.check()
        batch = self.settings.rollout_batch
        prompts = _Prompts(self._model, contexts)
        generator = BatchGenerator(
            self._model,
            max_tokens=max_tokens,
            stop_tokens=[[token] for token in self._stops],
            sampler=make_sampler(temp=temperature),
            completion_batch_size=batch,
            prefill_batch_size=min(batch, 8),
        )
        index: dict[int, int] = {}
        waiting = iter(enumerate(contexts))

        def admit(n: int) -> None:
            """A prompt is only read when there is room for its answer: its cache takes about 60 MB."""
            for i, context in islice(waiting, n):
                (uid,) = generator.insert([[context[-1]]], caches=[prompts.read(context)])
                index[uid] = i

        admit(batch)
        tokens: list[list[int]] = [[] for _ in contexts]
        logprobs: list[list[float]] = [[] for _ in contexts]
        shown = time.perf_counter()
        while responses := generator.next_generated():
            # One transfer per step for the whole batch; each response would otherwise keep a
            # vocabulary-sized array alive.
            chosen = mx.stack([r.logprobs[r.token] for r in responses]).tolist()
            now = time.perf_counter()
            show = on_text is not None and now - shown >= _TEXT_EVERY
            for r, logprob in zip(responses, chosen, strict=True):
                i = index[r.uid]
                tokens[i].append(r.token)
                logprobs[i].append(logprob)
                if on_text is not None and (show or r.finish_reason):
                    on_text(i, self._text(tokens[i]), r.finish_reason is not None)
            if show:
                shown = now
            admit(sum(r.finish_reason is not None for r in responses))
        generator.close()
        mx.clear_cache()
        return [Completion(self._text(t), t, p) for t, p in zip(tokens, logprobs, strict=True)]

    def _text(self, tokens: list[int]) -> str:
        return self._tokenizer.decode([t for t in tokens if t not in self._stops]).strip()

    # training -------------------------------------------------------------------------------

    def _microbatches(self, data: Sequence[Datum | Lesson], budgets: int = 1) -> Iterator[list[int]]:
        """Yields indices into `data`. Replies to the same prompt go together, because their prompt is
        then computed only once. A batch closes when it would exceed the token budget, or when a fresh
        one is cheaper."""
        batch: list[int] = []
        cost = 0
        for i in sorted(range(len(data)), key=lambda i: (data[i].context, len(data[i].tokens))):
            joined = _cost([data[k] for k in (*batch, i)])
            alone = _cost([data[i]])
            if batch and (joined > budgets * self.settings.tokens_per_microbatch or joined > cost + alone):
                yield batch
                batch, joined = [], alone
            batch.append(i)
            cost = joined
        if batch:
            yield batch

    @staticmethod
    def _arrays(batch: list[Datum]) -> dict[str, mx.array]:
        shared = _worth_sharing(batch)
        longest = max(_SHORTEST, max(len(d.context) + len(d.tokens) for d in batch) - shared)
        inputs = np.zeros((len(batch), longest), np.int32)
        rows, places, targets, old, credit = [], [], [], [], []
        for i, d in enumerate(batch):
            rest = d.context[shared:]
            n, m = len(rest), len(d.tokens)
            inputs[i, : n + m] = [*rest, *d.tokens]
            rows += [i] * m
            places += range(n - 1, n + m - 1)  # the position before a token predicts it
            targets += d.tokens
            old += d.logprobs
            credit += [d.advantage] * m
        return {
            "prefix": mx.array([batch[0].context[:shared]]) if shared else None,
            "inputs": mx.array(inputs),
            "rows": mx.array(rows),
            "places": mx.array(places),
            "targets": mx.array(targets),
            "old": mx.array(old, mx.float32),
            "credit": mx.array(credit, mx.float32),
        }

    def _logprobs(self, model: nn.Module, a: dict[str, mx.array]) -> mx.array:
        """Log-probability of every reply token.

        The shared prompt runs once and is then broadcast to all rows; gradients flow back through
        it, so the result is the same as computing every row in full. Only reply positions are
        projected onto the vocabulary: doing it for the prompt too would cost gigabytes for nothing.
        """
        cache = None
        if a["prefix"] is not None:
            cache = [ConcatenateKVCache() for _ in model.layers]
            model.model(a["prefix"], cache=cache)
            for c in cache:
                c.keys, c.values = (mx.repeat(x, len(a["inputs"]), axis=0) for x in (c.keys, c.values))
        logits = self._logits(model, model.model(a["inputs"], cache=cache)[a["rows"], a["places"]])
        picked = mx.take_along_axis(logits, a["targets"][:, None], axis=-1)[:, 0]
        return picked - mx.logsumexp(logits, axis=-1)

    @staticmethod
    def _logits(model: nn.Module, hidden: mx.array) -> mx.array:
        """In 16 bits a logit near 25 is only known to the nearest 0.125. Project in 32 bits."""
        hidden = hidden.astype(mx.float32)
        tied = getattr(model.args, "tie_word_embeddings", False)
        return (model.model.embed_tokens.as_linear(hidden) if tied else model.lm_head(hidden)).astype(mx.float32)

    def forward_backward(self, data: Sequence[Datum], loss: Loss) -> dict[str, float]:
        guard.check()
        count = sum(len(d.tokens) for d in data)

        def objective(model, a):
            logprobs = self._logprobs(model, a)
            return token_loss(logprobs, a["old"], a["credit"], loss).sum() / count, logprobs

        total = surprise = gap = 0.0
        for batch in self._microbatches(data):
            arrays = self._arrays([data[i] for i in batch])
            (value, logprobs), grads = nn.value_and_grad(self._model, objective)(self._model, arrays)
            self._grads = grads if self._grads is None else tree_map(mx.add, self._grads, grads)
            drift = mx.abs(logprobs - arrays["old"]).sum()
            surprise_part = -logprobs.sum()
            mx.eval(self._grads, value, drift, surprise_part)
            total += value.item()
            surprise += surprise_part.item() / count
            gap += drift.item() / count
        mx.clear_cache()
        # The policy sampled these tokens itself, so their mean surprise estimates its entropy.
        metrics = {"loss": total, "entropy": surprise, "tokens": float(count)}
        if loss.kind != "sft":
            metrics["sampler_gap"] = gap
        return metrics

    def learn(self, lessons: Sequence[Lesson], aim: Aim) -> tuple[dict[str, float], list[list[np.ndarray]]]:
        guard.check()
        mlx_tree.any_position(self._model)

        def objective(model, a):
            logp, lost = mlx_tree.read(model, self._logits, a)
            return mlx_tree.loss(logp, lost, a) / len(lessons), (logp, lost)

        total = format_ = 0.0
        learned: list[list[np.ndarray]] = [[] for _ in lessons]
        for batch in self._microbatches(lessons):
            chosen = [lessons[i] for i in batch]
            arrays = mlx_tree.arrays(chosen, _worth_sharing(chosen), aim)
            (value, (logp, lost)), grads = nn.value_and_grad(self._model, objective)(self._model, arrays)
            self._grads = grads if self._grads is None else tree_map(mx.add, self._grads, grads)
            mx.eval(self._grads, value, logp, lost)
            total += value.item()
            format_ += lost.item() / len(lessons)
            _hand_out(np.array(logp), lessons, batch, learned)
        mx.clear_cache()
        read = float(sum(len(lesson.tokens) for lesson in lessons))
        return {"loss": total, "format": format_, "tokens": read}, learned

    def weigh(self, lessons: Sequence[Lesson]) -> list[list[np.ndarray]]:
        """Nothing is kept for a gradient, so more fits into memory at once."""
        guard.check()
        mlx_tree.any_position(self._model)
        weighed: list[list[np.ndarray]] = [[] for _ in lessons]
        for batch in self._microbatches(lessons, 4):
            chosen = [lessons[i] for i in batch]
            logp, _ = mlx_tree.read(self._model, self._logits, mlx_tree.arrays(chosen, _worth_sharing(chosen), Aim(0.0, 1.0)))
            mx.eval(logp)
            _hand_out(np.array(logp), lessons, batch, weighed)
        mx.clear_cache()
        return weighed

    def optim_step(self, lr: float, max_grad_norm: float) -> dict[str, float]:
        grads, norm = optim.clip_grad_norm(self._grads, max_grad_norm)
        self._optimizer.learning_rate = lr
        self._optimizer.update(self._model, grads)
        mx.eval(self._model.trainable_parameters(), self._optimizer.state, norm)
        self._grads = None
        return {"grad_norm": norm.item(), "peak_gb": mx.get_peak_memory() / guard.GB}

    # monitoring and state -------------------------------------------------------------------

    def logprobs(self, data: Sequence[Datum]) -> list[list[float]]:
        out: list[list[float]] = [[] for _ in data]
        for batch in self._microbatches(data):
            tokens = iter(self._logprobs(self._model, self._arrays([data[i] for i in batch])).tolist())
            for i in batch:
                out[i] = list(islice(tokens, len(data[i].tokens)))
        mx.clear_cache()
        return out

    def layer_activity(self) -> list[float]:
        """Size of the learned change per transformer layer, ||A B|| over its adapters."""
        sizes = []
        for layer in self._model.layers:
            total = mx.array(0.0)
            for _, module in layer.named_modules():
                if isinstance(module, LoRALinear):
                    a, b = module.lora_a, module.lora_b
                    total = total + ((a.T @ a) * (b @ b.T)).sum()
            sizes.append(mx.sqrt(mx.maximum(total, 0.0)) * self.settings.scale)
        return mx.stack(sizes).tolist()

    def get_state(self) -> dict[str, mx.array]:
        return dict(tree_flatten(self._model.trainable_parameters()))

    def set_state(self, state: dict[str, mx.array]) -> None:
        self._model.update(tree_unflatten(list(state.items())))

    def average(self, state: dict[str, mx.array], keep: float) -> dict[str, mx.array]:
        mixed = {name: keep * state[name] + (1 - keep) * now for name, now in self.get_state().items()}
        mx.eval(mixed)
        return mixed

    def restart(self, state: dict[str, mx.array]) -> None:
        self.set_state(state)
        self._optimizer, self._grads = _optimizer(), None

    def save(self, path: Path) -> None:
        """In mlx-lm's own adapter format: `mlx_lm.generate --adapter-path` and `mlx_lm.fuse` read it."""
        path.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(path / "adapters.safetensors"), self.get_state())
        config = {
            "model": self.settings.repo,
            "fine_tune_type": "lora",
            "num_layers": self.settings.layers,
            "lora_parameters": self._lora,
        }
        (path / "adapter_config.json").write_text(json.dumps(config, indent=2))

    def load(self, path: Path) -> None:
        self.set_state(mx.load(str(path / "adapters.safetensors")))


def _hand_out(logp: np.ndarray, lessons: Sequence[Lesson], batch: Sequence[int], out: list[list[np.ndarray]]) -> None:
    """A batch gives one row of numbers. Every choice of every lesson gets its own again."""
    rest = iter(logp)
    for i in batch:
        out[i] = [np.array(list(islice(rest, len(c.replies)))) for c in lessons[i].tree.choices]


def _optimizer() -> optim.Adam:
    """The rate is set at every step. A new one knows nothing of the gradients before it."""
    return optim.Adam(learning_rate=1e-4, betas=[0.9, 0.95], bias_correction=True)


class _Prompts:
    """Reads what all contexts share once, and equal neighbours once. The generator copies a cache
    when it joins a batch, so all answers to one prompt can start from the same one."""

    def __init__(self, model: nn.Module, contexts: Sequence[list[int]]):
        self._model = model
        self._shared = _shared_prefix(contexts)
        self._root = [ConcatenateKVCache() for _ in model.layers]
        if self._shared:
            model.model(mx.array([contexts[0][: self._shared]]), cache=self._root)
            mx.eval([c.state for c in self._root])
        self._last: tuple[list[int], list[KVCache]] | None = None

    def read(self, context: list[int]) -> list[KVCache]:
        if self._last is None or self._last[0] != context:
            branch = [ConcatenateKVCache() for _ in self._root]
            if self._shared:
                for c, r in zip(branch, self._root, strict=True):
                    c.state = r.state
            if rest := context[self._shared : -1]:
                self._model.model(mx.array([rest]), cache=branch)
            mx.eval([c.state for c in branch])
            self._last = context, [_as_kv_cache(c) for c in branch]
        return self._last[1]


def _shared_prefix(contexts: Sequence[list[int]]) -> int:
    """Length of the common start of all contexts, leaving each at least one token of its own."""
    first, last = min(contexts), max(contexts)
    limit = min(len(c) for c in contexts) - 1
    for i, (a, b) in enumerate(zip(first, last, strict=False)):
        if a != b:
            return min(i, limit)
    return limit


def _worth_sharing(batch: Sequence[Datum | Lesson]) -> int:
    shared = _shared_prefix([d.context for d in batch])
    return shared if shared >= _SHORTEST else 0


def _cost(batch: Sequence[Datum | Lesson]) -> int:
    """Tokens a batch really computes: the shared prompt once, everything else per row."""
    shared = _worth_sharing(batch)
    return shared + len(batch) * (max(len(d.context) + len(d.tokens) for d in batch) - shared)


def _as_kv_cache(cache: ConcatenateKVCache) -> KVCache:
    out = KVCache()
    out.state = (cache.keys, cache.values, cache.offset)
    return out


def token_loss(logprobs: mx.array, old: mx.array, credit: mx.array, loss: Loss) -> mx.array:
    """Per token; `tests/test_mlx.py` checks it against the plain version in `rl/grpo.py`."""
    if loss.kind == "sft":
        return -logprobs * credit
    ratio = mx.exp(logprobs - old)
    clipped = mx.clip(ratio, loss.clip_low, loss.clip_high)
    return -mx.minimum(ratio * credit, clipped * credit)
