"""The same policy on somebody else's GPUs: a training service that speaks the Tinker API.

The laptop keeps the market, the harness, the verifier and the gate. The service holds the model and
does four things: sample, forward_backward, optim_step and save. That is why `policy/base.py` looks
the way it does, and why nothing above this file changes when the model grows from 0.6B to 200B+.

Written against the `tinker` 0.43 client and tested with a stand-in for the service, using the real
client's data types (`tests/test_tinker.py`). It has not been run against the paid service yet.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from reflexive.config import Model
from reflexive.policy.base import Completion, Datum, Loss, OnText
from reflexive.policy.chat import Chat
from reflexive.rl.tree import Aim, Lesson


class TinkerPolicy(Chat):
    is_language_model = True

    def __init__(self, settings: Model, service: Any = None, seed: int = 0):
        import tinker

        self._types = tinker.types
        self._service = service or tinker.ServiceClient()  # reads TINKER_API_KEY
        self.name = settings.repo.split("/")[-1]
        self.settings = settings
        self._trainer = self._service.create_lora_training_client(
            base_model=settings.repo, rank=settings.rank, seed=seed
        ).result()
        self._tokenizer = self._trainer.get_tokenizer()
        self._end = self._tokenizer.eos_token_id
        self._sampler = self._publish()
        self._version = 0
        self._moved = 0.0

    def _publish(self) -> Any:
        """A sampler with a fixed copy of the current weights."""
        return self._trainer.save_weights_and_get_sampling_client().result()

    # sampling -------------------------------------------------------------------------------

    def sample(
        self, contexts: Sequence[list[int]], max_tokens: int, temperature: float, on_text: OnText | None = None
    ) -> list[Completion]:
        """Equal prompts travel once and ask for several answers. All requests are sent before the
        first one is awaited; the service batches them."""
        types = self._types
        params = types.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=[self._end])
        same: dict[tuple[int, ...], list[int]] = {}
        for i, context in enumerate(contexts):
            same.setdefault(tuple(context), []).append(i)
        requests = [
            (places, self._sampler.sample(types.ModelInput.from_ints(list(context)), len(places), params))
            for context, places in same.items()
        ]
        out: list[Completion | None] = [None] * len(contexts)
        for places, request in requests:
            for i, sequence in zip(places, request.result().sequences, strict=True):
                tokens, logprobs = list(sequence.tokens), list(sequence.logprobs)
                text = self._tokenizer.decode([t for t in tokens if t != self._end]).strip()
                out[i] = Completion(text, tokens, logprobs)
                if on_text is not None:
                    on_text(i, text, True)
        return out

    # training -------------------------------------------------------------------------------

    def _datum(self, d: Datum, loss: Loss) -> Any:
        """One reply as the service wants it: position k predicts token k + 1, and prompt positions
        carry no weight."""
        full = [*d.context, *d.tokens]
        prompt = [0.0] * (len(d.context) - 1)
        credit = [*prompt, *[d.advantage] * len(d.tokens)]
        inputs = {"target_tokens": full[1:]}
        if loss.kind == "sft":
            inputs["weights"] = credit
        else:
            inputs |= {"logprobs": [*prompt, *d.logprobs], "advantages": credit}
        return self._types.Datum(model_input=self._types.ModelInput.from_ints(full[:-1]), loss_fn_inputs=inputs)

    def forward_backward(self, data: Sequence[Datum], loss: Loss) -> dict[str, float]:
        kind, settings = "cross_entropy", None
        if loss.kind != "sft":
            kind = "ppo"
            settings = {"clip_low_threshold": loss.clip_low, "clip_high_threshold": loss.clip_high}
        result = self._trainer.forward_backward([self._datum(d, loss) for d in data], kind, settings).result()
        new = [
            np.array(output["logprobs"].data)[len(d.context) - 1 :]
            for d, output in zip(data, result.loss_fn_outputs, strict=True)
        ]
        count = sum(len(d.tokens) for d in data)
        # The service adds up the loss over all tokens; Adam does not care, people reading the curve do.
        metrics = {"tokens": float(count), "entropy": -float(sum(x.sum() for x in new)) / count}
        if loss.kind == "sft":
            metrics["loss"] = -float(sum((d.advantage * x).sum() for d, x in zip(data, new, strict=True))) / count
        else:
            old = [np.array(d.logprobs) for d in data]
            metrics["sampler_gap"] = float(sum(np.abs(n - o).sum() for n, o in zip(new, old, strict=True))) / count
            total = 0.0
            for d, n, o in zip(data, new, old, strict=True):
                ratio = np.exp(n - o)
                clipped = np.clip(ratio, loss.clip_low, loss.clip_high)
                total -= np.minimum(ratio * d.advantage, clipped * d.advantage).sum()
            metrics["loss"] = float(total) / count
        return metrics

    def learn(self, lessons: Sequence[Lesson], aim: Aim) -> tuple[dict[str, float], list[list[np.ndarray]]]:
        """`Config` refuses this combination before anything is billed."""
        raise NotImplementedError("learning from every order is not written for the hosted service yet")

    def optim_step(self, lr: float, max_grad_norm: float) -> dict[str, float]:
        params = self._types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8, grad_clip_norm=max_grad_norm)
        reported = self._trainer.optim_step(params).result().metrics or {}
        self._sampler = self._publish()
        self._moved += lr
        return {key: float(value) for key, value in reported.items() if key == "grad_norm"}

    # monitoring and state -------------------------------------------------------------------

    def logprobs(self, data: Sequence[Datum]) -> list[list[float]]:
        whole = [self._types.ModelInput.from_ints([*d.context, *d.tokens]) for d in data]
        requests = [self._sampler.compute_logprobs(tokens) for tokens in whole]
        return [request.result()[len(d.context) :] for d, request in zip(data, requests, strict=True)]

    def layer_activity(self) -> list[float]:
        """The service does not show its weights, so the page draws one storey for the whole adapter."""
        return [self._moved]

    def get_state(self) -> Any:
        """For measurements it is enough to swap the sampler; the weights in training stay as they are."""
        return self._sampler

    def set_state(self, state: Any) -> None:
        self._sampler = state

    def average(self, state: Any, keep: float) -> Any:
        """The service has no way to average weights, so exams grade the newest ones."""
        return self._sampler

    def restart(self, state: Any) -> None:
        """`Config` refuses this setting before anything is billed."""
        raise NotImplementedError("starting again at a promotion is not written for the hosted service yet")

    def save(self, path: Path) -> None:
        """The weights stay with the service. What is stored here is the address to load them from."""
        self._version += 1
        saved = self._trainer.save_state(f"reflexive-{self._version}").result()
        path.mkdir(parents=True, exist_ok=True)
        (path / "tinker.json").write_text(json.dumps({"base_model": self.settings.repo, "path": saved.path}, indent=2))

    def load(self, path: Path) -> None:
        address = json.loads((path / "tinker.json").read_text())["path"]
        self._trainer = self._service.create_training_client_from_state(address).result()
        self._sampler = self._publish()
