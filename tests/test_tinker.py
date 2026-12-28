"""The GPU adapter against a stand-in for the service.

The stand-in uses the real client's data types and checks what it is sent the way a server would. Its
model is tiny but honest: a softmax over a few complete replies, trained with the same clipped
objective. So the adapter has to get sampling, credit, clipping and probabilities right to learn.
"""

import json

import numpy as np
import pytest

tinker = pytest.importorskip("tinker")

from tinker import types  # noqa: E402

from reflexive.config import RL, Config, Eval, Harness, Model, Warmup  # noqa: E402
from reflexive.pipeline import Pipeline  # noqa: E402
from reflexive.policy.base import Datum, Loss  # noqa: E402
from reflexive.policy.tinker_policy import TinkerPolicy  # noqa: E402
from reflexive.rl.grpo import ppo_token_loss  # noqa: E402
from reflexive.rl.warmup import call_text  # noqa: E402
from reflexive.store import Store  # noqa: E402

END = 0
REPLIES = [call_text("order", k, 24, 0.5, done) for k in range(4) for done in (True, False)]


class Done:
    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


class Tokenizer:
    eos_token_id = END

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return [END if c == "\0" else ord(c) for c in text]

    def decode(self, tokens):
        return "".join(map(chr, tokens))

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, enable_thinking):
        assert add_generation_prompt and not tokenize and not enable_thinking
        return "".join(f"<{m['role']}>{m['content']}\0" for m in messages) + "<assistant>"


MENU = [[*map(ord, text), END] for text in REPLIES]
OPEN = [*map(ord, "<assistant>")]


def logprob(logits, tokens):
    """A reply's whole probability sits on its first token."""
    out = np.zeros(len(tokens))
    out[0] = logits[MENU.index(tokens)] - np.log(np.exp(logits).sum()) if tokens in MENU else -9.0
    return out


class Sampler:
    def __init__(self, logits, seed=0):
        self.logits, self._rng = logits.copy(), np.random.default_rng(seed)

    def sample(self, prompt, num_samples, sampling_params):
        assert isinstance(prompt, types.ModelInput)
        assert sampling_params.stop == [END]
        p = np.exp(self.logits) / np.exp(self.logits).sum()
        greedy = sampling_params.temperature == 0
        picks = [int(p.argmax()) if greedy else int(self._rng.choice(len(p), p=p)) for _ in range(num_samples)]
        return Done(
            types.SampleResponse(
                sequences=[
                    types.SampledSequence(
                        stop_reason="stop",
                        sequence_id=str(k),
                        tokens_np=np.array(MENU[k]),
                        logprobs_np=logprob(self.logits, MENU[k]),
                    )
                    for k in picks
                ]
            )
        )

    def compute_logprobs(self, prompt):
        tokens = prompt.to_ints()
        reply = next(m for m in MENU if tokens[-len(m) :] == m)
        return Done([None] + [-1.0] * (len(tokens) - len(reply) - 1) + logprob(self.logits, reply).tolist())


class Trainer:
    def __init__(self):
        self.logits, self.grad, self.saved = np.zeros(len(MENU)), np.zeros(len(MENU)), []

    def get_tokenizer(self):
        return Tokenizer()

    def save_weights_and_get_sampling_client(self):
        return Done(Sampler(self.logits))

    def save_state(self, name):
        self.saved.append(self.logits.copy())
        return Done(types.SaveWeightsResponse(path=f"tinker://test/{name}"))

    def forward_backward(self, data, loss_fn, loss_fn_config):
        outputs = []
        for d in data:
            inputs = {key: np.array(value.data) for key, value in d.loss_fn_inputs.items()}
            tokens = d.model_input.to_ints()
            wanted = {"cross_entropy": {"target_tokens", "weights"}, "ppo": {"target_tokens", "logprobs", "advantages"}}
            assert set(inputs) == wanted[loss_fn]
            assert all(len(value) == len(tokens) for value in inputs.values())
            target = inputs["target_tokens"].tolist()
            assert tokens[1:] == target[:-1]
            start = next(k for k in range(len(target), 0, -1) if target[k - len(OPEN) : k] == OPEN)
            reply = target[start:]
            new = np.full(len(target), -1.0)
            new[start:] = logprob(self.logits, reply)
            outputs.append({"logprobs": types.TensorData(data=new.astype(np.float32), dtype="float32")})
            credit = inputs["advantages" if loss_fn == "ppo" else "weights"]
            assert not credit[:start].any()  # the prompt carries no credit
            assert len(set(credit[start:])) == 1  # every word of the reply carries the same
            if reply not in MENU:
                continue
            weight = credit[start]
            if loss_fn == "ppo":
                ratio = np.exp(new[start] - inputs["logprobs"][start])
                low, high = loss_fn_config["clip_low_threshold"], loss_fn_config["clip_high_threshold"]
                clipped = np.clip(ratio, low, high)
                weight = ratio * weight if ratio * weight <= clipped * weight else 0.0
            p = np.exp(self.logits) / np.exp(self.logits).sum()
            self.grad += weight * (np.eye(len(MENU))[MENU.index(reply)] - p)
        return Done(types.ForwardBackwardOutput(loss_fn_output_type="logprobs", loss_fn_outputs=outputs))

    def optim_step(self, params):
        assert isinstance(params, types.AdamParams)
        self.logits += 100 * params.learning_rate * self.grad
        self.grad = np.zeros(len(MENU))
        return Done(types.OptimStepResponse(metrics={"grad_norm": 1.0}))


class Service:
    def __init__(self):
        self.trainer = Trainer()

    def create_lora_training_client(self, base_model, rank, seed):
        assert (base_model, rank) == ("test/model", 4)
        return Done(self.trainer)

    def create_training_client_from_state(self, path):
        assert path == "tinker://test/reflexive-1"
        self.trainer.logits = self.trainer.saved[0].copy()
        return Done(self.trainer)


@pytest.fixture
def policy():
    return TinkerPolicy(Model(repo="test/model", rank=4), Service())


def test_answers_come_back_in_order_and_with_their_probabilities(policy):
    first, second = (policy.start("rules", text, None) for text in ("window 1", "window 2"))
    seen = []
    answers = policy.sample([first, second, first], 90, 1.0, lambda i, text, done: seen.append((i, text, done)))
    assert [a.text for a in answers] == [dict((i, t) for i, t, _ in seen)[k] for k in range(3)]
    assert all(a.text in REPLIES and a.tokens[-1] == END for a in answers)
    assert all(sum(a.logprobs) == pytest.approx(-np.log(8)) for a in answers)


def test_a_conversation_only_ever_grows(policy):
    context = policy.start("rules", "window", None)
    reply = policy.encode("hello", context)
    longer = policy.extend(context, reply, "error", None)
    assert longer[: len(context) + 6] == [*context, *reply.tokens]
    assert Tokenizer().decode(longer[len(context) + 6 :]) == "<user>error\0<assistant>"


def test_credit_moves_probability_and_an_older_state_stays_as_it_was(policy):
    context = policy.start("rules", "window", None)
    before = policy.get_state()
    good, bad = (policy.encode(REPLIES[k], context) for k in (0, 3))
    data = [Datum(context, r.tokens, [-np.log(8), *[0.0] * (len(r.tokens) - 1)], a) for r, a in ((good, 1.0), (bad, -1.0))]
    metrics = policy.forward_backward(data, Loss())
    plain = [ppo_token_loss(np.array(d.logprobs), np.array(d.logprobs), d.advantage, 0.8, 1.28) for d in data]
    assert metrics["loss"] == pytest.approx(np.concatenate(plain).mean())
    assert metrics["sampler_gap"] == pytest.approx(0.0, abs=1e-6)
    assert policy.optim_step(0.01, 1.0) == {"grad_norm": 1.0}
    better, worse = (sum(p) for p in policy.logprobs(data))
    assert better > -np.log(8) > worse
    policy.set_state(before)
    assert [sum(p) for p in policy.logprobs(data)] == pytest.approx([-np.log(8)] * 2)


def test_a_checkpoint_is_an_address_that_can_be_loaded(policy, tmp_path):
    policy._trainer.logits[2] = 3.0
    policy.save(tmp_path)
    assert json.loads((tmp_path / "tinker.json").read_text()) == {
        "base_model": "test/model",
        "path": "tinker://test/reflexive-1",
    }
    policy._trainer.logits[:] = 0.0
    policy.load(tmp_path)
    (answer,) = policy.sample([policy.start("rules", "window", None)], 90, 0.0)
    assert answer.text == REPLIES[2]


def test_the_whole_loop_learns_through_the_adapter(monkeypatch, tmp_path):
    monkeypatch.setattr(tinker, "ServiceClient", Service)
    config = Config(
        backend="tinker",
        steps=30,
        harness=Harness(max_turns=1),
        model=Model(repo="test/model", rank=4),
        rl=RL(tasks=8, samples=8, lr=2e-3, kl_weight=0.02),
        warmup=Warmup(demos=16),
        eval=Eval(every=30, tasks=48),
    )
    store = Store(":memory:")
    pipeline = Pipeline(config, store, tmp_path)
    assert pipeline.run() == "finished"
    train = [e for e in store.events(pipeline.run_id) if e["type"] == "train"]
    assert train[0]["finished"] < 0.7  # half of the replies on offer forget is_done
    assert train[-1]["finished"] > 0.95
    assert np.mean([e["reward"] for e in train[-5:]]) > train[0]["reward"] + 0.3
