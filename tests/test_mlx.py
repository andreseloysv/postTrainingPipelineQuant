"""The language-model policy, on the real 0.6B model. Skipped where MLX or memory is missing."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from reflexive.config import Config, Model  # noqa: E402
from reflexive.env.harness import COMPACTED, SYSTEM, describe  # noqa: E402
from reflexive.env.tasks import ArenaForge  # noqa: E402
from reflexive.market.arena import MarketParams  # noqa: E402
from reflexive.policy import guard  # noqa: E402
from reflexive.policy.base import Datum, Loss  # noqa: E402
from reflexive.policy.mlx_policy import MLXPolicy, _Prompts, token_loss  # noqa: E402
from reflexive.rl.grpo import ppo_token_loss  # noqa: E402
from reflexive.rl.orders import BOARD, lesson  # noqa: E402
from reflexive.rl.tree import Aim, lesson_loss  # noqa: E402

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def policy():
    try:
        return MLXPolicy(Model(rank=8, layers=4, rollout_batch=8, memory_gb=3.0))
    except guard.LowMemory as error:
        pytest.skip(str(error))


@pytest.fixture(scope="module")
def exact(policy):
    """The same model computing in 32 bits, where equal maths must give equal numbers."""
    model = MLXPolicy(Model(rank=8, layers=4, rollout_batch=8, memory_gb=3.0))
    model._model.set_dtype(mx.float32)
    rng = np.random.default_rng(0)
    state = {k: mx.array(rng.normal(0, 0.02, v.shape), mx.float32) for k, v in model.get_state().items()}
    model.set_state(state)
    return model


@pytest.fixture(scope="module")
def contexts(policy):
    tasks = ArenaForge(Config(), MarketParams()).train(1, 4)
    return [policy.start(SYSTEM, describe(t), t.snapshot) for t in tasks]


@pytest.fixture(scope="module")
def data(policy, contexts):
    completions = policy.sample(contexts, 40, 1.0)
    credit = [1.0, -0.5, 0.25, -0.75]
    return [Datum(c, d.tokens, d.logprobs, a) for c, d, a in zip(contexts, completions, credit, strict=True)]


def test_a_conversation_only_ever_grows(policy, contexts):
    reply = policy.encode("Testing first.", contexts[0])
    longer = policy.extend(contexts[0], reply, "backtest momentum 24: score +1.0", None)
    assert longer[: len(contexts[0])] == contexts[0]
    assert longer[len(contexts[0]) :][: len(reply.tokens)] == reply.tokens
    text = policy._tokenizer.decode(longer)
    assert text.count("<|im_start|>assistant") == 2
    assert "<|im_end|><|im_end|>" not in text.replace("\n", "")


def test_sampler_and_trainer_agree_on_probabilities(policy, data):
    metrics = policy.forward_backward(data, Loss())
    policy._grads = None
    assert metrics["sampler_gap"] < 0.1


def test_memory_does_not_grow_with_the_number_of_prompts(policy):
    tasks = ArenaForge(Config(), MarketParams()).train(2, 40)
    contexts = [policy.start(SYSTEM, describe(t), t.snapshot) for t in tasks]
    one_prompt = sum(cache.nbytes for cache in _Prompts(policy._model, contexts).read(contexts[0]))

    def answer(n):
        mx.reset_peak_memory()
        return policy.sample(contexts[:n], 12, 0.0), mx.get_peak_memory()

    some, peak_of_24 = answer(24)
    all_, peak_of_40 = answer(40)
    # Reading them all at once would add 16. The peak itself wavers by up to 6 from one time to the next.
    assert peak_of_40 - peak_of_24 < 8 * one_prompt
    assert len(all_) == 40
    assert all(a.tokens for a in all_)
    same = [a.text == b.text for a, b in zip(some, all_, strict=False)]
    assert np.mean(same) >= 0.75  # other neighbours in a batch shift the last bits of 16-bit maths


def test_sharing_the_prompt_gives_the_same_probabilities_as_reading_it_in_full(exact, contexts):
    policy = exact
    replies = [policy.encode(text, contexts[0]) for text in ("Trend is up.", "Stay out, there is nothing here.")]
    batch = [Datum(contexts[0], r.tokens, r.logprobs, 1.0) for r in replies]
    batch.append(Datum(contexts[1], replies[0].tokens, replies[0].logprobs, 1.0))
    shared = policy._logprobs(policy._model, policy._arrays(batch))
    full = []
    for d in batch:
        logits = policy._model(mx.array([[*d.context, *d.tokens]]))[0].astype(mx.float32)
        table = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        full += [table[len(d.context) - 1 + i, token].item() for i, token in enumerate(d.tokens)]
    np.testing.assert_allclose(np.array(shared), full, atol=2e-3)


def test_reading_all_orders_at_once_equals_reading_every_order_alone(exact):
    rng, aim = np.random.default_rng(3), Aim(0.1, 0.3)
    task = ArenaForge(Config(), MarketParams()).train(3, 1)[0]
    one = lesson(exact, task, BOARD, rng.normal(0, 0.2, len(BOARD)), rng)
    tree, rows = one.tree, {}
    for leaf in set(range(len(tree))) - set(tree.parent[1:]):
        path = [leaf]
        while path[-1] > 0:
            path.append(int(tree.parent[path[-1]]))
        words = [int(tree.tokens[node]) for node in path[-2::-1]]
        logits = exact._model(mx.array([[*one.context, *words]]))[0, len(one.context) - 1 :].astype(mx.float32)
        rows |= dict(zip(path[::-1], np.array(logits), strict=True))
    alone = lesson_loss(tree, rows.__getitem__, aim)
    metrics, (learned,) = exact.learn([one], aim)
    assert exact.optim_step(0.0, 1.0)["grad_norm"] > 0
    assert metrics["loss"] == pytest.approx(alone.loss, rel=2e-3)
    assert metrics["format"] == pytest.approx(alone.lost, rel=2e-3)
    for got, expected in zip(learned, alone.logp, strict=True):
        np.testing.assert_allclose(got, expected, atol=5e-3)


def test_weighing_replies_gives_what_learning_them_gives_and_leaves_no_gradient(exact):
    rng = np.random.default_rng(4)
    tasks = ArenaForge(Config(), MarketParams()).train(3, 3)
    some = [lesson(exact, task, BOARD, rng.normal(0, 0.2, len(BOARD)), rng) for task in tasks]
    _, learned = exact.learn(some, Aim(0.1, 0.3))
    exact._grads = None
    together, apart = exact.weigh(some), [exact.weigh([one])[0] for one in some]
    assert exact._grads is None
    for expected, *weighed in zip(learned, together, apart, strict=True):
        for got in weighed:
            for a, b in zip(got, expected, strict=True):
                np.testing.assert_allclose(a, b, atol=5e-3)


def test_prompts_without_a_common_start_and_tiny_replies_can_be_trained(exact, contexts):
    compacted = exact.start(COMPACTED, "SNAPSHOT", None)
    tiny = exact.encode("", contexts[0])
    assert len(tiny.tokens) == 1
    mixed = [Datum(c, tiny.tokens, tiny.logprobs, 1.0) for c in (contexts[0], compacted)]
    exact.settings, before = Model(**{**exact.settings.__dict__, "tokens_per_microbatch": 100_000}), exact.settings
    exact.forward_backward(mixed, Loss())
    assert exact.optim_step(0.0, 1.0)["grad_norm"] > 0
    arrays = exact._arrays(mixed)
    assert arrays["prefix"] is None
    exact.settings = before
    assert len(exact.sample([contexts[0], compacted], 4, 0.0)) == 2


def test_splitting_a_batch_does_not_change_the_gradient(exact, data):
    policy = exact
    gradients = []
    original = policy.settings
    for budget in (100_000, 1):
        policy.settings = Model(**{**original.__dict__, "tokens_per_microbatch": budget})
        policy.forward_backward(data, Loss())
        flat = dict(policy_flat(policy._grads))
        gradients.append(np.concatenate([np.array(flat[k]).ravel() for k in sorted(flat)]))
        policy._grads = None
    policy.settings = original
    whole, split = gradients
    assert np.linalg.norm(whole - split) / np.linalg.norm(whole) < 2e-3


def policy_flat(tree):
    from mlx.utils import tree_flatten

    return tree_flatten(tree)


def totals(policy, data):
    """Log-probability of each whole reply."""
    logprobs = policy.logprobs(data)
    assert [len(p) for p in logprobs] == [len(d.tokens) for d in data]
    return np.array([sum(p) for p in logprobs])


def test_one_step_moves_probability_towards_the_better_answers(policy, data):
    before, state = totals(policy, data), policy.get_state()
    for _ in range(3):
        policy.forward_backward(data, Loss(clip_low=0.0, clip_high=100.0))
        policy.optim_step(3e-4, 1.0)
    after = totals(policy, data)
    for d, b, a in zip(data, before, after, strict=True):
        assert (a - b) * d.advantage > 0
    assert max(policy.layer_activity()[-4:]) > 0 == max(policy.layer_activity()[:-4])
    policy.set_state(state)
    np.testing.assert_allclose(totals(policy, data), before, atol=1e-3)


def test_adapters_survive_saving(policy, data, tmp_path):
    before = totals(policy, data)
    policy.save(tmp_path)
    policy.load(tmp_path)
    np.testing.assert_allclose(totals(policy, data), before, atol=1e-3)
    assert (tmp_path / "adapter_config.json").exists()


def test_an_average_mixes_two_sets_of_adapters(policy):
    now = policy.get_state()
    mixed = policy.average({name: weights + 1 for name, weights in now.items()}, 0.75)
    for name, weights in now.items():
        np.testing.assert_allclose(np.array((mixed[name] - weights).astype(mx.float32)), 0.75, atol=1e-2)


def test_starting_again_takes_the_given_weights_and_a_new_optimizer(policy, data):
    champion = {name: weights + 0 for name, weights in policy.get_state().items()}
    for _ in range(2):  # an optimizer with a past, and weights that have moved on
        policy.forward_backward(data, Loss())
        policy.optim_step(1e-3, 1.0)
    policy.forward_backward(data, Loss())  # gradients that still wait for their step
    policy.restart(champion)
    assert policy._grads is None and policy._optimizer.step.item() == 0
    assert all(mx.array_equal(weights, champion[name]).item() for name, weights in policy.get_state().items())
    # The first step of an optimizer moves every weight by the whole rate, however small its gradient is. Later steps
    # are shorter wherever the gradients of the past disagree.
    policy.forward_backward(data, Loss())
    policy.optim_step(1e-3, 1.0)
    moved = [np.abs(np.array((weights - champion[name]).astype(mx.float32))) for name, weights in policy.get_state().items()]
    moved = np.concatenate([each.ravel() for each in moved])
    assert np.median(moved[moved > 0]) == pytest.approx(1e-3, rel=0.1)
    policy.restart(champion)


def test_the_loss_matches_the_plain_version():
    rng = np.random.default_rng(0)
    new, old, credit = (rng.normal(size=200).astype(np.float32) * s for s in (0.3, 0.3, 1.0))
    ours = token_loss(mx.array(new), mx.array(old), mx.array(credit), Loss())
    np.testing.assert_allclose(np.array(ours), ppo_token_loss(new, old, credit, 0.8, 1.28), rtol=1e-4, atol=1e-5)
