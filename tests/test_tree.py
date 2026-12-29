"""Learning from every order: the arithmetic, the tree, and both policies that use them."""

import numpy as np
import pytest

from reflexive.config import Config
from reflexive.env.harness import Episode
from reflexive.env.reward import FAILURE
from reflexive.env.tasks import ArenaForge
from reflexive.evals.evaluate import grade
from reflexive.market.arena import MarketParams
from reflexive.policy.linear import LinearPolicy
from reflexive.rl.orders import BOARD, lesson, summary
from reflexive.rl.rollout import judge, observe
from reflexive.rl.tree import Aim, Choice, Lesson, Tree, choice_loss, lesson_loss, targets
from reflexive.rl.warmup import call_text

AIM = Aim(charge=0.1, cover=0.3)


@pytest.fixture(scope="module")
def tasks():
    return ArenaForge(Config(), MarketParams()).train(1, 4)


@pytest.fixture(scope="module")
def rewards(tasks):
    return grade(tasks, BOARD.orders, Config()).rewards.T


def small_tree(rng):
    """Replies of different length, one of them without anything left to decide after the first word."""
    head = [90, 91]
    replies = [[*head, a, 7, b, 8, *tail] for a in (10, 11) for b in (20, 21, 22) for tail in ([30, 9], [31, 6, 9])]
    replies.append([*head, 12, 7, 20, 9])
    which = Choice(replies, rng.normal(0, 0.3, len(replies)), np.array([1 / 18] * 12 + [1 / 3]))
    finish = Choice([replies[3], [*replies[3][:-1], 5]], np.array([0.2, -1.0]), np.array([0.5, 0.5]))
    return Tree([which, finish], [(replies[3], [True] * len(replies[3])), (replies[-1], [True, True, True, True, False, True])])


def test_a_choice_pulls_towards_both_targets():
    choice = Choice([[1], [2], [3]], np.array([0.4, 0.0, -0.5]), np.array([0.25, 0.5, 0.25]))
    average, cover = targets(choice, AIM)
    for target, charge in ((average, 0.1), (cover, 0.3)):
        assert np.exp(target).sum() == pytest.approx(1)
        np.testing.assert_allclose(target - target[1], [np.log(0.5) + 0.4 / charge, 0, np.log(0.5) - 0.5 / charge])
    same = Aim(0.2, 0.2)
    best, _ = targets(choice, same)
    loss, pull = choice_loss(best, choice, same)
    assert loss == pytest.approx(0)
    np.testing.assert_allclose(pull, 0, atol=1e-12, err_msg="nothing is left to learn at the best policy")


def test_the_gradient_of_a_choice_is_right():
    rng = np.random.default_rng(0)
    choice = Choice([[i] for i in range(5)], rng.normal(0, 0.4, 5), rng.dirichlet(np.ones(5)))
    logp = np.log(rng.dirichlet(np.ones(5)))
    _, pull = choice_loss(logp, choice, AIM)
    for i, step in enumerate(np.eye(5) * 1e-6):
        up, down = (choice_loss(logp + s, choice, AIM)[0] for s in (step, -step))
        assert pull[i] == pytest.approx((up - down) / 2e-6, abs=1e-6)


def test_a_tree_reads_every_shared_word_once():
    tree = small_tree(np.random.default_rng(0))
    assert tree.tokens.tolist().count(90) == tree.tokens.tolist().count(91) == 1
    assert sorted(len(s.options) for s in tree.splits) == [2, 2, 2, 2, 2, 2, 2, 3, 3, 3]
    first, *later = [s.weight for s in tree.splits if len(s.options) == 3]
    assert first == pytest.approx(1)
    assert later == pytest.approx([1 / 3, 1 / 3]), "how often an undecided policy gets there"
    assert tree.routes[0][-1] == [(0, 2)], "one word sets it apart, the rest is given"
    assert [len(route) for route in tree.routes[1]] == [1, 1]
    sees = tree.sees()
    for node in range(len(tree)):
        above, up = [node], node
        while (up := tree.parent[up]) >= 0:
            above.append(up)
        assert sorted(above) == np.flatnonzero(sees[node]).tolist()
        assert len(above) == tree.depth[node] + 1
    decided = {s.node for s in tree.splits}
    assert not decided & {node for node, _ in tree.formats}
    said = [token for _, token in tree.formats]
    assert said.count(7) == 2, "only the replies that are spelled out train their format"
    assert 20 not in said, "a word that means nothing is no format"


def test_the_gradient_of_a_lesson_is_right():
    rng = np.random.default_rng(1)
    tree = small_tree(rng)
    logits = {node: rng.normal(size=95) for node in range(len(tree))}
    learned = lesson_loss(tree, logits.__getitem__, AIM)
    assert [np.exp(logp).sum() for logp in learned.logp] == pytest.approx([1, 1])
    assert 0 < learned.lost < learned.loss
    for node, gradient in learned.gradients.items():
        for word in rng.choice(95, 12, replace=False).tolist() + [s for t in tree.splits if t.node == node for s in t.options]:
            change = []
            for step in (1e-5, -1e-5):
                moved = {**logits, node: logits[node] + step * np.eye(95)[word]}
                change.append(lesson_loss(tree, moved.__getitem__, AIM).loss)
            assert gradient[word] == pytest.approx((change[0] - change[1]) / 2e-5, abs=1e-6)


def test_the_table_of_rewards_is_what_the_harness_would_pay(tasks, rewards):
    config = Config()
    for i, task in enumerate(tasks):
        for k in (0, 17, 47, 48):
            order = BOARD.orders[k]
            for is_done, expected in ((True, rewards[i, k]), (False, FAILURE)):
                episode = Episode(task, 0, 1)
                episode.receive(call_text("order", order.strategy, order.lookback, order.size, is_done), None, None)
                assert judge(episode, config).reward == pytest.approx(expected)
    assert BOARD.prior.sum() == pytest.approx(1)


def test_the_fast_policy_computes_what_it_would_sample(tasks, rewards):
    policy, rng = LinearPolicy(3), np.random.default_rng(0)
    policy._w = {head: rng.normal(0, 0.5, w.shape) for head, w in policy._w.items()}
    context = policy.start("", "", observe(Episode(tasks[0], 0, 1)))
    _, strategy, lookback, size, is_done = policy._probs(policy._w, context)
    _, ((logp, *finish),) = policy.learn([lesson(policy, tasks[0], BOARD, rewards[0], rng)], AIM)
    trades = np.einsum("i,j,k->ijk", strategy[:3], lookback, size).ravel()
    np.testing.assert_allclose(np.exp(logp), [*trades, strategy[3]])
    assert [np.exp(choice[0]) for choice in finish] == pytest.approx([is_done[1]] * 2)


def test_the_fast_policy_finds_the_best_order_of_one_window(tasks, rewards):
    policy, rng = LinearPolicy(0), np.random.default_rng(0)
    row = np.where(np.arange(len(BOARD)) == 21, 0.6, -0.4)
    context = policy.start("", "", observe(Episode(tasks[0], 0, 1)))
    for _ in range(200):
        metrics, ((*seen,),) = policy.learn([lesson(policy, tasks[0], BOARD, row, rng)], AIM)
        policy.optim_step(0.1, 1.0)
    now = summary(seen, BOARD, row)
    assert np.exp(seen[0]).argmax() == 21
    assert now["finished"] > 0.95
    assert metrics["format"] < 0.05, "it no longer calls backtests, which are not on the list"
    assert '"strategy":"reversion","lookback":24,"size":0.5,"is_done":true' in policy.sample([context], 0, 0.0)[0].text


@pytest.mark.parametrize("beginning", [40, 0])
def test_one_pass_of_a_transformer_equals_reading_every_reply_alone(beginning):
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen3 import Model, ModelArgs

    from reflexive.policy import mlx_tree
    from reflexive.policy.mlx_policy import MLXPolicy

    def alone(model, lesson):
        """Logits after every node, each read with nothing but the words that lead to it."""
        rows = []
        for node in range(len(lesson.tree)):
            path = []
            while node > 0:
                path.append(int(lesson.tree.tokens[node]))
                node = lesson.tree.parent[node]
            rows.append(model(mx.array([[*lesson.context, *path[::-1]]]))[0, -1])
        return rows

    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(1)
        sizes = {"hidden_size": 48, "num_hidden_layers": 3, "intermediate_size": 96, "vocab_size": 100, "head_dim": 16}
        heads = {"num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 512}
        rest = {"rms_norm_eps": 1e-6, "tie_word_embeddings": True, "rope_theta": 1e6}
        model, rng = Model(ModelArgs(model_type="qwen3", **sizes, **heads, **rest)), np.random.default_rng(2)
        shared = rng.integers(0, 100, beginning).tolist()
        contexts = [[*shared, i, *rng.integers(0, 100, n).tolist()] for i, n in enumerate((17, 21, 18))]
        lessons = [Lesson(context, small_tree(rng)) for context in contexts]

        rows = [[np.array(row, np.float64) for row in alone(model, x)] for x in lessons]
        plain = [lesson_loss(x.tree, row.__getitem__, AIM) for x, row in zip(lessons, rows, strict=True)]

        def slow(model):
            """Has the gradient of the plain version, handed on from the logits to the weights."""
            return sum(
                (row * mx.array(one.gradients[node], mx.float32)).sum()
                for x, one in zip(lessons, plain, strict=True)
                for node, row in enumerate(alone(model, x))
                if node in one.gradients
            )

        _, expected = nn.value_and_grad(model, slow)(model)
        mlx_tree.any_position(model)
        arrays = mlx_tree.arrays(lessons, beginning, AIM)

        def fast(model):
            logp, lost = mlx_tree.read(model, MLXPolicy._logits, arrays)
            return mlx_tree.loss(logp, lost, arrays), (logp, lost)

        (loss, (logp, lost)), got = nn.value_and_grad(model, fast)(model)
        assert loss.item() == pytest.approx(sum(one.loss for one in plain), rel=1e-5)
        assert lost.item() == pytest.approx(sum(one.lost for one in plain), rel=1e-5)
        np.testing.assert_allclose(np.array(logp), np.concatenate([p for one in plain for p in one.logp]), atol=1e-4)
        got = dict(tree_flatten(got))
        for name, gradient in tree_flatten(expected):
            largest = np.abs(np.array(gradient)).max()
            np.testing.assert_allclose(np.array(got[name]), np.array(gradient), atol=1e-4 * largest + 1e-6, err_msg=name)
    finally:
        mx.set_default_device(before)
