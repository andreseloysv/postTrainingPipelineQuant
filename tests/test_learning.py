"""Credit assignment, gradients and statistics."""

import numpy as np
import pytest

from reflexive.config import Config
from reflexive.env.tasks import ArenaForge
from reflexive.evals.stats import best_of_luck, deflated_sharpe, paired_gain, sharpe
from reflexive.market.arena import MarketParams
from reflexive.policy.base import Datum, Loss
from reflexive.policy.linear import LinearPolicy
from reflexive.rl.grpo import METHODS, advantages, informative, luck_share, ppo_token_loss
from reflexive.rl.rollout import run_episodes

@pytest.fixture
def rng():
    """A stream per test, so that no test depends on the ones before it."""
    return np.random.default_rng(11)


@pytest.mark.parametrize("method", METHODS)
def test_a_move_shared_by_the_whole_group_earns_no_credit(method, rng):
    skill = rng.normal(size=(6, 8))
    luck = 10 * rng.normal(size=(6, 1))
    np.testing.assert_allclose(advantages(skill + luck, method), advantages(skill, method), atol=1e-9)
    np.testing.assert_allclose(advantages(skill, method).sum(axis=1), 0, atol=1e-9)


def test_leave_one_out_matches_its_definition(rng):
    r = rng.normal(size=(3, 5))
    expected = [[row[j] - np.delete(row, j).mean() for j in range(5)] for row in r]
    np.testing.assert_allclose(advantages(r, "leave_one_out"), expected)


# What four strategies earn in four market states. The second one is right in the second state and a
# disaster in the others.
EARNS = np.array([[0.3, -1.0, 0.2, 0.0], [-0.2, 0.4, -0.6, 0.0], [-0.1, -1.5, 0.3, 0.0], [-0.3, -0.4, -0.3, 0.0]])


def _step(p, method, weight, samples, rng):
    """Policy gradient for one opinion `p` about all states, as credit assigns it."""
    picks = rng.choice(4, (4, samples), p=p)
    value = np.take_along_axis(EARNS, picks, axis=1) - weight * np.log(p[picks] / 0.25)
    credit = advantages(value, method, weight)
    return np.array([(credit * ((picks == a) - p[a])).mean() for a in range(4)])


def test_softmax_credit_points_at_the_best_policy_under_the_charge():
    p, weight = np.array([0.4, 0.05, 0.25, 0.3]), 0.2
    best = np.exp(EARNS / weight)
    best /= best.sum(axis=1, keepdims=True)
    step = _step(p, "softmax", weight, 200_000, np.random.default_rng(0))
    np.testing.assert_allclose(step, best.mean(axis=0) - p, atol=0.01)


@pytest.mark.parametrize(("method", "survives"), [("centered", False), ("softmax", True)])
def test_what_happens_to_a_strategy_that_is_rarely_right_before_states_can_be_told_apart(method, survives):
    rng, z = np.random.default_rng(0), np.zeros(4)
    for _ in range(300):
        p = np.exp(z) / np.exp(z).sum()
        z += 2 * _step(p, method, 0.1, 256, rng)
    assert (p[1] > 0.2) == survives
    assert (p[1] < 0.02) != survives


def test_groups_without_a_difference_are_skipped():
    assert informative(np.array([[1.0, 1.0], [1.0, 2.0]])).tolist() == [False, True]


def test_luck_share_is_the_variance_between_windows():
    assert luck_share(np.array([[1.0, 1.0], [3.0, 3.0]])) == pytest.approx(1.0)
    assert luck_share(np.array([[0.0, 2.0], [0.0, 2.0]])) == pytest.approx(0.0)


@pytest.mark.parametrize("answers", [4, 16])
def test_luck_share_does_not_mistake_few_answers_for_luck(answers):
    rng = np.random.default_rng(0)
    decisions, windows = rng.normal(size=(4000, answers)), rng.normal(size=(4000, 1))
    assert luck_share(decisions) < 0.02
    assert luck_share(decisions * np.sqrt(3) + windows) == pytest.approx(0.25, abs=0.02)


def test_clipping_stops_the_gradient_only_in_the_profitable_direction():
    good, bad = 1.0, -1.0
    ratio_up = np.log(1.5)
    assert ppo_token_loss(ratio_up, 0.0, good, 0.8, 1.28) == pytest.approx(-1.28)
    assert ppo_token_loss(ratio_up, 0.0, bad, 0.8, 1.28) == pytest.approx(1.5)


@pytest.mark.parametrize("kind", ["ppo", "sft"])
def test_gradient_of_the_linear_policy_matches_finite_differences(kind, rng):
    policy = LinearPolicy(0)
    for w in policy._w.values():
        w += rng.normal(0, 0.1, w.shape)
    config = Config()
    groups = run_episodes(policy, ArenaForge(config, MarketParams()).train(1, 3), 2, config, 1.0)
    data = [
        Datum(t.context, t.completion.tokens, t.completion.logprobs, float(rng.normal()))
        for group in groups for e in group for t in e.turns
    ]
    loss = Loss(kind)
    policy.forward_backward(data, loss)
    grad = {h: g.copy() for h, g in policy._grad.items()}
    for head in ("strategy", "size"):
        for index in [(0, 1), (2, 3), (3, 6)]:
            values = []
            for step in (1e-5, -1e-5):
                policy._w[head][index] += step
                values.append(policy.forward_backward(data, loss)["loss"])
                policy._w[head][index] -= step
            assert grad[head][index] == pytest.approx((values[0] - values[1]) / 2e-5, abs=1e-5)


def test_policy_state_survives_saving(tmp_path):
    policy, other = LinearPolicy(0), LinearPolicy(1)
    policy._w["strategy"] += 0.3
    policy.save(tmp_path)
    other.load(tmp_path)
    np.testing.assert_array_equal(policy._w["strategy"], other._w["strategy"])


def test_an_average_mixes_an_earlier_state_with_the_current_weights():
    policy = LinearPolicy(0)
    before = policy.get_state()
    policy._w["size"] += 1.0
    mixed = policy.average(before, 0.75)["w"]["size"]
    np.testing.assert_allclose(mixed, 0.25)
    np.testing.assert_allclose(policy._w["size"], 1.0)


def test_deflation_catches_the_best_of_many_skill_less_policies(rng):
    def best_of(n):
        return max((rng.standard_t(5, 96) for _ in range(n)), key=sharpe)

    picks = [best_of(20) for _ in range(300)]
    naive = np.mean([deflated_sharpe(x, 1) > 0.95 for x in picks])
    honest = np.mean([deflated_sharpe(x, 20) > 0.95 for x in picks])
    assert naive > 0.4
    assert honest < 0.05


def test_deflation_still_lets_real_skill_through(rng):
    x = rng.normal(0.6, 1.0, 96)
    assert deflated_sharpe(x, 20) > 0.95  # what the gate asks for
    assert best_of_luck(1, 96) == 0.0
    assert best_of_luck(50, 96) > best_of_luck(5, 96)


def test_paired_gain_removes_the_luck_both_policies_share(rng):
    luck = 5 * rng.normal(size=96)
    champion = luck + rng.normal(0, 0.2, 96)
    challenger = luck + 0.2 + rng.normal(0, 0.2, 96)
    gain, lower = paired_gain(challenger, champion, np.arange(96))
    assert gain == pytest.approx(0.2, abs=0.1)
    assert lower > 0


def test_a_gain_that_convinces_at_once_does_not_after_many_looks(rng):
    gain = rng.normal(0, 1.0, 192)
    gain += 0.15 - gain.mean()  # two standard errors
    first, twentieth = (paired_gain(gain, np.zeros(192), np.arange(192), looks)[1] for looks in (1, 20))
    assert first > 0 > twentieth


def test_copies_of_one_window_do_not_count_as_evidence(rng):
    gain = rng.normal(0.1, 1.0, 12)
    alone = paired_gain(gain, np.zeros(12), np.arange(12))
    copied = paired_gain(np.repeat(gain, 20), np.zeros(240), np.repeat(np.arange(12), 20))
    assert copied[1] == pytest.approx(alone[1], abs=0.02)
