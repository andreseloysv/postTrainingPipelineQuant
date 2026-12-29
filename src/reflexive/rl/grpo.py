"""Group-relative policy optimisation, the parts that are pure arithmetic.

Why GRPO suits markets: every answer in a group trades the *same* window. What the window did to
all of them cancels when the group mean is subtracted. What remains is decision quality.
`luck_share` measures how much that removes.
"""

from __future__ import annotations

import numpy as np

METHODS = ("centered", "normalized", "leave_one_out", "softmax")


def advantages(
    rewards: np.ndarray, method: str = "centered", temperature: float = 0.1, policy: np.ndarray | None = None
) -> np.ndarray:
    """[tasks, samples] -> credit per answer; every row sums to zero.

    centered       r - mean. Keeps the scale: a window where the choice hardly matters teaches little.
    normalized     (r - mean) / std. Classic GRPO; blows tiny differences up to full size.
    leave_one_out  r - mean of the others. An unbiased baseline (RLOO); equals centered * n/(n-1).
    softmax        n * softmax(r / temperature) - 1. The others ask what an answer earns on average,
                   this one asks in which windows it is the best. See below.

    With a charge for drifting, `r = reward - weight * log(p / p_start)`, the best policy is
    p*(a) ~ p_start(a) * exp(reward / weight). The first three approach it from the inside
    (they minimise KL(p || p*)): an answer that is right in a quarter of the windows and a disaster in
    the rest is dropped before the policy can learn to tell the windows apart. With
    `temperature = weight`, softmax is the self-normalised estimate of the gradient of KL(p* || p).
    That one covers everything p* covers, so the answer stays in play. The price: exp() favours
    volatile answers when rewards are noisy, so it needs averaged futures or a high temperature.

    `policy` is needed when the policy did not write all answers itself: log(p / q) for each of them, q
    being what the group was drawn from (see `drawn`). Credit is then the share that p* gives an answer
    minus the share that p gives it, both estimated from the same group. So it is zero for every answer
    once p is p*, whoever wrote it.
    """
    r = np.asarray(rewards, float)
    centered = r - r.mean(axis=1, keepdims=True)
    if method == "centered":
        return centered
    if method == "normalized":
        return centered / (r.std(axis=1, keepdims=True) + 1e-6)
    if method == "leave_one_out":
        n = r.shape[1]
        return centered * n / (n - 1)
    if method == "softmax":
        given = 1 / r.shape[1] if policy is None else softmax(policy)
        return r.shape[1] * (softmax(r / temperature) - given)
    raise ValueError(f"unknown advantage method {method!r}; use one of {', '.join(METHODS)}")


def softmax(z: np.ndarray) -> np.ndarray:
    """Shares that add up to one in every row."""
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def drawn(drift: np.ndarray, guests: int) -> np.ndarray:
    """log(q / p_start) for groups whose last `guests` answers come from the warm start: how much likelier
    each answer was to get into its group than to be written by the warm start. `drift` is log(p / p_start).

    Answers of the policy alone cannot show what it no longer tries, and what all of them have in common
    looks free. The warm start still tries everything p* can contain, because p* is made from it. Mixing it
    in also keeps p_start / q, and with it every weight, below samples / guests: a defensive mixture
    (Hesterberg 1995; Owen and Zhou, "Safe and effective importance sampling", 2000).
    """
    if guests == 0:
        return drift
    share = guests / drift.shape[1]
    return np.logaddexp(np.log(1 - share) + drift, np.log(share))


def informative(credit: np.ndarray, tolerance: float = 1e-6) -> np.ndarray:
    """Groups where at least two answers earned different credit. The rest carry no gradient, so they
    are skipped instead of diluting the batch (DAPO's dynamic sampling)."""
    c = np.asarray(credit, float)
    return (c.max(axis=1) - c.min(axis=1)) > tolerance


def luck_share(rewards: np.ndarray) -> float:
    """Share of reward variance that comes with the window and not with the decision: the intraclass
    correlation of a one-way layout. The plain ratio var(window means) / var(all) would say 1/n for n
    answers per window even if windows made no difference, because a mean of n answers is noisy itself."""
    r = np.asarray(rewards, float)
    n = r.shape[1]
    if min(r.shape) < 2 or r.var() == 0:
        return 0.0
    between, within = n * r.mean(axis=1).var(ddof=1), r.var(axis=1, ddof=1).mean()
    return float(max(0.0, (between - within) / (between + (n - 1) * within)))


def ppo_token_loss(
    logprobs: np.ndarray, old: np.ndarray, advantage: np.ndarray, low: float, high: float
) -> np.ndarray:
    """Clipped surrogate per token. Reference implementation: the MLX loss is tested against it."""
    ratio = np.exp(logprobs - old)
    return -np.minimum(ratio * advantage, np.clip(ratio, low, high) * advantage)
