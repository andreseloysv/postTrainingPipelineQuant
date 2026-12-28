"""Group-relative policy optimisation, the parts that are pure arithmetic.

Why GRPO suits markets: every answer in a group trades the *same* window. The market's own move is
common to all of them and cancels when the group mean is subtracted. What remains is decision
quality. Without that, most of the reward's variance would be luck (see `luck_share`).
"""

from __future__ import annotations

import numpy as np

METHODS = ("centered", "normalized", "leave_one_out", "softmax")


def advantages(rewards: np.ndarray, method: str = "centered", temperature: float = 0.1) -> np.ndarray:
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
        weight = np.exp((r - r.max(axis=1, keepdims=True)) / temperature)
        return r.shape[1] * weight / weight.sum(axis=1, keepdims=True) - 1
    raise ValueError(f"unknown advantage method {method!r}; use one of {', '.join(METHODS)}")


def informative(rewards: np.ndarray, tolerance: float = 1e-6) -> np.ndarray:
    """Groups where at least two answers scored differently. The rest carry no gradient, so they
    are skipped instead of diluting the batch (DAPO's dynamic sampling)."""
    r = np.asarray(rewards, float)
    return (r.max(axis=1) - r.min(axis=1)) > tolerance


def luck_share(rewards: np.ndarray) -> float:
    """Share of reward variance explained by which window was drawn rather than what was decided.
    It is exactly the noise the group baseline removes."""
    r = np.asarray(rewards, float)
    total = r.var()
    return float(r.mean(axis=1).var() / total) if total > 0 else 0.0


def ppo_token_loss(
    logprobs: np.ndarray, old: np.ndarray, advantage: np.ndarray, low: float, high: float
) -> np.ndarray:
    """Clipped surrogate per token. Reference implementation: the MLX loss is tested against it."""
    ratio = np.exp(logprobs - old)
    return -np.minimum(ratio * advantage, np.clip(ratio, low, high) * advantage)
