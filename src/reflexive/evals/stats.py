"""Statistics for one question: is this improvement real, or did we look often enough to get lucky?"""

from __future__ import annotations

from math import e, sqrt
from statistics import NormalDist

import numpy as np

_NORMAL = NormalDist()
_EULER = 0.5772156649


def sharpe(x: np.ndarray) -> float:
    """Mean over standard deviation per episode, not annualised."""
    x = np.asarray(x, float)
    spread = x.std(ddof=1) if len(x) > 1 else 0.0
    return float(x.mean() / spread) if spread > 0 else 0.0


def best_of_luck(trials: int, length: int) -> float:
    """Expected highest Sharpe ratio among `trials` policies with no skill at all.

    From Bailey and Lopez de Prado, "The Deflated Sharpe Ratio" (2014). Each skill-less trial is
    given its sampling variance under the null, 1 / (length - 1). Successive checkpoints resemble
    each other, so counting each one as a full trial errs on the strict side.
    """
    if trials < 2:
        return 0.0
    quantile = _NORMAL.inv_cdf
    expected = (1 - _EULER) * quantile(1 - 1 / trials) + _EULER * quantile(1 - 1 / (trials * e))
    return expected / sqrt(length - 1)


def deflated_sharpe(x: np.ndarray, trials: int) -> float:
    """Probability that the true Sharpe ratio is above zero, after charging for every look at the
    held-out set and for skewed, fat-tailed results."""
    x = np.asarray(x, float)
    n = len(x)
    ratio = sharpe(x)
    if n < 3 or x.std() == 0:
        return 0.0
    z = (x - x.mean()) / x.std()
    skew, kurtosis = float((z**3).mean()), float((z**4).mean())
    spread = 1 - skew * ratio + (kurtosis - 1) / 4 * ratio**2
    return _NORMAL.cdf((ratio - best_of_luck(trials, n)) * sqrt(n - 1) / sqrt(max(spread, 1e-9)))


def per_moment(x: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """One result per moment in time. Five coins at the same hour are closer to one bet than to five."""
    _, index = np.unique(clusters, return_inverse=True)
    return np.bincount(index, weights=np.asarray(x, float)) / np.bincount(index)


def paired_gain(
    challenger: np.ndarray,
    champion: np.ndarray,
    clusters: np.ndarray,
    looks: int = 1,
    confidence: float = 0.95,
    draws: int = 4000,
    seed: int = 0,
) -> tuple[float, float]:
    """Mean improvement on identical windows and its one-sided lower bound.

    Both policies trade the same windows, so the market's luck cancels in the difference. Windows
    from the same moment move together (BTC and ETH are one bet, not two), so whole clusters are
    resampled instead of single windows. The bound is lowered by what the luckiest of `looks`
    policies would show without being any better, as in the deflated Sharpe ratio.
    """
    gain = np.asarray(challenger, float) - np.asarray(champion, float)
    ids, index = np.unique(clusters, return_inverse=True)
    sums = np.bincount(index, weights=gain, minlength=len(ids))
    counts = np.bincount(index, minlength=len(ids))
    pick = np.random.default_rng(seed).integers(0, len(ids), (draws, len(ids)))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    luck = best_of_luck(looks, len(ids)) * (sums / counts).std(ddof=1)
    return float(gain.mean()), float(np.quantile(means, 1 - confidence) - luck)
