"""The verifier: turns a submitted order into a number, using bars the policy never saw.

    utility = (sum(x) - risk_aversion / 2 * sum(x^2)) / sqrt(bars)

`x` is the net result per bar in units of volatility, after fees and slippage. The first term pays
for being right, the second charges for risk, so doubling a bet does not double the reward and the
best size is proportional to edge over variance (the Kelly idea). Raw profit would teach a model to
gamble: one lucky maximum-size bet would beat ten good small ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reflexive.market.execution import Costs, pnl, positions, reference_vol

# No valid, finished order. Staying flat earns 0 and is always available, so failing never pays.
FAILURE = -1.0
_LIMIT = 3.0


@dataclass(frozen=True)
class Verdict:
    reward: float
    bars: np.ndarray  # [HORIZON] net result per bar, averaged over futures
    # reward = gross - cost - risk - research
    gross: float
    cost: float
    risk: float
    research: float = 0.0


def weigh(total: np.ndarray, squares: np.ndarray, bars: int, risk_aversion: float) -> np.ndarray:
    """The utility from the sums of `x` and `x^2`. Averages of these sums over futures give its average."""
    return (total - 0.5 * risk_aversion * squares) / np.sqrt(bars)


def utility(x: np.ndarray, risk_aversion: float) -> np.ndarray:
    return weigh(x.sum(axis=-1), (x**2).sum(axis=-1), x.shape[-1], risk_aversion)


def bounded(reward: np.ndarray) -> np.ndarray:
    return np.clip(reward, -_LIMIT, _LIMIT)


def verify(
    history: np.ndarray,
    futures: np.ndarray,
    strategy: int,
    lookback: int,
    size: float,
    costs: Costs,
    risk_aversion: float,
) -> Verdict:
    """Score one order on every future of one window. `history` [W], `futures` [K, H]."""
    k = len(futures)
    past = np.repeat(history[None], k, axis=0)
    sigma = reference_vol(past)
    held = size * positions(strategy, lookback, past, futures)
    x = pnl(held, futures, sigma, costs)
    gross = (held * futures / sigma[:, None]).sum(axis=-1).mean()
    root = np.sqrt(futures.shape[-1])
    return Verdict(
        reward=float(bounded(utility(x, risk_aversion).mean())),
        bars=x.mean(axis=0),
        gross=float(gross / root),
        cost=float((gross - x.sum(axis=-1).mean()) / root),
        risk=float(0.5 * risk_aversion * (x**2).sum(axis=-1).mean() / root),
    )
