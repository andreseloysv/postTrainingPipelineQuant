"""Strategies ("tools") and what they really earn after costs.

A language model is far too slow to quote every bar, so it does what a portfolio manager does:
pick a systematic strategy, tune it, and size it. The strategy then trades bar by bar.

Causality is the one rule here: the position held during bar t is computed from closes up to
bar t-1. `tests/test_market.py` changes the future and checks that no earlier position moves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STRATEGIES = ("momentum", "reversion", "breakout", "flat")
MOMENTUM, REVERSION, BREAKOUT, FLAT = range(4)
LOOKBACK_MIN, LOOKBACK_MAX = 6, 96
REFERENCE_BARS = 96


@dataclass(frozen=True)
class Costs:
    fee_bps: float = 4.0
    # Slippage grows with volatility: 5% of one bar's volatility per unit traded.
    slip_vol: float = 0.05

    def per_unit(self, sigma: np.ndarray) -> np.ndarray:
        """Cost of trading one unit, in units of per-bar volatility."""
        return self.fee_bps * 1e-4 / sigma + self.slip_vol


def reference_vol(history: np.ndarray) -> np.ndarray:
    """Volatility known at the decision; positions are sized with it."""
    return history[..., -REFERENCE_BARS:].std(axis=-1) + 1e-12


def positions(strategy: int, lookback: int, history: np.ndarray, future: np.ndarray) -> np.ndarray:
    """Unsized position in [-1, 1] for every future bar. Shapes [..., W], [..., H] -> [..., H]."""
    if strategy == FLAT:
        return np.zeros_like(future)
    w, h = history.shape[-1], future.shape[-1]
    returns = np.concatenate([history, future], axis=-1)
    price = np.cumsum(returns, axis=-1)
    sigma = reference_vol(history)
    out = np.empty_like(future)
    held = np.zeros(future.shape[:-1])
    for j in range(h):
        last = w + j - 1  # the newest close the strategy may use for bar w + j
        window = price[..., last - lookback + 1 : last + 1]
        if strategy == MOMENTUM:
            # Skips the newest quarter, like 12-1 momentum: steadier in a trend, late to a break.
            skip = lookback // 4
            move = price[..., last - skip] - price[..., last - lookback]
            held = np.clip(move / (sigma * np.sqrt(lookback - skip)), -1, 1)
        elif strategy == REVERSION:
            spread = window.std(axis=-1) + 1e-12
            held = -np.clip((price[..., last] - window.mean(axis=-1)) / spread, -1, 1)
        else:
            before = price[..., last - lookback : last]
            up = price[..., last] > before.max(axis=-1)
            down = price[..., last] < before.min(axis=-1)
            held = np.where(up, 1.0, np.where(down, -1.0, held))
        out[..., j] = held
    return out


def pnl(position: np.ndarray, future: np.ndarray, sigma: np.ndarray, costs: Costs) -> np.ndarray:
    """Net result per bar in units of per-bar volatility, entry and exit included."""
    traded = np.abs(np.diff(position, axis=-1, prepend=0.0))
    traded[..., -1] += np.abs(position[..., -1])
    scale = sigma[..., None]
    return position * future / scale - costs.per_unit(scale) * traded
