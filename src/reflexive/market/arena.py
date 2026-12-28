"""The arena: a synthetic market with planted edges that decay when they are harvested.

Why synthetic first: in real data nobody knows the right answer, so a flat learning curve can
mean "no alpha" or "broken pipeline". Here the truth is known. If the pipeline cannot find a
planted edge, it must not be trusted with a real one.

Every episode is one market window: `HISTORY` bars the policy may see and `HORIZON` bars it may
not. Exactly one of four regimes is active at the decision:

    trend    a persistent drift                     -> momentum earns
    range    a pull back to an anchor price         -> reversion earns
    squeeze  volatility dries up, then a break      -> breakout earns
    noise    nothing to predict                     -> staying flat earns
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

HISTORY = 192
HORIZON = 24

REGIMES = ("trend", "range", "squeeze", "noise")
TREND, RANGE, SQUEEZE, NOISE = range(4)

_BURST_OF_VOLUME = 12
_SQUEEZED_VOL = 0.45
# Inside a squeeze price snaps back hard, so chasing its small moves loses money.
_SQUEEZE_PULL = 0.45
_BREAK_LASTS = 9


@dataclass(frozen=True)
class MarketParams:
    """What is still predictable, per regime (trend, range, squeeze)."""

    edges: tuple[float, float, float] = (0.28, 0.32, 1.0)
    # Share of setups that look right but are already over. Volume tells them apart.
    traps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bar_vol: float = 0.008
    persistence: float = 0.9
    generation: int = 0


@dataclass(frozen=True)
class Episodes:
    """`n` windows; each has one history and `k` independent futures from the same state."""

    history: np.ndarray  # [n, HISTORY] log returns, visible
    volume: np.ndarray  # [n, HISTORY] log volume, visible
    future: np.ndarray  # [n, k, HORIZON] log returns, only the verifier sees them
    regime: np.ndarray  # [n] ground truth, never shown to the policy
    trap: np.ndarray  # [n] bool, ground truth

    def __len__(self) -> int:
        return len(self.history)


def _fat_tails(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Student-t(5) shocks scaled to unit variance."""
    return rng.standard_t(5, shape) / np.sqrt(5 / 3)


def _volatility(rng: np.random.Generator, n: int, bars: int, level: float) -> np.ndarray:
    """Slowly clustering volatility: AR(1) in log space."""
    out = np.empty((n, bars))
    x = 0.15 * rng.standard_normal(n)
    for t in range(bars):
        x = 0.97 * x + 0.15 * np.sqrt(1 - 0.97**2) * rng.standard_normal(n)
        out[:, t] = x
    return level * np.exp(out)


def simulate(
    params: MarketParams,
    rng: np.random.Generator,
    n: int,
    futures: int = 1,
    regimes: np.ndarray | None = None,
) -> Episodes:
    """Draw `n` windows. Several futures per window average out luck: a simulator can replay
    the same decision, a real market cannot (there `futures` is always 1)."""
    regime = rng.integers(0, 4, n) if regimes is None else np.asarray(regimes)
    edge = np.array([*params.edges, 0.0])[regime]
    trap = rng.random(n) < np.array([*params.traps, 0.0])[regime]
    side = rng.choice([-1.0, 1.0], n)

    age = np.where(regime == SQUEEZE, rng.integers(24, 61, n), rng.integers(60, 151, n))
    start = HISTORY - age
    vol = _volatility(rng, n, HISTORY, params.bar_vol)
    shocks = _fat_tails(rng, (n, HISTORY))
    history = np.empty((n, HISTORY))
    away = np.zeros(n)  # log distance from the anchor since the regime began
    for t in range(HISTORY):
        live = t >= start
        sigma = np.where(live & (regime == SQUEEZE), _SQUEEZED_VOL, 1.0) * vol[:, t]
        drift = np.where(live & (regime == TREND), side * edge * sigma, 0.0)
        pull = np.where(regime == RANGE, edge, np.where(regime == SQUEEZE, _SQUEEZE_PULL, 0.0))
        r = drift - np.where(live, pull, 0.0) * away + sigma * shocks[:, t]
        away = np.where(live, away + r, 0.0)
        history[:, t] = r

    future = _futures(params, rng, regime, edge, trap, side, away, vol[:, -1], futures)
    return Episodes(history, _volume(params, rng, history, vol, trap, regime), future, regime, trap)


def _futures(params, rng, regime, edge, trap, side, away, sigma, k) -> np.ndarray:
    n = len(regime)
    shocks = _fat_tails(rng, (n, k, HORIZON))
    ends = np.where(rng.random((n, k)) < params.persistence, HORIZON, rng.integers(1, HORIZON, (n, k)))
    breaks = rng.integers(4, 13, (n, k))
    new_side = rng.choice([-1.0, 1.0], (n, k))
    regime, edge, trap, side, sigma = (a[:, None] for a in (regime, edge, trap, side, sigma))
    x = np.repeat(away[:, None], k, axis=1)
    out = np.empty((n, k, HORIZON))
    for t in range(HORIZON):
        alive = t < ends
        broken = t >= breaks
        quiet = (regime == SQUEEZE) & ~broken
        s = np.where(quiet, _SQUEEZED_VOL, 1.0) * sigma
        # A trap turns against the obvious trade: the trend reverses, the range gives way,
        # the break fails and snaps back.
        trend = np.where(trap, -0.6, 1.0) * side * edge * s
        ranging = np.where(trap, 0.6 * np.sign(x) * edge * s, -edge * x)
        running = t < breaks + _BREAK_LASTS
        breaking = np.where(trap, np.where(t < breaks + 2, 1.0, -0.6), running) * new_side * edge * s
        drift = np.select(
            [regime == TREND, regime == RANGE, (regime == SQUEEZE) & broken, regime == SQUEEZE],
            [trend, ranging, breaking, -_SQUEEZE_PULL * x],
            0.0,
        )
        r = np.where(alive, drift, 0.0) + s * shocks[:, :, t]
        x = x + r
        out[:, :, t] = r
    return out


def _volume(params, rng, history, vol, trap, regime) -> np.ndarray:
    """Log volume follows activity. Once traps exist, real setups come with rising volume and
    traps with fading volume; before that, volume carries no information."""
    volume = 0.35 * np.abs(history) / vol + 0.5 * rng.standard_normal(history.shape)
    if any(params.traps):
        tell = np.where(trap, -0.45, 0.45) * (regime != NOISE)
    else:
        tell = 0.0
    lift = tell + 0.2 * rng.standard_normal(len(history))
    volume[:, -_BURST_OF_VOLUME:] += lift[:, None]
    return volume


def adapt(
    params: MarketParams,
    base: MarketParams,
    harvested: np.ndarray,
    decay: float,
    trap_gain: float,
    recovery: float,
) -> MarketParams:
    """The reflexive step. `harvested[k]` in [0, 1] is the share of regime k's available reward that
    the promoted policy captured.

    What was harvested gets crowded: the edge shrinks and some setups turn into traps. What nobody
    traded recovers towards its original strength, as neglected styles do. So the market keeps
    getting harder for the policy that exists, yet never runs out of things to learn.
    """
    h = np.clip(np.asarray(harvested, float)[:3], 0.0, 1.0)
    edges, traps = [], []
    for e, e0, q, x in zip(params.edges, base.edges, params.traps, h, strict=True):
        edges.append(float(e * (1 - decay * x) + recovery * (e0 - e) * (1 - x)))
        traps.append(float(min(0.5, q * (1 - recovery * (1 - x)) + trap_gain * x)))
    return replace(params, edges=tuple(edges), traps=tuple(traps), generation=params.generation + 1)
