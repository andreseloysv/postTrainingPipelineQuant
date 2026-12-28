"""The snapshot a policy sees. Computed from the visible history only, scale-free on purpose:
no ticker, no date, no price level, so a model cannot recognise "March 2020" and recall the answer.
"""

from __future__ import annotations

import numpy as np

FEATURES = ("trend_24", "trend_96", "variance_ratio", "vol_ratio", "range_pos", "volume_z")

# What a decision needs, in words, from the lowest to the highest fifth of recent windows.
WORDS = {
    "trend_96": ("no trend", "weak trend", "some trend", "strong trend", "very strong trend"),
    "variance_ratio": (
        "moves revert strongly",
        "moves revert",
        "moves are random",
        "moves persist",
        "moves persist strongly",
    ),
    "vol_ratio": ("very quiet", "quiet", "normal volatility", "lively", "very volatile"),
    "volume_z": ("very low volume", "low volume", "normal volume", "high volume", "very high volume"),
}


def variance_ratio(returns: np.ndarray, q: int = 8) -> np.ndarray:
    """Lo-MacKinlay style: above 1 moves persist, below 1 they revert. Not demeaned, so a steady
    drift counts as persistence."""
    total = np.cumsum(returns, axis=-1)
    padded = np.concatenate([np.zeros((*total.shape[:-1], 1)), total], axis=-1)
    block = padded[..., q:] - padded[..., :-q]
    return (block**2).mean(axis=-1) / (q * (returns**2).mean(axis=-1) + 1e-18)


def snapshot(history: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """[..., HISTORY] -> [..., len(FEATURES)]"""
    recent = history[..., -96:]
    sigma = recent.std(axis=-1) + 1e-12
    price = np.cumsum(recent, axis=-1)
    low, high = price.min(axis=-1), price.max(axis=-1)
    base = volume[..., :-12]
    return np.stack(
        [
            history[..., -24:].sum(axis=-1) / (sigma * np.sqrt(24)),
            recent.sum(axis=-1) / (sigma * np.sqrt(96)),
            variance_ratio(recent),
            history[..., -24:].std(axis=-1) / (history.std(axis=-1) + 1e-12),
            (price[..., -1] - low) / (high - low + 1e-12),
            (volume[..., -12:].mean(axis=-1) - base.mean(axis=-1)) / (base.std(axis=-1) + 1e-12),
        ],
        axis=-1,
    )


def _strength(snapshots: np.ndarray) -> np.ndarray:
    """Trends count by size here; their direction does not change which strategy fits."""
    out = np.array(snapshots, float)
    out[..., :2] = np.abs(out[..., :2])
    return out


def cutoffs(snapshots: np.ndarray) -> np.ndarray:
    """Borders between fifths, per feature, from training windows: [windows, F] -> [4, F]."""
    return np.quantile(_strength(snapshots), (0.2, 0.4, 0.6, 0.8), axis=0)


def in_words(snapshots: np.ndarray, borders: np.ndarray) -> list[tuple[str, ...]]:
    """One phrase per entry of WORDS. To a small model "0.27" is four characters, while it has read
    "moves revert" many times. Five steps keep almost everything a decision needs; `docs/design.md`
    has the measurements for both."""
    steps = (_strength(snapshots)[:, None, :] > borders[None]).sum(axis=1)
    columns = [FEATURES.index(name) for name in WORDS]
    return [tuple(phrases[row[c]] for phrases, c in zip(WORDS.values(), columns, strict=True)) for row in steps]
