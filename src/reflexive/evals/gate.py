"""The promotion gate. A checkpoint becomes champion only if every check passes."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from reflexive.config import Eval
from reflexive.evals.evaluate import Report
from reflexive.evals.stats import deflated_sharpe, paired_gain, per_moment

_PLACEBO_LIMIT = 3.0


@dataclass(frozen=True)
class Check:
    name: str
    value: float
    limit: float
    passed: bool
    says: str


@dataclass(frozen=True)
class Decision:
    checks: tuple[Check, ...]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "checks": [asdict(check) for check in self.checks]}


def decide(
    report: Report, champion: np.ndarray, fixed: np.ndarray, trials: int, kl: float, config: Eval
) -> Decision:
    """`champion` and `fixed` are the rewards of the current champion and of the best fixed order on
    the same windows; `trials` counts the looks at this held-out set, this one included."""
    gain, lower = paired_gain(report.rewards, champion, report.clusters, trials, config.confidence)
    edge, edge_lower = paired_gain(report.rewards, fixed, report.clusters, trials, config.confidence)
    skill = deflated_sharpe(per_moment(report.rewards, report.clusters), trials)
    return Decision(
        (
            Check(
                "beats the champion", lower, 0.0, lower > 0,
                f"gain {gain:+.3f} on the same windows, lower bound {lower:+.3f}",
            ),
            Check(
                "beats one fixed rule", edge_lower, 0.0, edge_lower > 0,
                f"{edge:+.3f} over the best single order, lower bound {edge_lower:+.3f}",
            ),
            Check(
                "not a lucky draw", skill, config.confidence, skill >= config.confidence,
                f"deflated Sharpe {skill:.3f} after {trials} look{'s' if trials > 1 else ''}",
            ),
            Check(
                "cannot see the future", abs(report.placebo_z), _PLACEBO_LIMIT, abs(report.placebo_z) < _PLACEBO_LIMIT,
                f"placebo z-score {report.placebo_z:+.2f} on sign-shuffled futures",
            ),
            Check(
                "finishes its orders", min(report.finished, report.finished_compacted), config.min_finish_rate,
                min(report.finished, report.finished_compacted) >= config.min_finish_rate,
                f"{report.finished:.0%} with the rule in context, {report.finished_compacted:.0%} after compaction",
            ),
            Check(
                "still speaks the same language", kl, config.max_kl, kl <= config.max_kl,
                f"{kl:.1f} nats per reply away from the warm start",
            ),
        )
    )
