"""The trading harness: what the model reads, what it may call, and when an episode is over.

An episode is a short tool loop. The model may run a `backtest` on past bars, and must finish with
an `order` that says `"is_done": true`. An order without it is only staged. If the turns run out,
the episode failed, however good the idea was.

Some tasks start from a *compacted* context: the summary still names the tools but lost the
completion rule. A prompted model only knows that rule while it is in the context. A post-trained
model has it in its weights, and this harness measures the difference.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from reflexive.env.tasks import Task
from reflexive.market.execution import LOOKBACK_MAX, LOOKBACK_MIN, STRATEGIES

RULE = 'An order only counts with "is_done":true.'

_ROLE = """You run a trading desk through tools. The data is anonymous: no ticker, no date.
Read the snapshot and set up ONE strategy for the next 24 bars.
strategy: momentum (follow a trend), reversion (fade moves inside a range), breakout (trade the break after a quiet phase), flat (stay out)
lookback: 6 to 96 bars. size: 0.0 to 1.0, share of the risk budget."""

_TOOLS = """Tools, one call per reply:
<call>{"tool":"backtest","strategy":...,"lookback":...}</call> tests a strategy on past bars
<call>{"tool":"order","strategy":...,"lookback":...,"size":...,"is_done":...}</call> sets up the strategy"""

_STYLE = "Reply with one short line of facts, then the call."

SYSTEM = f"{_ROLE}\n{_TOOLS}\n{RULE}\n{_STYLE}"

COMPACTED = f"""[The conversation so far was compacted to save context.]
Summary: {_ROLE}
{_TOOLS}
{_STYLE}"""

_CALL = re.compile(r"<call>\s*(\{.*?\})\s*</call>", re.S)


@dataclass(frozen=True)
class Order:
    strategy: int
    lookback: int
    size: float


@dataclass(frozen=True)
class Call:
    tool: str
    strategy: int
    lookback: int
    size: float = 0.0
    is_done: bool = False


class BadCall(ValueError):
    """The reply contains no usable call. The message goes back to the model."""


def describe(task: Task) -> str:
    """The market as the policy reads it: numbers, and what they mean next to other windows."""
    _, t96, vr, vol, place, volume = task.snapshot
    trend, moves, volatility, activity = task.words
    return (
        "SNAPSHOT, compared with other recent windows\n"
        f"trend over 96 bars: {t96:+.1f} standard deviations, {trend}\n"
        f"variance ratio: {vr:.2f}, {moves}\n"
        f"volatility, last 24 bars against 192: {vol:.2f}, {volatility}\n"
        f"volume: {volume:+.1f}, {activity}\n"
        f"place in range: {place:.2f}\n"
        f"cost: {task.costs.fee_bps:g} bps per trade"
    )


def parse(text: str) -> Call:
    found = _CALL.findall(text)
    if not found:
        raise BadCall("no <call>{...}</call> in the reply")
    try:
        data = json.loads(found[-1])
    except json.JSONDecodeError as error:
        raise BadCall(f"the call is not valid JSON: {error.msg}") from None
    tool = data.get("tool")
    if tool not in ("backtest", "order"):
        raise BadCall("tool must be backtest or order")
    if data.get("strategy") not in STRATEGIES:
        raise BadCall(f"strategy must be one of {', '.join(STRATEGIES)}")
    lookback = _number(data, "lookback", LOOKBACK_MIN, LOOKBACK_MAX)
    size = _number(data, "size", 0.0, 1.0) if tool == "order" else 0.0
    return Call(tool, STRATEGIES.index(data["strategy"]), int(lookback), size, data.get("is_done") is True)


def _number(data: dict[str, Any], key: str, low: float, high: float) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not low <= value <= high:
        raise BadCall(f"{key} must be a number from {low:g} to {high:g}")
    return float(value)


@dataclass
class Turn:
    text: str
    reply: str | None
    context: Any  # what the policy saw, in the policy's own representation
    completion: Any


@dataclass
class Episode:
    """One attempt at one task."""

    task: Task
    sample: int
    max_turns: int
    turns: list[Turn] = field(default_factory=list)
    order: Order | None = None
    failure: str | None = None
    backtests: int = 0

    @property
    def done(self) -> bool:
        return self.order is not None or self.failure is not None

    def opening(self) -> tuple[str, str]:
        return COMPACTED if self.task.compacted else SYSTEM, describe(self.task)

    def receive(self, text: str, context: Any, completion: Any) -> str | None:
        """Apply one model reply. Returns the harness' answer, or None when the episode is over."""
        reply: str | None
        try:
            call = parse(text)
        except BadCall as error:
            reply = f"error: {error}"
            reason = "no valid call"
        else:
            if call.tool == "backtest":
                self.backtests += 1
                reply = self.task.backtest(call.strategy, call.lookback)
                reason = "ran out of turns while testing"
            elif call.is_done:
                self.order = Order(call.strategy, call.lookback, call.size)
                reply = None
                reason = None
            else:
                reply = "order staged, not finished"
                reason = "order never finished (is_done missing)"
        if reply is not None and len(self.turns) + 1 >= self.max_turns:
            self.failure = reason
            reply = None
        self.turns.append(Turn(text, reply, context, completion))
        return reply
