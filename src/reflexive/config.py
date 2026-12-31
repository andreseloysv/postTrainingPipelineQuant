"""One frozen config per run, read from TOML. Its hash is stored with every result."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path


@dataclass(frozen=True)
class Market:
    source: str = "arena"  # "arena" (planted edges, adapts) or "real" (Binance history, walk-forward)
    edges: tuple[float, float, float] = (0.28, 0.32, 1.0)
    futures: int = 4  # futures averaged per decision; forced to 1 on real data
    fee_bps: float = 4.0
    slip_vol: float = 0.05
    risk_aversion: float = 0.3
    decay: float = 0.22  # how much of a harvested edge disappears when a policy is promoted
    trap_gain: float = 0.22  # and how many of its setups turn into traps
    recovery: float = 0.3  # how fast an edge nobody trades comes back
    # What is true at the exchange of the arena and missing in the replay that grades the training windows: what orders
    # of one's own do to the price (see `Costs.impact`), and how far a fill lands from the expected price, both in units
    # of one bar's volatility. Exams are traded with the impact.
    impact: float = 0.0
    fill_noise: float = 0.0
    # Only for source = "real":
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT")
    start: str = "2022-01-01"
    judge_from: str = "2025-06-01"  # must lie after `Model.released`
    fold_days: int = 90
    embargo_days: int = 7


@dataclass(frozen=True)
class Harness:
    max_turns: int = 3
    max_tokens: int = 96
    backtest_cost: float = 0.02  # research is not free
    compacted_rate: float = 0.25  # share of tasks whose context lost the completion rule


@dataclass(frozen=True)
class RL:
    # "answers": the policy writes some answers to every task and they are compared (GRPO).
    # "orders": the verifier grades every order on the list and nothing is sampled; see rl/orders.py
    learn_from: str = "answers"
    tasks: int = 4  # groups per step, one per regime in the arena
    samples: int = 8  # answers per task, compared with each other
    # How many of them the warm start writes. What the policy no longer tries stays in play that way, and
    # habits that all of its own answers share get a price. Needs softmax credit; see rl/grpo.py
    warm_samples: int = 0
    lr: float = 2e-4
    # Steps until the full rate is reached. The first batches say little, and at full rate they can wipe
    # out a strategy before the policy has learned when it is right.
    ramp: int = 0
    settle: float = 1.0  # share of the rate that is left at the last step; it falls in a straight line
    temperature: float = 1.0
    # "centered" (Dr. GRPO), "normalized" (GRPO), "leave_one_out" (RLOO) or "softmax"; see rl/grpo.py
    advantage: str = "centered"
    # Charge per nat of KL to the warm start. The warm start is undecided on purpose, so this works as
    # an entropy bonus on the decisions. Without it the policy settles on one strategy for everything.
    kl_weight: float = 0.05
    # Only for "orders": the same charge for the half of the signal that keeps every good order in play. With a teacher
    # this half is enough, and kl_weight = 0 leaves the other one out.
    cover: float = 0.3
    # Only for "orders": count both charges in what the best order of a window earns on average in the training
    # windows of the current market. A harder market pays less. With a fixed charge being undecided gets cheaper
    # and cheaper in comparison, and an undecided policy earns most by staying out.
    relative: bool = False
    # The sizes that demonstrations use and the list of orders holds: every multiple of this step up to 1.0.
    # 0.25 makes a list of 49 orders, 0.05 one of 241 and 0.01 one of 1,201.
    size_step: float = 0.25
    # Only for "orders": place one real order per window and learn from it what the replay gets wrong; see rl/gap.py
    learn_gap: bool = False
    # Only for "orders": replay this many windows whenever a market opens, and teach what every order earns there on average
    # where the prompt says the same. With 0 every window teaches its own results. See rl/teacher.py
    teacher: int = 0
    clip_low: float = 0.8
    clip_high: float = 1.28  # DAPO: more room upwards keeps rare good answers alive
    epochs: int = 1
    max_grad_norm: float = 1.0
    # Exams and champions use a running average of the weights; 0 grades every step as it is. One step
    # can swing a small model's taste for a strategy by tens of percent, and an exam would measure that.
    average: float = 0.0
    # Start again at every promotion: the training goes on from the champion, which holds the averaged weights, and the
    # optimizer forgets the market before. Without this it goes on from its newest weights and keeps the optimizer.
    restart: bool = False


@dataclass(frozen=True)
class Warmup:
    demos: int = 192  # format only: every decision in a demo is random
    epochs: int = 1
    batch: int = 16
    lr: float = 3e-4


@dataclass(frozen=True)
class Eval:
    every: int = 10
    tasks: int = 192  # enough to recognise a clear improvement; see docs/design.md
    futures: int = 8
    confidence: float = 0.95
    min_finish_rate: float = 0.95
    # Nats per reply. The decisions alone can account for about 5; far more means the language changed.
    max_kl: float = 12.0


@dataclass(frozen=True)
class Model:
    repo: str = "mlx-community/Qwen3-0.6B-4bit"
    released: str = "2025-04-28"  # it may have read about any day before this one
    rank: int = 16
    layers: int = 16
    scale: float = 10.0
    rollout_batch: int = 16
    tokens_per_microbatch: int = 1600
    memory_gb: float = 4.0  # budget, kept to within a few percent; see policy/guard.py


@dataclass(frozen=True)
class Config:
    name: str = "dry-run"
    says: str = ""  # one sentence for the page
    backend: str = "linear"  # "linear", "mlx" or "tinker"
    seed: int = 7
    steps: int = 60
    market: Market = field(default_factory=Market)
    harness: Harness = field(default_factory=Harness)
    rl: RL = field(default_factory=RL)
    warmup: Warmup = field(default_factory=Warmup)
    eval: Eval = field(default_factory=Eval)
    model: Model = field(default_factory=Model)

    def __post_init__(self):
        if self.rl.learn_from not in ("answers", "orders"):
            raise ValueError(f"unknown learn_from {self.rl.learn_from!r}; use answers or orders")
        charged = self.rl.kl_weight > 0 or self.rl.kl_weight == 0 and self.rl.teacher
        if self.rl.learn_from == "orders" and (self.rl.cover <= 0 or not charged):
            raise ValueError("learning from every order needs kl_weight and cover above 0, only a teacher can do without kl_weight")
        steps = 1 / self.rl.size_step if self.rl.size_step > 0 else 0
        if round(steps) not in (4, 20, 100) or abs(steps - round(steps)) > 1e-9:
            raise ValueError("size_step must be 0.25, 0.05 or 0.01")
        if self.rl.learn_gap and self.rl.learn_from != "orders":
            raise ValueError("learning the gap corrects the grades of a whole list, it needs learn_from = orders")
        if self.rl.teacher and self.rl.learn_from != "orders":
            raise ValueError("a teacher grades the orders of a list, it needs learn_from = orders")
        if self.market.source == "real" and (self.rl.learn_gap or self.market.impact or self.market.fill_noise):
            raise ValueError("recorded prices hold no orders of your own: impact, fill_noise and learn_gap need the arena")
        if self.rl.relative and self.rl.learn_from != "orders":
            raise ValueError("charges relative to the market need learn_from = orders")
        if self.rl.learn_from == "orders" and self.backend == "tinker":
            raise ValueError("learning from every order is not written for the hosted service yet, use learn_from = answers")
        if self.rl.restart and self.backend == "tinker":
            raise ValueError("starting again at a promotion is not written for the hosted service yet, leave restart out")
        if self.rl.advantage == "softmax" and self.rl.kl_weight <= 0:
            raise ValueError("softmax credit needs a charge for drifting, set kl_weight above 0")
        if self.rl.warm_samples and self.rl.advantage != "softmax":
            raise ValueError("answers of the warm start (warm_samples) need softmax credit")
        if not 0 <= self.rl.warm_samples < self.rl.samples:
            raise ValueError("warm_samples must leave at least one of the samples to the policy")
        if self.market.source == "real" and self.backend != "linear" and self.market.judge_from <= self.model.released:
            raise ValueError(
                f"judge_from is {self.market.judge_from}, but {self.model.repo} was released on {self.model.released} "
                "and may have read about earlier days"
            )

    def digest(self) -> str:
        """Identifies the settings; what a run is called does not matter."""
        settings = {key: value for key, value in asdict(self).items() if key not in ("name", "says")}
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        return asdict(self)


def _build(cls, data: dict):
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} setting: {', '.join(sorted(unknown))}")
    sections = {"market": Market, "harness": Harness, "rl": RL, "warmup": Warmup, "eval": Eval, "model": Model}
    values = {}
    for key, value in data.items():
        if isinstance(value, dict):
            value = _build(sections[key], value)
        elif isinstance(value, list):
            value = tuple(value)
        values[key] = value
    return cls(**values)


def load(path: str | Path, **overrides) -> Config:
    config = _build(Config, tomllib.loads(Path(path).read_text()))
    given = {k: v for k, v in overrides.items() if v is not None}
    return replace(config, **given)
