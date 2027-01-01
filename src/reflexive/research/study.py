"""One run: a model learns to do research, a gate decides which state of it counts, and one exam at the end.

Nothing here trades. The model is paid for the laws that it names, by months that came after. The pay is the same signal that a
trading model would get, without its two problems: a law is judged on thousands of hours and not on one trade, and a law that is
known already pays nothing, so the lessons get harder as the knowledge grows.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from reflexive.config import Model
from reflexive.evals.gate import Check, Decision
from reflexive.evals.stats import paired_gain
from reflexive.research import pooled, rivals
from reflexive.research.laws import NAMES, PLACE
from reflexive.research.learners import ByNumbers, ByWords, Learner
from reflexive.research.steps import DEPTH, KINDS, LINES, NONE, OF, Step, Workers, hidden_step, lesson_steps, real_steps
from reflexive.research.worlds import PRICE, Library
from reflexive.rl.tree import Aim
from reflexive.store import Store

_KEEPS = 0.9  # of the average over the last steps, the state that gate and exam look at
STRENGTHS = (0.0, 0.15, 0.3, 0.45, 0.6)  # of hidden laws; 0.3 makes moves 35% larger when the law reads one
_WORDS = np.append(OF, -1)  # the line that a law reads, and -1 for none


@dataclass(frozen=True)
class Settings:
    name: str = "researcher"
    learner: str = "words"  # "words", the language model, or "numbers", the small reader in its place
    seed: int = 1
    steps: int = 320
    batch: int = 16
    every: int = 80  # steps between two gates
    rate: float = 3e-4
    ramp: int = 10
    settle: float = 0.2  # share of the rate that is left at the last step
    charge: float = 0.05  # see `Aim` in rl/tree.py: what earns most on average,
    cover: float = 0.1  # and what was right here
    scale: float = 3.0  # nats per 1,000 coin-hours: a law that pays less is no full success, even if nothing pays more
    invented: float = 0.5  # share of the quantities with a name that was made up
    mixed: bool = False  # the lines of the notes stand in an order by lot, otherwise the one with the clearest law comes first
    gate_worlds: int = 100
    exam_worlds: int = 320
    confidence: float = 0.95
    model: Model = field(default_factory=lambda: Model(memory_gb=5.0))


class Study:
    def __init__(self, settings: Settings, store: Store, root: Path = Path("runs"), stop: threading.Event | None = None):
        self.settings, self.store, self.root = settings, store, root
        self.stop = stop or threading.Event()
        self.run_id = store.start_run(settings.name, asdict(settings), settings.learner)
        self.folder = root / "research" / f"run-{self.run_id}"
        self.step, self.promoted = 0, 0
        self._began = time.time()

    def _emit(self, type_: str, **payload) -> None:
        self.store.emit(self.run_id, type_, {"step": self.step, "seconds": time.time() - self._began, **payload})

    def run(self) -> str:
        status = "failed"
        try:
            self._prepare()
            self._learn()
            self._exam()
            status = "stopped" if self.stop.is_set() else "finished"
        except Exception as error:
            self._emit("failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            self.store.end_run(self.run_id, status)
        self._emit("finished", status=status)
        return status

    def _prepare(self) -> None:
        s = self.settings
        with Workers() as workers:
            pooled.prepare(workers)
            worlds = s.steps * s.batch // DEPTH + 1
            self.lessons = self._asked(workers.steps(lesson_steps, [(i, s.seed) for i in range(worlds)]))
            # Every run is judged by the same questions
            self.gate_steps = self._asked([
                *workers.steps(real_steps, [(i, 1, "gate") for i in range(s.gate_worlds)]),
                *workers.steps(real_steps, [(i, 4, "gate", False, True) for i in range(s.gate_worlds * 2 // 5)]),
                *workers.steps(hidden_step, [(i, 2, "gate", kind, 0.4) for i in range(s.gate_worlds * 3 // 10) for kind in ("clock", "turnover")]),
                *workers.steps(real_steps, [(i, 3, "gate", True, i % 2 == 1) for i in range(s.gate_worlds * 3 // 10)]),
            ])
        self._simple = {"fixed list": rivals.fixed_list(self.lessons), "first line": rivals.first_line(self.lessons, s.scale)}
        self.learner = self._make_learner()
        self._emit(
            "started", name=s.name, learner=self.learner.name, settings=asdict(s), lessons=len(self.lessons), questions=len(self.gate_steps),
            lines=LINES, laws=len(NAMES), price=PRICE,
        )
        self._average = self.learner.get_state()
        self._report("start")
        for name, way in {"full search": rivals.full_search, "hindsight": rivals.hindsight}.items():
            self._report(name, way)
        # The first champion is the better one of two simple rules: to know a good list and read nothing, or to read and know nothing
        earned = [self._report(name, way)["earned"] for name, way in self._simple.items()]
        self._champion, self._champion_earned = None, max(earned, key=np.mean)

    def _asked(self, steps: list[Step]) -> list[Step]:
        return [replace(step, mixed=True) for step in steps] if self.settings.mixed else steps

    def _make_learner(self) -> Learner:
        if self.settings.learner == "numbers":
            return ByNumbers()
        if self.settings.learner == "words":
            from reflexive.policy.mlx_policy import MLXPolicy

            return ByWords(MLXPolicy(self.settings.model, self.settings.seed), self.settings.invented)
        raise ValueError(f"unknown learner {self.settings.learner!r}; use words or numbers")

    def _learn(self) -> None:
        s, rng = self.settings, np.random.default_rng([self.settings.seed, 4])
        order, aim = rng.permutation(len(self.lessons)), Aim(s.charge, s.cover)
        lost = []
        for self.step in range(1, s.steps + 1):
            if self.stop.is_set():
                return
            batch = [self.lessons[i] for i in order[np.arange((self.step - 1) * s.batch, self.step * s.batch) % len(order)]]
            rate = s.rate * min(1, self.step / s.ramp) * (1 - (1 - s.settle) * self.step / s.steps)
            metrics = self.learner.learn(batch, aim, s.scale, rate, rng)
            self._average = self.learner.average(self._average, _KEEPS) if self.step > 1 else self.learner.get_state()
            lost = [*lost[-9:], metrics["format"]]
            self._emit("learned", rate=rate, **metrics)
            if self.step % s.every == 0:
                self._gate(float(np.mean(lost)))

    def _report(self, name: str, way=None) -> dict:
        """Answers the questions of the gate."""
        s, steps = self.settings, self.gate_steps
        named = rivals.choose(steps, (way or self.learner.scores)(steps))
        earned = np.array([rivals.rewards(x.pays, s.scale)[k] for x, k in zip(steps, named, strict=True)])
        report = {"earned": earned, "named": named, **_found(steps, named)}
        self._emit("report", name=name, score=earned.mean(), **{k: v for k, v in report.items() if k not in ("earned", "named")})
        return report

    def _gate(self, lost: float) -> None:
        now = self.learner.get_state()
        self.learner.set_state(self._average)
        report = self._report("learner")
        self.learner.set_state(now)
        steps, s = self.gate_steps, self.settings
        moments = np.array([x.moment for x in steps])
        looks = self.store.look(self.run_id, [f"gate {s.gate_worlds}"], self.step, float(report["earned"].mean()), 0.0)
        gain, least = paired_gain(report["earned"], self._champion_earned, moments, looks, s.confidence)
        decision = Decision((
            Check("beats the champion", least, 0.0, least > 0, f"earns {gain:+.3f} more of what can be earned, at least {least:+.3f}"),
            Check("finds what was hidden", report["hidden"], 0.4, report["hidden"] >= 0.4, f"names {report['hidden']:.0%} of the laws that were put there"),
            Check("knows when to stop", report["silent"], 0.7, report["silent"] >= 0.7, f"says none to {report['silent']:.0%} of the questions about shuffled prices"),
            Check("keeps to the format", lost, 0.1, lost <= 0.1, f"{lost:.3f} nats per answer go to words that are no answer"),
        ))
        self._emit("gate", looks=looks, promoted=decision.passed, **decision.to_dict())
        if decision.passed:
            self.promoted += 1
            self._champion, self._champion_earned = self._average, report["earned"]
            self.learner.set_state(self._champion)
            self.learner.save(self.folder / f"champion-{self.promoted}")
            self.learner.set_state(now)

    # the exam -------------------------------------------------------------------------------

    def _exam(self) -> None:
        """Coins and months that no lesson and no gate has seen. Taken once, by the last champion."""
        if self.stop.is_set():
            return
        s = self.settings
        self.learner.set_state(self._average if self._champion is None else self._champion)
        self.learner.save(self.folder / "examined")
        small, rng = small_reader(self.lessons, s), np.random.default_rng(0)
        ways = {
            "learner": self.learner.scores, "small reader": small.scores, **self._simple, "full search": rivals.full_search,
            "30 tries by lot": rivals.some_tries(30, rng), "hindsight": rivals.hindsight,
        }
        with Workers() as workers:
            questions = {"real": workers.steps(real_steps, [(i, 1, "exam") for i in range(s.exam_worlds)]),
                         "real, house": workers.steps(real_steps, [(i, 5, "exam", False, True) for i in range(s.exam_worlds // 2)]),
                         "shuffled": workers.steps(real_steps, [(i, 2, "exam", True, i % 2 == 1) for i in range(s.exam_worlds // 4)])}
            for kind in KINDS:
                for strength in STRENGTHS:
                    questions[f"{kind} {strength}"] = workers.steps(hidden_step, [(i, 3, "exam", kind, strength) for i in range(s.exam_worlds // 8)])
            questions, kept = {name: self._asked(steps) for name, steps in questions.items()}, {}
            for name, steps in questions.items():
                for who, way in ways.items():
                    scores = way(steps)
                    named = rivals.choose(steps, scores)
                    if who in ("learner", "small reader", "fixed list"):
                        kept[f"{who}, {name}"] = scores.astype(np.float32)
                    self._emit("exam", part=name, who=who, **_verdict(steps, named))
            # What the notes give away: the names of what they speak of, and the place of the clearest line
            other = [replace(step, mixed=not s.mixed) for step in questions["real"]]
            for who, reader in (("learner", self.learner), ("small reader", small)):
                for name, steps, names in (("no names", questions["real"], False), ("clearest line first" if s.mixed else "lines by lot", other, True)):
                    self._emit("exam", part=name, who=who, **_verdict(steps, rivals.choose(steps, reader.scores(steps, names=names))))
            np.savez_compressed(self.folder / "exam.npz", **kept)
            markets = Library()
            for part, count in (("exam", s.exam_worlds // 4), *((part, min(len(markets.alone(part)), 40)) for part in ("shares", "coins, same months"))):
                self._emit("programme", part=part, who="house model", laws=[[]] * count, explains=workers.all(pooled.explains, [(i, 4, part) for i in range(count)]))
                for house in (False, True):
                    for who, way in ways.items():
                        known, worth = workers.programmes(lambda steps, way=way: rivals.choose(steps, way(self._asked(steps))), count, 4, part, house)
                        self._emit("programme", part=part + ", house" * house, who=who, laws=[[NAMES[k] for k in some] for some in known], explains=worth)


def small_reader(lessons: list[Step], s: Settings) -> ByNumbers:
    """It sees every lesson once, as the language model does."""
    small, order = ByNumbers(), np.random.default_rng([s.seed, 5]).permutation(len(lessons))
    for k in range(len(order) // 16):
        small.learn([lessons[i] for i in order[k * 16 : (k + 1) * 16]], Aim(s.charge, s.cover), s.scale, 0.02 * (1 - 0.8 * k * 16 / len(order)))
    return small


def _found(steps: list[Step], named: np.ndarray) -> dict[str, float]:
    """How many hidden laws were named, the right quantity is enough, and how often nothing was named where nothing is."""
    hidden = np.array([bool(x.planted) for x in steps])
    shuffled = np.array([x.shuffled for x in steps])
    right = np.array([_WORDS[k] == _WORDS[PLACE[x.planted[0][0]]] if x.planted else False for x, k in zip(steps, named, strict=True)])
    share = lambda x, of: float(x[of].mean()) if of.any() else 0.0  # noqa: E731
    return {"hidden": share(right, hidden), "silent": share(named == NONE, shuffled)}


def _verdict(steps: list[Step], named: np.ndarray) -> dict:
    """Everything that is needed to draw the results, question by question."""
    return {
        "pays": rivals.earned(steps, named), "named": named, "known": [len(x.known) for x in steps], "moment": [x.moment for x in steps],
        "silent": named == NONE, **_found(steps, named),
    }


def say(event: dict) -> None:
    """One line per thing worth knowing."""
    at = f"{event['seconds']:6.0f} s  step {event['step']:3d}  "
    match event["type"]:
        case "started":
            print(f"run {event['run']}: {event['learner']}, {event['lessons']} lessons, {event['questions']} questions at the gate")
        case "learned" if event["step"] % 10 == 0:
            print(f"{at}loss {event['loss']:.3f}, format {event['format']:.3f}, peak {event.get('peak_gb', 0):.1f} GB")
        case "report":
            print(f"{at}{event['name']}: earns {event['score']:+.3f}, names {event['hidden']:.0%} of the hidden laws, silent on {event['silent']:.0%} of the shuffled prices")
        case "gate":
            failed = [f"{check['name']} ({check['says']})" for check in event["checks"] if not check["passed"]]
            print(f"{at}gate: {'promoted, ' + event['checks'][0]['says'] if event['passed'] else 'refused, failed: ' + '; '.join(failed)}")
        case "exam":
            print(f"{at}exam, {event['part']:25} {event['who']:16} {np.mean(event['pays']):+7.2f}, hidden {event['hidden']:4.0%}, silent {np.mean(event['silent']):4.0%}")
        case "programme":
            count = np.array([len(laws) for laws in event["laws"]])
            print(f"{at}alone, {event['part']:25} {event['who']:16} {np.mean(event['explains'] - PRICE * count):+7.2f} with {count.mean():.1f} laws")
        case "finished":
            print(event["status"])
