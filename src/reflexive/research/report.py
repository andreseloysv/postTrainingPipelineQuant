"""Gathers what finished runs have shown into one file for the page: python -m reflexive.research.report"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from reflexive.research import notes, rivals
from reflexive.research.laws import NAMES, PLACE
from reflexive.research.steps import DEPTH, KINDS, NONE, OF, Step, Workers, hidden_step, real_steps
from reflexive.research.study import STRENGTHS
from reflexive.research.worlds import PRICE
from reflexive.store import Store, plain

TARGET = Path(__file__).parents[1] / "ui" / "recorded" / "research.json"
TRIES = (1, 3, 10, 30, 100, 209)


def results(store: Store, runs: list[int], folder: Path) -> dict:
    """All runs have answered the same questions. A number with an error is a mean over the runs for every question first, and
    then over pieces of two months: coins move together, and so do several runs on the same coins."""
    events = {run: store.events(run) for run in runs}
    exams = {run: {(e["part"], e["who"]): e for e in some if e["type"] == "exam"} for run, some in events.items()}
    alone = {run: {(e["part"], e["who"]): e for e in some if e["type"] == "programme"} for run, some in events.items()}
    who = list(dict.fromkeys(name for _, name in exams[runs[0]]))
    started = {run: next(e for e in some if e["type"] == "started") for run, some in events.items()}
    worlds = started[runs[0]]["settings"]["exam_worlds"]
    with Workers() as workers:
        real = workers.steps(real_steps, [(i, 1, "exam") for i in range(worlds)])
        hidden = {kind: workers.steps(hidden_step, [(i, 3, "exam", kind, STRENGTHS[2]) for i in range(worlds // 8)]) for kind in KINDS}
    saved = {run: np.load(folder / "research" / f"run-{run}" / "exam.npz") for run in runs}
    return {
        "laws": len(NAMES), "price": PRICE, "who": who, "strengths": STRENGTHS, "tries": TRIES, "moments": len({s.moment for s in real}),
        "runs": [_course(run, started[run], events[run]) for run in runs],
        "references": {e["name"]: e["score"] for e in events[runs[0]] if e["type"] == "report" and e["name"] not in ("start", "learner")},
        "real": [_real(name, [exams[run]["real", name] for run in runs], [exams[run]["real", "learner"] for run in runs]) for name in who],
        "hidden": {kind: {name: [[exams[run][f"{kind} {s}", name]["hidden"] if s else _for_nothing(exams[run][f"{kind} {s}", name], hidden[kind]) for run in runs]
                                 for s in STRENGTHS] for name in who} for kind in KINDS},
        "silent": {name: [float(np.mean(exams[run]["shuffled", name]["silent"])) for run in runs] for name in who},
        "house": [_real(name, [exams[run]["real, house", name] for run in runs], [exams[run]["real, house", "learner"] for run in runs]) for name in who],
        "no_names": [_real(name, [exams[run]["no names", name] for run in runs], [exams[run]["real", name] for run in runs]) for name in ("learner", "small reader")],
        "alone": {part + after: [_alone(name, [alone[run][part + after, name] for run in runs]) for name in (*who, *["house model"] * (not after))]
                  for part in ("exam", "shares", "coins, same months") for after in ("", ", house")},
        "chosen": {name: _tries(real, [saved[run][f"{name}, real"] for run in runs]) for name in ("learner", "small reader", "fixed list")}
        | {"chance": _tries(real, [np.random.default_rng(k).random((len(real), NONE + 1)) for k in range(10)])},
        "questions": [_question(s, saved[runs[0]]["learner, real"][k]) for k, s in enumerate(real[:24])]
        + [_question(s, saved[runs[0]][f"learner, {kind} {STRENGTHS[2]}"][k]) for kind, steps in hidden.items() for k, s in enumerate(steps[:6])],
    }


def _course(run: int, started: dict, events: list[dict]) -> dict:
    return {
        "run": run, "seed": started["settings"]["seed"], "learner": started["learner"], "lessons": started["lessons"],
        "minutes": events[-1]["seconds"] / 60,
        "scores": [[e["step"], e["score"], e["hidden"], e["silent"]] for e in events if e["type"] == "report" and e["name"] in ("start", "learner")],
        "loss": [[e["step"], e["loss"]] for e in events if e["type"] == "learned"],
        "gates": [{key: e[key] for key in ("step", "passed", "looks", "checks")} for e in events if e["type"] == "gate"],
    }


def _error(x: np.ndarray, moment: np.ndarray) -> float:
    _, index = np.unique(moment, return_inverse=True)
    by = np.bincount(index, x) / np.bincount(index)
    return float(by.std(ddof=1) / len(by) ** 0.5) if len(by) > 1 else float("nan")


def _real(name: str, exams: list[dict], learner: list[dict]) -> dict:
    pays, mine = (np.mean([e["pays"] for e in some], axis=0) for some in (exams, learner))
    known, moment = np.array(exams[0]["known"]), np.array(exams[0]["moment"])
    return {
        "who": name, "by_step": [pays[known == k].mean() if (known == k).any() else None for k in range(DEPTH)], "pays": pays.mean(), "error": _error(pays, moment),
        "behind": (mine - pays).mean(), "behind_error": _error(mine - pays, moment),
        "behind_runs": [float(np.mean(np.subtract(a["pays"], b["pays"]))) for a, b in zip(learner, exams, strict=True)],
        "runs": [float(np.mean(e["pays"])) for e in exams], "silent": float(np.mean([e["silent"] for e in exams])),
    }


def _for_nothing(exam: dict, steps: list[Step]) -> float:
    """How often the law is named that was hidden in the same world at other strengths, where nobody has hidden it."""
    return float(np.mean([k != NONE and OF[k] == OF[PLACE[s.planted[0][0]]] for k, s in zip(exam["named"], steps, strict=True)]))


def _alone(name: str, exams: list[dict]) -> dict:
    explains, count = (np.array([x(e) for e in exams]) for x in (lambda e: e["explains"], lambda e: [len(laws) for laws in e["laws"]]))
    net = explains - PRICE * count
    clock = np.mean([[any(law.startswith("the clock") for law in laws) for laws in e["laws"]] for e in exams])
    return {"who": name, "explains": explains.mean(), "laws": count.mean(), "net": net.mean(), "runs": net.mean(axis=1), "clock": clock, "worlds": net.mean(axis=0)}


def _tries(steps: list[Step], scores: list[np.ndarray]) -> list[float]:
    """Somebody says which laws to try on the past, and the best of them counts, or none if all of them look bad."""
    free, seems, out = np.array([s.open[:-1] for s in steps]), np.array([s.seems[:-1] for s in steps]), []
    for k in TRIES:
        got = []
        for score in scores:
            liked = np.where(free, score[:, :-1], -np.inf)
            tried = (np.argsort(np.argsort(-liked, axis=1), axis=1) < k) & free
            named = rivals.choose(steps, np.column_stack([np.where(tried, seems, -np.inf), np.zeros(len(steps))]))
            got.append(rivals.earned(steps, named).mean())
        out.append(float(np.mean(got)))
    return out


def _question(step: Step, scores: np.ndarray) -> dict:
    """The notes as the model read them, its five likeliest answers and the best one in hindsight."""
    page = notes.write(step, np.random.default_rng([step.start, len(step.known), 7]))
    share = np.exp(scores - np.logaddexp.reduce(scores))
    shown = list(dict.fromkeys([*np.argsort(-share)[:5].tolist(), int(np.where(step.open, step.pays, -np.inf).argmax())]))
    says = lambda k: "none" if k == NONE else NAMES[k]  # noqa: E731
    return {
        "coins": step.coins, "hour": step.start, "known": [NAMES[k] for k in step.known], "notes": page.text, "planted": step.planted,
        "answers": [{"reply": page.replies[k], "law": says(k), "share": share[k], "pays": step.pays[k], "seems": step.seems[k]} for k in shown],
    }


def main(folder: Path = Path("runs"), target: Path = TARGET, only: list[int] | None = None) -> None:
    store = Store(folder / "research.db")
    done = only or [run["id"] for run in store.runs() if run["status"] == "finished" and run["config"]["learner"] == "words"][::-1]
    if not done:
        raise SystemExit("no run of the language model has finished yet")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(plain(results(store, done, folder)), separators=(",", ":")))
    print(f"{target}: runs {done}, {target.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:3]), **({"only": [int(a) for a in sys.argv[3:]]} if sys.argv[3:] else {}))
