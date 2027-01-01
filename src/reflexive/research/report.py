"""Gathers what finished runs have shown into one file for the page: python -m reflexive.research.report"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from reflexive.research import notes, pooled, rivals
from reflexive.research.laws import NAMES, PLACE
from reflexive.research.steps import DEPTH, KINDS, NONE, OF, Step, Workers, hidden_step, real_steps
from reflexive.research.study import STRENGTHS
from reflexive.research.worlds import PRICE, Library
from reflexive.store import Store, plain

TARGET = Path(__file__).parents[1] / "ui" / "recorded" / "research.json"


def results(store: Store, runs: list[int], folder: Path, by_lot: Sequence[int] = ()) -> dict:
    """All runs have answered the same questions. A number with an error is a mean over the runs for every question first, and
    then over pieces of two months: coins move together, and so do several runs on the same coins. Of the runs that learned with
    the lines of the notes in an order by lot only the course is told: they are another experiment."""
    events = {run: store.events(run) for run in runs}
    exams = {run: {(e["part"], e["who"]): e for e in some if e["type"] == "exam"} for run, some in events.items()}
    alone = {run: {(e["part"], e["who"]): e for e in some if e["type"] == "programme"} for run, some in events.items()}
    who = list(dict.fromkeys(name for _, name in exams[runs[0]]))
    worlds = next(e for e in events[runs[0]] if e["type"] == "started")["settings"]["exam_worlds"]
    with Workers() as workers:
        real = workers.steps(real_steps, [(i, 1, "exam") for i in range(worlds)])
        after = workers.steps(real_steps, [(i, 5, "exam", False, True) for i in range(worlds // 2)])
        hidden = {kind: workers.steps(hidden_step, [(i, 3, "exam", kind, STRENGTHS[2]) for i in range(worlds // 8)]) for kind in KINDS}
        count = {part: len(alone[runs[0]][part, "learner"]["laws"]) for part in ("exam", "shares", "coins, same months")}
        when = {part: np.array(workers.all(_moment, [(i, 4, part) for i in range(some)])) for part, some in count.items()}
        own = {part: workers.all(pooled.own, [(some, 4, part)])[0] for part, some in count.items() if part != "exam"}

    def methods(part: str, after: str) -> list[dict]:
        rows = [_alone(name, [alone[run][part + after, name] for run in runs], when[part]) for name in (*who, *["house model"] * (not after))]
        if part in own:  # the same for all runs, and it chooses no laws, so it pays no price
            known = alone[runs[0]][part, "house model"]["explains"] if after else 0
            rows.append(_alone("own regression", [{"explains": np.subtract(own[part], known), "laws": [[]] * len(own[part])}], when[part]))
        return rows

    saved = {run: np.load(folder / "research" / f"run-{run}" / "exam.npz") for run in runs}
    return {
        "laws": len(NAMES), "price": PRICE, "who": who, "strengths": STRENGTHS, "moments": len({s.moment for s in real}),
        "runs": [_course(run, events[run]) for run in runs], "by_lot": [_course(run, store.events(run)) for run in by_lot],
        "references": {e["name"]: e["score"] for e in events[runs[0]] if e["type"] == "report" and e["name"] not in ("start", "learner")},
        "real": [_real(name, [exams[run]["real", name] for run in runs], [exams[run]["real", "learner"] for run in runs]) for name in who],
        "hidden": {kind: {name: [[exams[run][f"{kind} {s}", name]["hidden"] if s else _for_nothing(exams[run][f"{kind} {s}", name], hidden[kind]) for run in runs]
                                 for s in STRENGTHS] for name in who} for kind in KINDS},
        "earned": {kind: {name: [np.mean([exams[run][f"{kind} {s}", name]["pays"] for run in runs]) for s in STRENGTHS] for name in who} for kind in KINDS},
        "silent": {name: [float(np.mean(exams[run]["shuffled", name]["silent"])) for run in runs] for name in who},
        "house": [_real(name, [exams[run]["real, house", name] for run in runs], [exams[run]["real, house", "learner"] for run in runs]) for name in who],
        "no_names": [_real(name, [exams[run]["no names", name] for run in runs], [exams[run]["real", name] for run in runs]) for name in ("learner", "small reader")],
        "alone": {part + after: methods(part, after) for part in count for after in ("", ", house")},
        "lasting": {part: _lasting(steps, {name: [saved[run][f"{name}, {part}"] for run in runs] for name in ("learner", "small reader", "fixed list")})
                    for part, steps in (("real", real), ("real, house", after))},
        "questions": [_question(s, saved[runs[0]]["learner, real"][k]) for k, s in enumerate(real[:24])]
        + [_question(s, saved[runs[0]][f"learner, {kind} {STRENGTHS[2]}"][k]) for kind, steps in hidden.items() for k, s in enumerate(steps[:6])],
    }


def _course(run: int, events: list[dict]) -> dict:
    started = next(e for e in events if e["type"] == "started")
    return {
        "run": run, "seed": started["settings"]["seed"], "learner": started["learner"], "lessons": started["lessons"],
        "minutes": events[-1]["seconds"] / 60, "exam": np.mean(next(e for e in events if e["type"] == "exam" and e["part"] == "real" and e["who"] == "learner")["pays"]),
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
        "runs": [float(np.mean(e["pays"])) for e in exams], "silent": float(np.mean([np.equal(e["named"], NONE) for e in exams])),
    }


def _for_nothing(exam: dict, steps: list[Step]) -> float:
    """How often the law is named that was hidden in the same world at other strengths, where nobody has hidden it."""
    return float(np.mean([k != NONE and OF[k] == OF[PLACE[s.planted[0][0]]] for k, s in zip(exam["named"], steps, strict=True)]))


def _moment(library: Library, number: int, seed: int, part: str) -> int:
    return library.draw(part, number, seed)[0].moment


def _alone(name: str, exams: list[dict], moment: np.ndarray) -> dict:
    """Markets with the same months are one observation in time. Their error is then one over markets, and it is too small."""
    explains, count = (np.array([x(e) for e in exams]) for x in (lambda e: e["explains"], lambda e: [len(laws) for laws in e["laws"]]))
    net = explains - PRICE * count
    mine = net.mean(axis=0)
    often = Counter(law for e in exams for laws in e["laws"] for law in laws).most_common(5)
    return {
        "who": name, "explains": explains.mean(), "laws": count.mean(), "net": net.mean(), "runs": net.mean(axis=1),
        "error": _error(mine, moment if len(set(moment)) > 1 else np.arange(len(mine))), "often": [(law, n / net.size) for law, n in often],
    }


def _lasting(steps: list[Step], scores: dict[str, list[np.ndarray]]) -> list[dict]:
    """Who tells the laws that last from luck. What the past itself says about a law is the last row."""
    by = {who: np.array([rivals.lasting(steps, x) for x in some]) for who, some in (scores | {"full search": [rivals.full_search(steps)]}).items()}
    some = ~np.isnan(by["full search"][0])
    moment, mine = np.array([s.moment for s in steps])[some], by["learner"].mean(axis=0)[some]
    return [{"who": who, "value": x.mean(), "runs": x.mean(axis=1), "error": _error(x.mean(axis=0), moment),
             "behind": (mine - x.mean(axis=0)).mean(), "behind_error": _error(mine - x.mean(axis=0), moment)} for who, x in ((w, v[:, some]) for w, v in by.items())]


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
    runs = {run["id"]: run["config"] for run in store.runs()[::-1] if run["status"] == "finished" and run["config"]["learner"] == "words"}
    done, by_lot = ([run for run in only or runs if runs[run].get("mixed", False) == mixed] for mixed in (False, True))
    if not done:
        raise SystemExit("no run of the language model has finished yet")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(plain(results(store, done, folder, by_lot)), separators=(",", ":")))
    print(f"{target}: runs {done}, with lines by lot {by_lot}, {target.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:3]), **({"only": [int(a) for a in sys.argv[3:]]} if sys.argv[3:] else {}))
