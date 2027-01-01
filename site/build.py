"""Builds the website: the landing page, the design notes and the page with its recorded runs.

    uv run --only-group site python site/build.py _site

Numbers that belong to a run are read from its recording, so the text cannot say anything else than the
charts. The build fails if a placeholder stays empty or a link inside the site leads nowhere.
"""

from __future__ import annotations

import gzip
import json
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from html import escape
from pathlib import Path
from urllib.parse import urldefrag

from markdown_it import MarkdownIt

HERE = Path(__file__).parent
ROOT = HERE.parent
PAGE = ROOT / "src/reflexive/ui"
CODE = "https://github.com/andreseloysv/postTrainingPipelineQuant"
LINKS = {
    "site": "https://andreseloysv.github.io/postTrainingPipelineQuant/",
    "code": CODE,
    "files": f"{CODE}/blob/main",
}

SHOWN = "qwen3-seed-12-warm.json.gz"  # the run that the page tells about
AGAIN = "qwen3-seed-11-warm.json.gz"  # the same training with another seed
OLDER = "qwen3-seed-12.json.gz"  # the first seed, before the warm start wrote one of the answers
EVERY = "qwen3-seed-12-orders.json.gz", "qwen3-seed-11-orders.json.gz"  # both seeds, with every order graded
TAUGHT = ("gap-seed-12.json.gz", "teacher-seed-12.json.gz"), ("gap-seed-11.json.gz", "teacher-seed-11.json.gz")  # and with a teacher
STARTS = ("teacher-seed-12.json.gz", "restart-seed-12.json.gz"), ("teacher-seed-11.json.gz", "restart-seed-11.json.gz")  # and starting again when promoted
TWICE = [(f"restart-seed-{seed}.json.gz", f"twice-seed-{seed}.json.gz") for seed in (12, 11, 13)]  # and learning every batch twice
EXAMPLE = {"step": 48, "window": 2}  # its six answers disagree
LOOP = (279, 281)  # around a promotion
# img/loop.webp and img/og.jpg show the moment before these steps. Take them again when the steps change.

# Two rules that a person can write, in every market of that run: as they are, and with a line about volume and half the
# size. `measure.py byhand` prints these numbers, and a test compares them.
BY_HAND = (0.185, 0.066, -0.051, -0.085, -0.123, -0.177)
BY_HAND_UPDATED = (0.109, 0.136, 0.072, 0.093, 0.084, 0.047)

# Seed 11: what its last champion with every order graded earns more than the one with six answers, on the same windows, in
# the last market of either run. It takes the saved adapters to measure this. The notes have both seeds.
AHEAD = ("+0.061 ± 0.016", "+0.031 ± 0.013")

RIGHT = '<svg class="verdict passed" viewBox="0 0 16 16" role="img" aria-label="passed"><path d="m2.5 8.5 3.5 3.5 7.5-8"/></svg>'
WRONG = '<svg class="verdict failed" viewBox="0 0 16 16" role="img" aria-label="failed"><path d="m3.5 3.5 9 9m0-9-9 9"/></svg>'


# recordings -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    file: str
    name: str
    events: list[dict]

    @classmethod
    def all(cls) -> dict[str, Run]:
        folder = PAGE / "recorded"
        index = json.loads((folder / "index.json").read_text())
        unpack = lambda file: json.loads(gzip.decompress((folder / file).read_bytes()))["events"]  # noqa: E731
        return {entry["file"]: cls(entry["file"], entry["name"], unpack(entry["file"])) for entry in index}

    def of(self, type_: str) -> list[dict]:
        return [event for event in self.events if event["type"] == type_]

    def exams(self, label: str = "checkpoint") -> list[dict]:
        return [event for event in self.of("eval") if event["label"] == label]

    def own_answers(self) -> list[tuple[int, list[dict]]]:
        """[step, answers of the policy in training], without those of the warm start."""
        own = lambda group: [answer for answer in group["samples"] if not answer.get("guest")]  # noqa: E731
        return [(e["step"], [answer for group in e["groups"] for answer in own(group)]) for e in self.of("episodes")]

    @property
    def config(self) -> dict:
        return self.of("started")[0]["config"]

    @property
    def minutes(self) -> int:
        return round((self.events[-1]["at"] - self.events[0]["at"]) / 60)

    def minute(self, event: dict) -> int:
        return round((event["at"] - self.events[0]["at"]) / 60)

    @property
    def steps(self) -> int:
        return max(event.get("step", 0) for event in self.events)


def signed(value: float, digits: int = 3) -> str:
    text = f"{abs(value):.{digits}f}"
    return text if float(text) == 0 else ("−" if value < 0 else "+") + text


def percent(share: float) -> str:
    return f"{share:.0%}"


def listed(things: list) -> str:
    """1, 2 and 3"""
    *most, last = map(str, things)
    return f"{', '.join(most)} and {last}" if most else last


def code(text: str) -> str:
    """Escaped, and a long call breaks between its arguments instead of inside a word."""
    return escape(text).replace(",&quot;", ",<wbr>&quot;")


def table(heads: list[str], rows: list[list[str]], words: int = 1, kind: str = "") -> str:
    """The first `words` columns hold words, the others numbers. Cells are HTML."""
    side = lambda k: "" if k < words else ' class="number"'  # noqa: E731
    head = "".join(f'<th scope="col"{side(k)}>{cell}</th>' for k, cell in enumerate(heads))
    body = "".join("<tr>" + "".join(f"<td{side(k)}>{cell}</td>" for k, cell in enumerate(row)) + "</tr>" for row in rows)
    return f'<div class="scroll"><table{f" class={kind!r}" if kind else ""}><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


# parts of the landing page ------------------------------------------------------------------------


def curve(run: Run) -> dict:
    return {
        "file": run.file,
        "steps": run.steps,
        "policy": [[e["step"], e["score"]] for e in run.of("eval") if e["step"] > 0],
        "best": [[m["step"], m["oracle"]] for m in run.of("market")],
        "fixed": [[m["step"], m["fixed"]] for m in run.of("market")],
        "promoted": [[p["step"], p["generation"]] for p in run.of("promoted")],
    }


def result(run: Run) -> str:
    """The run of the language model: its chart and its key moments."""
    possible = {market["generation"]: market["oracle"] for market in run.of("market")}
    passed = {event["step"]: event["passed"] for event in run.of("gate")}
    moments = [("Untrained", run.exams("base model")[0]), ("After the warm start", run.exams("start")[0])]
    moments += [(f"Step {e['step']}, promoted", e) for e in run.exams() if passed[e["step"]]]
    last = run.exams()[-1]
    if not passed[last["step"]]:
        moments.append((f"Step {last['step']}, refused", last))
    rows = [[name, signed(exam["score"]), signed(possible[exam["generation"]])] for name, exam in moments]
    return f"""<article class="run">
      <h3>{escape(run.name)}</h3>
      <p class="quiet">
        {run.steps} steps in {run.minutes} minutes, {len(last['rewards'])} unseen windows per market.
        <a href="replay/?run={run.file}&amp;speed=64">Watch it in under a minute</a>
      </p>
      <div class="chart-slot" data-chart="curve"></div>
      {table(["Exam", "Reward", "Best possible"], rows)}
    </article>"""


def again(first: Run, second: Run) -> dict[str, str]:
    """The same training with another seed: its chart, and what both runs agree on or not."""
    runs = (first, second)
    assert len({json.dumps(run.config | {"seed": 0, "says": ""}) for run in runs}) == 1  # nothing else is different
    ends = [league(run)[-1] for run in runs]
    below = [exam["step"] for exam in second.exams() if exam["generation"] and exam["score"] < 0]
    assert len(below) == 2 and not any(exam["passed"] for exam in second.of("gate") if exam["step"] in below)
    rows = [
        ["Promotions", *(str(len(run.of("promoted"))) for run in runs)],
        ["First promotion at step", *(str(run.of("promoted")[0]["step"]) for run in runs)],
        ["Stays out of traps, last exam", *(percent(traps(run)[-1][1]) for run in runs)],
        ["Stays out of real setups", *(percent(traps(run)[-1][2]) for run in runs)],
        ["Last market, keeps learning", *(signed(end[2]) for end in ends)],
        ["Last market, frozen", *(signed(end[3]) for end in ends)],
    ]
    return {
        "again": f"""<article class="run">
      <h3>The same training with seed {second.config["seed"]}</h3>
      <p class="quiet">
        {second.steps} steps in {second.minutes} minutes. The exams at steps {listed(below)} fell below zero, and the gate refused both.
        <a href="replay/?run={second.file}&amp;speed=64">Watch this run</a>
      </p>
      <div class="chart-slot" data-chart="curve" data-run="1"></div>
      {table(["Both seeds", *(f"Seed {run.config['seed']}" for run in runs)], rows)}
    </article>""",
        "again.seed": str(second.config["seed"]),
        "again.out": percent(traps(second)[-1][1]),
        "again.real": percent(traps(second)[-1][2]),
    }


def traps(run: Run) -> list[list[float]]:
    """[step, share of the traps in which the model stayed out, the same for real setups]: at the promotion that
    plants the first ones, and at every exam after it."""
    rows, windows = [], None
    flat = run.of("started")[0]["strategies"].index("flat")
    noise = len(run.of("started")[0]["regimes"]) - 1  # the last state has no setup
    for event in run.events:
        if event["type"] == "market":
            windows = list(zip(event["windows"]["trap"], event["windows"]["regime"], strict=True))
        elif event["type"] == "eval" and any(trap for trap, _ in windows) and (event["label"] == "checkpoint" or not rows):
            out = [choice == flat for choice in event["choices"]]
            of_traps = [o for o, (trap, _) in zip(out, windows, strict=True) if trap]
            of_real = [o for o, (trap, state) in zip(out, windows, strict=True) if not trap and state != noise]
            rows.append([event["step"], sum(of_traps) / len(of_traps), sum(of_real) / len(of_real)])
    return rows


def tried(run: Run, block: int = 10) -> list[list[float]]:
    """[step, share of the policy's own answers that trade momentum], in blocks of steps."""
    steps = run.own_answers()
    rows = []
    for k in range(0, len(steps), block):
        answers = [answer for _, some in steps[k : k + block] for answer in some]
        rows.append([steps[k : k + block][-1][0], sum(_trades(a, "momentum") for a in answers) / len(answers)])
    return rows


def _trades(answer: dict, strategy: str) -> bool:
    return bool(answer["order"]) and answer["order"]["strategy"] == strategy


def before_and_now(before: Run, now: Run) -> dict[str, str]:
    """The same seed with and without an answer of the warm start in every window."""
    assert before.config["seed"] == now.config["seed"] and before.config["steps"] == now.config["steps"]
    lost = 1 + max(step for step, answers in before.own_answers() if any(_trades(a, "momentum") for a in answers))
    assert lost < before.steps / 2
    first = now.of("promoted")[0]["step"]  # until then both runs trade in the same market, on the same windows
    score = lambda run: next(e["score"] for e in run.exams() if e["step"] == first)  # noqa: E731
    drift = lambda run: max(c["value"] for g in run.of("gate") for c in g["checks"] if "language" in c["name"])  # noqa: E731
    rows = [
        [f"Exam at step {first}, same windows", *(signed(score(run)) for run in (before, now))],
        ["Promotions", *(str(len(run.of("promoted"))) for run in (before, now))],
        ["Stays out of traps, last exam", *(percent(traps(run)[-1][1]) for run in (before, now))],
        ["Stays out of real setups", *(percent(traps(run)[-1][2]) for run in (before, now))],
        ["Drift in nats, highest exam", *(f"{drift(run):.1f}" for run in (before, now))],
        ["Minutes on the laptop", *(str(run.minutes) for run in (before, now))],
    ]
    return {"lost.step": str(lost), "fix": table(["Same seed, 360 steps", "Before", "Now"], rows)}


def stations(run: Run) -> dict[str, str]:
    """The loop as a table. The last column has the settings of the recorded run."""
    rl, exam, market = (run.config[part] for part in ("rl", "eval", "market"))
    states = run.of("started")[0]["regimes"]
    promoted = [str(p["step"]) for p in run.of("promoted")]
    rows = [
        ("market", "Market", "Synthetic prices with three planted edges, so the right answer is known", ", ".join(states)),
        ("tasks", "Tasks", "A stretch of prices becomes a few scale-free numbers, each with its meaning in words", f"{rl['tasks']} windows per step"),
        ("answers", "Answers", "The model may run a backtest, then it has to finish with one order", f"{rl['samples']} per window, {rl['warm_samples']} of them by the warm start"),
        ("model", "Training", "Every order is traded on the hidden future, the best of a window gets the credit", f"{market['futures']} futures per order"),
        ("gate", "Gate", "Six checks on windows it never trained on decide about a promotion", f"every {exam['every']} steps, {exam['tasks']} windows"),
        ("league", "League", "The champion’s edges shrink, traps appear, and the loop goes on in a harder market", f"promoted at steps {listed(promoted)}"),
    ]  # fmt: skip
    cells = [[f'<a href="replay/?run={run.file}#{key}">{name}</a>', what, setting] for key, name, what, setting in rows]
    return {
        "stations": table(["Station", "What happens", "In this run"], cells, words=3, kind="stations"),
        "stations.seconds": str(round(run.minutes * 60 / run.steps)),
    }


def example(run: Run) -> dict[str, str]:
    """One window from the prompt to the credit. All text is what the model read and wrote."""
    at = lambda type_: next(e for e in run.of(type_) if e["step"] == EXAMPLE["step"])  # noqa: E731
    task, group = at("tasks")["tasks"][EXAMPLE["window"]], at("episodes")["groups"][EXAMPLE["window"]]
    rows = []
    for answer in sorted(group["samples"], key=lambda a: -a["reward"]):
        order = answer["order"]
        if order is None:
            text = "never finished an order"
        elif order["strategy"] == "flat":
            text = "flat, stay out"
        else:
            text = f"{order['strategy']} over {order['lookback']} bars, size {order['size']:g}"
        if answer.get("guest"):
            text += "<small>by the warm start</small>"
        rows.append([text, signed(answer["reward"], 2), signed(answer["advantage"], 2)])
    best = max(group["samples"], key=lambda a: a["reward"])
    again = sum('"is_done":false' in answer["turns"][0]["text"] for answer in group["samples"])
    assert task["compacted"] and task["regime"] == "range" and all(answer["order"] for answer in group["samples"])
    return {
        "example.again": ("None", "One", "Two", "Three", "Four", "Five", "All")[again],
        "example.reads": code(task["prompt"]),
        "example.wrote": code(best["turns"][-1]["text"]),
        "example.answers": table(["The six orders", "Reward", "Credit"], rows),
        "example.state": task["regime"],
        "example.step": str(EXAMPLE["step"]),
        "example.window": str(EXAMPLE["window"] + 1),
        "example.link": f"replay/?run={run.file}&amp;step={EXAMPLE['step']}&amp;window={EXAMPLE['window'] + 1}",
    }


def last_lines(run: Run) -> dict[str, str]:
    """The end of both instructions. The compacted one has lost a sentence."""
    rule = 'An order only counts with "is_done":true.'
    full, compacted = (run.of("started")[0]["prompts"][kind].splitlines() for kind in ("full", "compacted"))
    assert rule in full and rule not in compacted
    order = next(line for line in full if line.startswith('<call>{"tool":"order"'))
    return {
        "rule.full": f"{code(order)}\n<mark>{code(rule)}</mark>\n{code(full[-1])}",
        "rule.lost": f"{code(compacted[0])}\n…\n{code(order)}\n{code(compacted[-1])}",
    }


def first_market(run: Run) -> list[list[float]]:
    """[minutes since the start, reward] at every exam until the first promotion."""
    exams = [e for e in (*run.exams("start"), *run.exams()) if e["generation"] == 0]
    return [[run.minute(exam), exam["score"]] for exam in exams]


def every_order(written: Run, graded: Run) -> str:
    """The same seed, taught with six answers per window and with the rewards of all orders."""
    runs = (written, graded)
    seed, alone = written.config["seed"], {"name": "", "says": "", "rl": {}}
    assert written.config | alone == graded.config | alone  # only the way of learning is different
    rows = [
        ["First promotion, minute", *(str(run.minute(run.of("promoted")[0])) for run in runs)],
        ["Last promotion, minute", *(str(run.minute(run.of("promoted")[-1])) for run in runs)],
        ["The whole run, minutes", *(str(run.minutes) for run in runs)],
        ["Stays out of traps, last exam", *(percent(traps(run)[-1][1]) for run in runs)],
        ["Stays out of real setups", *(percent(traps(run)[-1][2]) for run in runs)],
    ]
    return table([f"Seed {seed}, {written.steps} steps", "Six answers", "Every order"], rows)


def with_a_teacher(alone: Run, taught: Run) -> str:
    """The same seed, taught with the results of single windows and by a teacher that has averaged many."""
    runs = (alone, taught)
    lesson = {"name": "", "says": "", "rl": {}}
    assert alone.config | lesson == taught.config | lesson  # only the lesson is different
    first, last = ([run.exams()[k] for run in runs] for k in (0, -1))
    assert first[0]["step"] == first[1]["step"] and not any(exam["generation"] for exam in first)
    best = lambda run, exam: next(m["oracle"] for m in run.of("market") if m["generation"] == exam["generation"])  # noqa: E731
    possible = [best(run, exam) for run, exam in zip(runs, last, strict=True)]
    rows = [
        [f"Exam at step {first[0]['step']}, same windows", *(signed(exam["score"]) for exam in first)],
        ["Promotions", *(str(len(run.of("promoted"))) for run in runs)],
        ["Best possible in its last market", *map(signed, possible)],
        ["Of that, the model earns", *(percent(exam["score"] / most) for exam, most in zip(last, possible, strict=True))],
        ["Stays out of the traps there", *(percent(traps(run)[-1][1]) for run in runs)],
        ["Trades the real setups there", *(percent(1 - traps(run)[-1][2]) for run in runs)],
    ]
    return table([f"Seed {alone.config['seed']}, {alone.steps} steps", "Single windows", "A teacher"], rows)


def after_promotions(run: Run) -> list[dict]:
    """The exams in the markets that a promotion has made, each 40 steps after the last one: which share of the reward of
    a perfect copy of its lesson the model earns there, and in which share of the traps it stays out."""
    out = {step: share for step, share, _ in traps(run)}
    return [{"step": e["step"], "score": e["score"], "copy": e["score"] / e["teacher"], "out": out[e["step"]]} for e in run.exams() if e["generation"]]


def starting_again(goes: Run, starts: Run) -> str:
    """The same seed and the same lesson. After a promotion one run goes on as it is, the other one starts again from its
    champion with a new optimizer."""
    setting = {"name": "", "says": "", "rl": {}}
    assert goes.config | setting == starts.config | setting
    assert goes.config["rl"] | {"restart": True} == starts.config["rl"] and not goes.config["rl"].get("restart")  # nothing else is different
    rows = []
    for a, b in zip(after_promotions(goes), after_promotions(starts), strict=True):
        assert a["step"] == b["step"]
        rows.append([f"Step {a['step']}, stays out of the traps", percent(a["out"]), percent(b["out"])])
        rows.append([f"Step {a['step']}, of a perfect copy", percent(a["copy"]), percent(b["copy"])])
    return table([f"Seed {goes.config['seed']}, 40 steps after a promotion", "Goes on", "Starts again"], rows)


def of_a_copy(run: Run) -> list[float]:
    """Which share of the reward of a perfect copy of its lesson the model earns, at every exam."""
    return [exam["score"] / exam["teacher"] for exam in run.exams()]


def learning_twice(pairs: list[list[Run]]) -> dict[str, str]:
    """The same seeds and the same lesson, with one step of the optimizer per batch and with two."""
    rows = []
    for once, twice in pairs:
        assert once.config | {"name": "", "says": "", "rl": {}} == twice.config | {"name": "", "says": "", "rl": {}}
        assert once.config["rl"] | {"epochs": 2} == twice.config["rl"] and once.config["rl"]["epochs"] == 1  # nothing else is different
        a, b = (after_promotions(run)[0] for run in (once, twice))
        assert a["step"] == b["step"] == 80
        seed = once.config["seed"]
        rows.append([f"Seed {seed}, stays out of the traps", percent(a["out"]), percent(b["out"])])
        rows.append([f"Seed {seed}, of a perfect copy", percent(a["copy"]), percent(b["copy"])])
    mean = [sum(sum(of_a_copy(pair[k])) for pair in pairs) / sum(len(of_a_copy(pair[k])) for pair in pairs) for k in (0, 1)]
    links = [f'<a href="replay/?run={twice.file}&amp;speed=64">seed {twice.config["seed"]}</a>' for _, twice in pairs]
    return {
        "twice": table(["40 steps after the first promotion", "One step", "Two steps"], rows),
        "twice.before": percent(mean[0]),
        "twice.now": percent(mean[1]),
        "twice.runs": listed(links),
    }


def staying_out(runs: list[Run], block: int = 10) -> list[list[float]]:
    """[step, how likely the model is to stay out of a trap when it reads the window for the first time in training, how likely
    its lesson wants it to be], in blocks of steps from the first promotion on, over the traps that the recordings show."""
    seen = []
    for run in runs:
        traps = {event["step"]: [task["trap"] for task in event["tasks"]] for event in run.of("tasks")}
        for event in run.of("orders"):
            pairs = zip(traps[event["step"]], event["windows"], strict=True)
            seen += [(event["step"], w["policy"][-1], w["stays"][-1] / sum(w["stays"])) for trap, w in pairs if trap]
    first = min(step for step, *_ in seen) - 1
    assert first == 40 and all(run.of("promoted")[0]["step"] == first for run in runs)
    rows = []
    for end in range(first + block, runs[0].steps + 1, block):
        some = [(model, lesson) for step, model, lesson in seen if end - block < step <= end]
        rows.append([end, *(sum(column) / len(some) for column in zip(*some, strict=True))])
    return rows


def copied(run: Run) -> dict:
    """The last exam of a run with a teacher: what the model traded there, and what its teacher would have."""
    exam = run.exams()[-1]
    market = next(m for m in run.of("market") if m["generation"] == exam["generation"])
    return {
        "run": {"words": run.of("started")[0]["words"]},
        "markets": [{"generation": market["generation"], "windows": {"place": market["windows"]["place"]}}],
        "evals": [{key: exam[key] for key in ("step", "generation", "taught", "choices")}],
    }


def alike(run: Run) -> str:
    """In which share of the windows of the last exam the model does what its teacher would do."""
    (exam,), (market,) = (copied(run)[part] for part in ("evals", "markets"))
    return percent(sum(exam["taught"][p] == did for p, did in zip(market["windows"]["place"], exam["choices"], strict=True)) / len(exam["choices"]))


def finishing(run: Run) -> str:
    promoted = run.of("promoted")
    exam = next(e for e in run.exams() if e["step"] == promoted[0]["step"]) if promoted else run.exams()[-1]
    named = [("Untrained", run.exams("base model")[0]), ("After the warm start", run.exams("start")[0]), (f"Step {exam['step']}", exam)]
    rows = [[name, percent(e["finished"]), percent(e["finished_compacted"])] for name, e in named]
    return table(["Orders finished", "Rule in context", "Rule lost"], rows)


CHECKS = {
    "beats the champion": ("on the same windows, with 95% certainty", "above 0", lambda v: signed(v)),
    "beats one fixed rule": ("so one good order for everything is not enough", "above 0", lambda v: signed(v)),
    "not a lucky draw": ("deflated Sharpe ratio, charged for every look", "95%", lambda v: "over 99.9%" if v > 0.999 else f"{v:.1%}"),
    "cannot see the future": ("the same orders on shuffled futures must earn nothing", "below 3", lambda v: f"{v:.2f}"),
    "finishes its orders": ("also when the rule is missing from the context", "95%", lambda v: f"{v:.0%}"),
    "still speaks the same language": ("drift from the warm start, in nats per reply", "up to 12", lambda v: f"{v:.1f}"),
}


def gate(run: Run) -> dict[str, str]:
    """The six checks at the first promotion and at the last exam."""
    exams = run.of("gate")
    shown = [next(g for g in exams if g["passed"]), exams[-1]]
    rows = []
    for name, (why, limit, style) in CHECKS.items():
        cells = []
        for exam in shown:
            check = next(c for c in exam["checks"] if c["name"] == name)
            cells.append(f"{style(check['value'])} {RIGHT if check['passed'] else WRONG}")
        rows.append([f"<b>{name[0].upper() + name[1:]}</b><span>{why}</span>", limit, *cells])
    heads = ["Check", "Needs", *(f"Step {g['step']}, {'promoted' if g['passed'] else 'refused'}" for g in shown)]
    return {"gate": table(heads, rows, kind="checks-table")}


def league(run: Run) -> list[list[float]]:
    """[generation, best possible, learning, frozen]. The learning policy counts with its last exam in each market."""
    last = {exam["generation"]: exam["score"] for exam in run.exams()}
    frozen = {0: run.of("promoted")[0]["score"]} | {e["generation"]: e["frozen"] for e in run.of("league")}
    learning = {0: frozen[0]} | {e["generation"]: last.get(e["generation"], e["current"]) for e in run.of("league")}
    return [[m["generation"], m["oracle"], learning[m["generation"]], frozen[m["generation"]]] for m in run.of("market")]


def rivals(run: Run, fast: Run) -> dict[str, str]:
    """The policy that keeps learning, its first champion and the rules that a person wrote, in every market."""
    rows = [[*row, rules] for row, rules in zip(league(run), BY_HAND, strict=True)]
    names = ["0, original", *(str(row[0]) for row in rows[1:])]
    heads = ["Market", "Best possible", "Keeps learning", "Frozen", "By hand"]
    small = league(fast)
    return {
        "league": table(heads, [[name, *map(signed, row[1:])] for name, row in zip(names, rows, strict=True)]),
        "hand.updated": signed(BY_HAND_UPDATED[-1]),
        "model.last": signed(rows[-1][2]),
        "fast.first": signed(small[0][3]),
        "fast.last": signed(small[-1][3]),
        "fast.promoted": ("never", "once", "twice", "three times")[len(small) - 1],
    }


def trapped(run: Run) -> dict[str, str]:
    rows = traps(run)
    blind = max(step for step, of_traps, _ in rows if of_traps == 0)
    step, of_traps, of_real = rows[-1]
    return {"traps.blind": str(blind), "traps.step": str(step), "traps.out": percent(of_traps), "traps.real": percent(of_real)}


def real_prices(run: Run) -> dict[str, str]:
    market, exams, config = run.of("market")[0], run.exams(), run.config["market"]
    calendar = market["calendar"]
    day = lambda k: f"{date.fromisoformat(calendar['first']) + timedelta(days=k):%-d %B %Y}"  # noqa: E731
    split = calendar["split"]
    rows = [[f"Step {e['step']}", signed(e["score"]), str(e["looks"]), "refused"] for e in exams]
    assert not run.of("promoted") and market["fixed_order"]["strategy"] == "flat"
    return {
        "real.exams": table(["Exam", "Reward", "Looks", "Gate"], rows, kind="compact"),
        "real.coins": ", ".join(symbol.removesuffix("USDT") for symbol in config["symbols"]),
        "real.learned": f"{config['start'][:4]} to {day(split.index(1) - 1)}",
        "real.judged": f"{day(split.index(2))} to {day(len(split) - 1)}",
    }


def researcher() -> dict[str, str]:
    """The second experiment, from the files that its own page draws."""
    read = lambda name: json.loads((PAGE / "recorded" / f"{name}.json").read_text())  # noqa: E731
    runs, regressions, later = read("research"), read("regressions"), read("forward")
    alone = {row["who"]: (row["net"], row["error"]) for row in runs["alone"]["exam"]}
    one, more = ((regressions["exam"][name]["explains"], regressions["exam"][name]["error"]) for name in ("house", "wide"))
    assert abs(alone["house model"][0] - one[0]) < 0.05  # the same regression on the same coins, measured twice
    rows = [("The model, three runs", alone["learner"]), ("A fixed list, which reads nothing", alone["fixed list"]), ("One regression for all coins", one), ("One that reads more", more)]
    months = {month: [row["who"][name]["explains"] for name in ("house model", "wide regression")] for month, row in later["regressions"].items()}
    before = [pair for month, pair in months.items() if month < later["first"]]
    last = date.fromisoformat(f"{max(months)}-01")
    shown = [[f"{date.fromisoformat(f'{month}-01'):%B %Y}", *(f"{x:.1f}" for x in months[month])] for month in sorted(months)[-3:]]
    shown += [[f"From {last + timedelta(days=31):%B %Y}", "to come", "to come"]]
    return {
        "researcher.new": table(["In nats per 1,000 hours", "Explained"], [[who, f"{value:.1f} ± {error:.1f}"] for who, (value, error) in rows]),
        "researcher.months": table(["Month", "One regression", "One that reads more"], shown),
        "researcher.before": f"{sum(b > a for a, b in before)} of {len(before)}",
        "researcher.coins": str(later["coins"]),
    }


def excerpt(run: Run, first: int, last: int) -> list[dict]:
    """The events of a few steps, after everything that must be known before them."""
    before = [e for e in run.events if e["step"] < first]
    known = [e for e in before if e["type"] in ("started", "market", "eval", "gate", "promoted", "league")]
    known += [e for e in before if e["type"] in ("tasks", "episodes", "train")][-3:]
    steps = [e for e in run.events if first <= e["step"] <= last]
    return [{k: v for k, v in e.items() if k not in ("run", "at", "seq")} for e in known + steps]


# the notes ------------------------------------------------------------------------------------------


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"^\d+\.\s*", "", text.lower())).strip("-")


def notes() -> dict[str, str]:
    """docs/design.md with a table of contents. Bold openings of paragraphs get an address too."""
    text = (ROOT / "docs/design.md").read_text()
    text = text.split("\n", 2)[2]  # the page has its own title
    text = text.replace("](../", f"]({LINKS['files']}/")
    text = re.sub(r"\]\(#\d+-", "](#", text)  # GitHub keeps the number of a heading in its address
    parser = MarkdownIt("commonmark", {"typographer": True}).enable(["table", "smartquotes"])
    tokens = parser.parse(text)
    contents = []
    for token, inner in zip(tokens, tokens[1:]):
        if token.type == "heading_open":
            name = re.sub(r"^\d+\.\s*", "", inner.content)
            token.attrSet("id", slug(name))
            contents.append(f'<li><a href="#{slug(name)}">{escape(name)}</a></li>')
            inner.children[0].content = name
        elif token.type == "paragraph_open" and (bold := re.match(r"\*\*(.+?)\*\*", inner.content)):
            token.attrSet("id", slug(bold[1]))
    html = parser.renderer.render(tokens, parser.options, {})
    html = html.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    return {"contents": "".join(contents), "notes": html}


# putting it together -----------------------------------------------------------------------------------


def fill(name: str, values: dict[str, str]) -> str:
    page = (HERE / name).read_text()
    return re.sub(r"\{\{([\w.]+)\}\}", lambda m: values[m[1]], page)


def broken(folder: Path) -> list[str]:
    """Links and files that a page of the site names and that do not exist."""
    wrong = []
    pages = {page: page.read_text() for page in (folder / "index.html", folder / "notes/index.html")}
    for page, html in pages.items():
        for link in re.findall(r'(?:href|src)="([^"]+)"', html):
            path, anchor = urldefrag(link.partition("?")[0] if "#" not in link.partition("?")[0] else link)
            if link.startswith(("http", "data:")):
                continue
            target = (page.parent / path).resolve() if path else page
            target = target / "index.html" if target.is_dir() else target
            if not target.exists() or (anchor and target in pages and f'id="{anchor}"' not in pages[target]):
                wrong.append(f"{page.relative_to(folder)}: {link}")
    return wrong


def build(folder: Path) -> None:
    if folder.exists():
        if not (folder / ".nojekyll").exists():
            sys.exit(f"{folder} exists and was not made by this script")
        shutil.rmtree(folder)
    runs = Run.all()
    shown, second, older, fast, real = (runs[file] for file in (SHOWN, AGAIN, OLDER, "fast.json.gz", "real.json.gz"))

    every = [runs[file] for file in EVERY]
    taught = [[runs[file] for file in pair] for pair in TAUGHT]
    starts = [[runs[file] for file in pair] for pair in STARTS]
    twice = [[runs[file] for file in pair] for pair in TWICE]

    shutil.copytree(PAGE, folder / "replay")
    page = folder / "replay/index.html"
    page.write_text(page.read_text().replace("<html ", "<html data-static ", 1))
    (folder / ".nojekyll").touch()
    shutil.copytree(HERE / "img", folder / "img")
    for name in ("site.css", "site.js"):
        shutil.copy(HERE / name, folder / name)

    dump = lambda value: json.dumps(value, separators=(",", ":"), ensure_ascii=False)  # noqa: E731
    (folder / "loop.json").write_text(dump(excerpt(shown, *LOOP)))
    prices = [event for event in real.events if event["type"] in ("started", "market")]
    (folder / "prices.json").write_text(dump(prices))

    window = next(e for e in shown.of("tasks") if e["step"] == EXAMPLE["step"])["tasks"][EXAMPLE["window"]]
    data = {
        "curves": [curve(shown), curve(second)],
        "traps": traps(shown),
        "league": [[*row, rules] for row, rules in zip(league(shown), BY_HAND, strict=True)],
        "tried": {"before": tried(older), "now": tried(shown)},
        "sooner": [{"six": first_market(a), "every": first_market(b)} for a, b in ((shown, every[0]), (second, every[1]))],
        "copied": copied(taught[0][1]),
        "stays": {"one": staying_out([once for once, _ in twice]), "two": staying_out([again for _, again in twice])},
        "window": {"path": window["path"], "ahead": window["ahead"]},
        "loop": LOOP[0],
    }
    values = {
        **LINKS,
        "data": dump(data).replace("<", "\\u003c"),
        "result": result(shown),
        **again(shown, second),
        "finishing": finishing(shown),
        "loop.steps": f"{LOOP[0]} to {LOOP[1]}",
        "loop.run": shown.name,
        "older": OLDER,
        "every.first": every_order(shown, every[0]),
        "every.second": every_order(second, every[1]),
        "every.runs": f'<a href="replay/?run={EVERY[0]}&amp;speed=64">seed 12</a> and <a href="replay/?run={EVERY[1]}&amp;speed=64">seed 11</a>',
        "ahead": listed(AHEAD),
        "taught.first": with_a_teacher(*taught[0]),
        "taught.second": with_a_teacher(*taught[1]),
        "taught.windows": f"{taught[0][1].config['rl']['teacher']:,}",
        "taught.alike": alike(taught[0][1]),
        "taught.runs": f'<a href="replay/?run={TAUGHT[0][1]}&amp;speed=64">seed 12</a> and <a href="replay/?run={TAUGHT[1][1]}&amp;speed=64">seed 11</a>',
        "starts.first": starting_again(*starts[0]),
        "starts.second": starting_again(*starts[1]),
        "starts.runs": f'<a href="replay/?run={STARTS[0][1]}&amp;speed=64">seed 12</a> and <a href="replay/?run={STARTS[1][1]}&amp;speed=64">seed 11</a>',
        **learning_twice(twice),
        **trapped(shown),
        **rivals(shown, fast),
        **before_and_now(older, shown),
        **stations(shown),
        **example(shown),
        **last_lines(shown),
        **gate(shown),
        **real_prices(real),
        **researcher(),
    }
    (folder / "index.html").write_text(fill("index.html", values))
    (folder / "notes").mkdir()
    (folder / "notes/index.html").write_text(fill("notes.html", LINKS | notes()))
    if wrong := broken(folder):
        sys.exit("Links that lead nowhere:\n" + "\n".join(wrong))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    build(Path(sys.argv[1]))
