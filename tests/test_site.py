"""The website is built from the recordings and the notes."""

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    module = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script():
    return load("site_build", "site/build.py")


@pytest.fixture(scope="module")
def shown(script):
    return script.Run.all()[script.SHOWN]


@pytest.fixture(scope="module")
def built(script, tmp_path_factory):
    folder = tmp_path_factory.mktemp("site") / "built"
    script.build(folder)
    return folder


def test_the_page_says_what_the_recording_says(script, shown, built):
    page = (built / "index.html").read_text()
    for exam in (*shown.exams("base model"), *shown.exams("start"), *shown.exams()[-1:], *shown.of("promoted")):
        assert script.signed(exam["score"]) in page
    assert "{{" not in page and "{{" not in (built / "notes/index.html").read_text()


def test_the_page_compares_both_seeds(script, shown, built):
    cells = set(re.findall(r'<td class="number">([^<]+)</td>', (built / "index.html").read_text()))
    for run in (shown, script.Run.all()[script.AGAIN]):
        *_, learning, frozen = script.league(run)[-1]
        _, traps, real = script.traps(run)[-1]
        assert {script.signed(learning), script.signed(frozen), script.percent(traps), script.percent(real)} <= cells


def test_the_page_compares_six_answers_with_every_order(script, built):
    page, notes = (built / "index.html").read_text(), (ROOT / "docs/design.md").read_text()
    assert all(ahead in page and f"| {ahead} |" in notes for ahead in script.AHEAD)
    for file in (script.SHOWN, script.AGAIN, *script.EVERY):
        run = script.Run.all()[file]
        assert f'<td class="number">{run.minutes}</td>' in page and f"| {run.minutes} min " in notes


def test_the_page_compares_single_windows_with_a_teacher(script, built):
    page, notes, runs = (built / "index.html").read_text(), (ROOT / "docs/design.md").read_text(), script.Run.all()
    cells = set(re.findall(r'<td class="number">([^<]+)</td>', page))
    for run in (runs[file] for pair in script.TAUGHT for file in pair):
        first, last = (script.signed(run.exams()[k]["score"]) for k in (0, -1))
        assert first in cells and f"| {first} " in notes and f"| {last} " in notes


def test_the_page_compares_going_on_with_starting_again(script, built):
    cells, runs = set(re.findall(r'<td class="number">([^<]+)</td>', (built / "index.html").read_text())), script.Run.all()
    lines = (ROOT / "docs/design.md").read_text().splitlines()
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines if line.startswith("|")]
    seeds = [[script.after_promotions(runs[file]) for file in pair] for pair in script.STARTS]
    assert [[exam["step"] for exam in way] for pair in seeds for way in pair] == [[80, 120, 160]] * 4
    for k, step in enumerate((80, 120, 160)):
        for key, name in (("out", "stays out of the traps"), ("copy", "of a perfect copy")):
            shares = [script.percent(way[k][key]) for pair in seeds for way in pair]
            assert set(shares) <= cells and [f"Step {step}, {name}", *shares] in rows


def test_the_page_compares_one_step_per_batch_with_two(script, built):
    page, runs = (built / "index.html").read_text(), script.Run.all()
    cells = set(re.findall(r'<td class="number">([^<]+)</td>', page))
    lines = (ROOT / "docs/design.md").read_text().splitlines()
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines if line.startswith("|")]
    pairs = [[runs[file] for file in pair] for pair in script.TWICE]
    both = [run for pair in pairs for run in pair]
    for k, step in enumerate((40, 80, 120, 160)):
        assert {run.exams()[k]["step"] for run in both} == {step}
        shares = [script.percent(script.of_a_copy(run)[k]) for run in both]
        assert [f"Step {step}, of a perfect copy", *shares] in rows
        assert k != 1 or set(shares) <= cells
    out = [script.percent(script.after_promotions(run)[0]["out"]) for run in both]
    assert set(out) <= cells and ["Step 80, stays out of the new traps", *out] in rows
    minutes = [f"{run.minutes}" for run in pairs[2]]  # the only pair that ran in the same night
    assert minutes == ["27", "39"] and "45%" in page


def test_the_page_draws_how_fast_the_traps_are_learned(script, built):
    stays = json.loads(re.search(r'id="data">(.*?)</script>', (built / "index.html").read_text())[1])["stays"]
    notes = " ".join((ROOT / "docs/design.md").read_text().split())
    for way in ("one", "two"):
        assert [step for step, *_ in stays[way]] == list(range(50, 161, 10))
        assert script.listed([script.percent(model).rstrip("%") for _, model, _ in stays[way][:4]]) + "%" in notes


def test_the_maps_of_the_page_show_the_last_exam_of_a_teacher(script, built):
    data = re.search(r'id="data">(.*?)</script>', (built / "index.html").read_text())[1]
    (exam,), (market,) = (json.loads(data)["copied"][part] for part in ("evals", "markets"))
    last = script.Run.all()[script.TAUGHT[0][1]].exams()[-1]
    assert all(exam[key] == last[key] for key in ("step", "taught", "choices")) and len(exam["taught"]) == 625
    assert market["generation"] == last["generation"] and len(market["windows"]["place"]) == len(last["choices"])


def test_the_page_says_what_the_researcher_found(script, built):
    page, notes = (built / "index.html").read_text(), (ROOT / "docs/researcher.md").read_text()
    values = script.researcher()
    explained = re.findall(r'<td class="number">([\d.]+ ± [\d.]+)</td>', values["researcher.new"])
    assert len(explained) == 4 and all(cell in notes for cell in explained)
    assert all(value in page for value in values.values()) and (built / "replay/research.html").exists()


def test_the_forecasts_for_2027_are_the_ones_that_were_frozen():
    notes, folder = (ROOT / "docs/forward.md").read_text(), ROOT / "src/reflexive/ui/recorded"
    assert hashlib.sha256((folder / "frozen.json").read_bytes()).hexdigest() in notes
    later = json.loads((folder / "forward.json").read_text())
    before = {month: row["who"] for month, row in later["regressions"].items() if month < later["first"]}
    house, wide = (np.array([row[who]["explains"] for row in before.values()]) for who in ("house model", "wide regression"))
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in notes.splitlines() if line.startswith("|")]
    for name, x in {"One regression, 209 laws": house, "One that reads more": wide, "What it has more": wide - house}.items():
        assert [name, *(f"{value:.1f}" for value in (x.mean(), x.std(ddof=1), x.min(), x.max()))] in rows
    for name, line in {"The five books": "five books", "All 60 books": "all 60 books", "Bitcoin": "bitcoin"}.items():
        x = np.array([later["books"][month][line] for month in before])
        cells = (f"{x.mean():+.1f}%", f"{x.std(ddof=1):.1f}", f"{(x < 0).sum()} of {len(x)}", f"{x.min():+.1f}%", f"{x[-1]:+.1f}%")
        assert [name, *(cell.replace("-", "−") for cell in cells)] in rows


def test_the_page_takes_its_other_numbers_from_the_notes():
    notes = (ROOT / "docs/design.md").read_text()
    shares = set(re.findall(r"[\d.]+%", (ROOT / "site/index.html").read_text()))
    assert len(shares) > 8 and {share for share in shares if share not in notes} == set()


def test_the_readme_has_the_same_table(script, shown):
    lines = (ROOT / "README.md").read_text().splitlines()
    rows = [[cell.strip(" *") for cell in line.strip("|").split("|")] for line in lines if line.startswith("|")]
    for (market, *numbers), rules in zip(script.league(shown), script.BY_HAND, strict=True):
        assert [str(market or "original"), *map(script.signed, (*numbers, rules))] in rows


def test_the_rules_written_by_hand_earn_what_the_page_says(script, shown):
    rows = [(a.mean(), b.mean()) for _, a, b in load("measure", "benchmarks/measure.py").by_hand(shown.events)]
    assert [round(plain, 3) for plain, _ in rows] == list(script.BY_HAND)
    assert [round(updated, 3) for _, updated in rows] == list(script.BY_HAND_UPDATED)


def test_the_replay_works_without_a_server(built):
    assert "<html data-static " in (built / "replay/index.html").read_text()
    listed = json.loads((built / "replay/recorded/index.json").read_text())
    assert all((built / "replay/recorded" / entry["file"]).exists() for entry in listed)


def test_the_loop_of_the_first_screen_shows_a_promotion(script, built):
    events = json.loads((built / "loop.json").read_text())
    first, last = script.LOOP
    assert events[0]["type"] == "started"
    played = [event for event in events if event["step"] >= first]
    assert events[-len(played) :] == played and played[-1]["step"] == last
    assert {"tasks", "episodes", "train", "gate", "promoted", "market"} <= {event["type"] for event in played}


def test_a_link_that_leads_nowhere_is_found(script, built):
    page = built / "notes/index.html"
    good = page.read_text()
    assert script.broken(built) == []
    page.write_text(good.replace('href="../"', 'href="../lost/"').replace("#the-gate", "#the-fence"))
    assert len(script.broken(built)) >= 2
    page.write_text(good)


def test_it_never_replaces_a_folder_it_did_not_make(script, tmp_path):
    (tmp_path / "mine.txt").write_text("keep me")
    with pytest.raises(SystemExit):
        script.build(tmp_path)
    assert (tmp_path / "mine.txt").exists()
