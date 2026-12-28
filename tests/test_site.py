"""The website is built from the recordings and the notes."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("site_build", ROOT / "site/build.py")
    module = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def built(script, tmp_path_factory):
    folder = tmp_path_factory.mktemp("site") / "built"
    script.build(folder)
    return folder


def test_the_page_says_what_the_recordings_say(script, built):
    page = (built / "index.html").read_text()
    for run in script.Run.all().values():
        if run.file.startswith("qwen"):
            for exam in (run.exams("base model")[0], run.exams("start")[0], run.exams()[-1]):
                assert script.signed(exam["score"]) in page
    assert "{{" not in page and "{{" not in (built / "notes/index.html").read_text()


def test_the_page_takes_its_other_numbers_from_the_notes():
    notes = (ROOT / "docs/design.md").read_text()
    shares = set(re.findall(r"[\d.]+%", (ROOT / "site/index.html").read_text()))
    assert len(shares) > 8 and {share for share in shares if share not in notes} == set()


def test_the_replay_works_without_a_server(built):
    assert "<html data-static " in (built / "replay/index.html").read_text()
    listed = json.loads((built / "replay/recorded/index.json").read_text())
    assert all((built / "replay/recorded" / entry["file"]).exists() for entry in listed)


def test_the_loop_of_the_first_screen_shows_a_promotion(script, built):
    events = json.loads((built / "loop.json").read_text())
    first, last = script.LOOP["steps"]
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
