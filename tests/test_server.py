"""The page's server and the command line: starting, following, stopping and exporting runs."""

import gzip
import json
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from reflexive import cli, configs
from reflexive.config import Config, load
from reflexive.runner import Busy, Runner
from reflexive.server import create_app
from reflexive.store import Store

HERE = {"host": "localhost"}  # the test client would say "testserver" when it opens a socket
SHORT = """
name = "short"
steps = {steps}
[eval]
every = 5
tasks = 24
"""


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "reflexive.db")


@pytest.fixture
def runner(store, tmp_path):
    runner = Runner(store, tmp_path)
    yield runner
    runner.close(patience=5)


@pytest.fixture
def client(store, runner):
    with TestClient(create_app(store, runner), base_url="http://localhost") as client:
        yield client


def config(tmp_path, steps):
    path = tmp_path / f"short-{steps}.toml"
    path.write_text(SHORT.format(steps=steps))
    return path


def wait_for(condition, seconds=20):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "took too long"
        time.sleep(0.02)


def test_a_run_goes_from_the_button_to_the_page(client, store, runner, tmp_path, monkeypatch):
    monkeypatch.setattr(configs, "find", lambda name: config(tmp_path, 6) if name == "short" else None)
    assert client.post("/api/runs", json={"config": "nothing"}).status_code == 404
    run = client.post("/api/runs", json={"config": "short"}).json()["run"]
    seen = []
    with client.websocket_connect(f"/api/live?run={run}", headers=HERE) as socket:
        while not seen or seen[-1]["type"] != "finished":
            seen.append(socket.receive_json())
    kept = [event for event in seen if "seq" in event]
    assert [event["seq"] for event in kept] == list(range(1, len(kept) + 1))
    assert kept == client.get(f"/api/runs/{run}/events").json()
    assert {"started", "market", "tasks", "episodes", "train", "gate"} <= {event["type"] for event in kept}
    (listed,) = client.get("/api/runs").json()
    assert (listed["name"], listed["status"]) == ("short", "finished")


def test_only_one_run_at_a_time_and_it_stops_after_its_step(runner, store, tmp_path):
    run = runner.start(config(tmp_path, 100_000))
    with pytest.raises(Busy):
        runner.start(config(tmp_path, 1))
    wait_for(lambda: any(event["type"] == "train" for event in store.events(run)))
    runner.stop()
    wait_for(lambda: not runner.active)
    wait_for(lambda: store.status(run) == "stopped")
    assert store.events(run)[-1]["status"] == "stopped"


def test_a_killed_run_says_so_instead_of_running_forever(runner, store, tmp_path):
    run = runner.start(config(tmp_path, 100_000))
    wait_for(lambda: store.events(run))
    runner._process.kill()
    wait_for(lambda: store.status(run) == "failed")
    assert "ended unexpectedly" in store.events(run)[-1]["error"]


def test_a_run_whose_computer_restarted_is_listed_as_interrupted(store, monkeypatch):
    run = store.start_run("lost", {}, "0")
    assert store.runs()[0]["status"] == "running"
    monkeypatch.setattr("os.kill", lambda pid, signal: (_ for _ in ()).throw(ProcessLookupError))
    assert store.runs()[0]["status"] == "interrupted"
    assert store.status(run) == "running"


def test_a_broken_config_is_reported_not_swallowed(runner, tmp_path):
    path = tmp_path / "broken.toml"
    path.write_text("[rl]\nlerning_rate = 1")
    with pytest.raises(RuntimeError, match="unknown RL setting: lerning_rate"):
        runner.start(path)


def test_words_are_streamed_while_they_are_written(runner):
    runner.run = 1
    lines = [{"step": 1, "task": 0, "sample": k % 2, "text": "x" * k} for k in range(4)]

    class Process:
        stdout = [json.dumps(line) for line in lines] + ["not json"]

        def wait(self):
            return 0

    runner._listen(Process(), 1, None)
    version, texts = runner.texts(1, 0)
    assert [t["text"] for t in texts] == ["xx", "xxx"]  # the newest of each answer
    assert runner.texts(1, version) == (version, [])
    assert runner.texts(2, 0) == (0, [])


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({}, 200),
        ({"origin": "http://localhost"}, 200),
        ({"origin": "https://elsewhere.example"}, 403),
        ({"host": "rebound.example"}, 403),
        ({"host": "localhost:8017", "origin": "http://localhost:8017"}, 200),
        ({"host": "localhost:8017", "origin": "http://localhost:9000"}, 403),
    ],
)
def test_other_websites_get_nothing(client, headers, status):
    assert client.get("/api/runs", headers=headers).status_code == status
    assert client.post("/api/stop", headers=headers).status_code == status


def test_other_websites_cannot_follow_a_run(client):
    with client.websocket_connect("/api/live?run=1", headers=HERE):
        pass
    for strange in ({"origin": "https://elsewhere.example"}, {"host": "rebound.example"}):
        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/api/live?run=1", headers=HERE | strange):
            pass


def test_the_page_is_served_and_always_fresh(client):
    answer = client.get("/")
    assert "Reflexive" in answer.text
    assert answer.headers["cache-control"] == "no-cache"
    assert client.get("/app.js").status_code == 200


def test_every_bundled_config_loads_and_is_offered():
    offered = configs.listing()
    assert [c["file"] for c in offered] == ["fast", "laptop", "orders", "fills", "teacher", "restart", "twice", "real", "gpu"]
    assert all(c["name"] and c["says"] for c in offered)
    assert configs.find("../../etc/passwd") is None


def test_a_typo_in_one_config_leaves_the_others_usable(tmp_path, monkeypatch):
    for file in configs.FOLDER.glob("*.toml"):
        (tmp_path / file.name).write_text(file.read_text())
    (tmp_path / "laptop.toml").write_text("[rl]\nlearning_rate = 1\n")
    monkeypatch.setattr(configs, "FOLDER", tmp_path)
    missing = {config["file"]: config["missing"] for config in configs.listing()}
    assert missing["laptop"] == "Cannot be read: unknown RL setting: learning_rate"
    assert missing["fast"] is None


def test_the_digest_follows_the_settings_and_not_the_name():
    assert Config(name="a", says="b").digest() == Config(name="c").digest()
    assert Config(steps=1).digest() != Config(steps=2).digest()


def test_run_list_and_export_from_the_terminal(tmp_path, capsys):
    folder = ["--folder", str(tmp_path / "runs")]
    cli.main(["run", str(config(tmp_path, 5)), "--steps", "10", "--seed", "3", *folder])
    said = capsys.readouterr().out
    assert "finished" in said
    assert "gate:" in said
    cli.main(["runs", *folder])
    assert "short" in capsys.readouterr().out
    out = tmp_path / "run.json.gz"
    cli.main(["export", "1", str(out), *folder])
    events = json.loads(gzip.decompress(out.read_bytes()))["events"]
    assert events[-1] == {**events[-1], "type": "finished", "status": "finished"}
    assert max(event["step"] for event in events) == 10
    with pytest.raises(SystemExit, match="no run 9"):
        cli.main(["export", "9", str(out), *folder])


def test_runs_become_a_page_that_needs_no_server(tmp_path):
    folder, site = ["--folder", str(tmp_path / "runs")], tmp_path / "site"
    for _ in range(2):
        cli.main(["run", str(config(tmp_path, 1)), *folder])
    cli.main(["export", "2", "1", str(site), *folder])
    index = json.loads((site / "recorded" / "index.json").read_text())
    assert index == [{"file": "run-2.json", "name": "short"}, {"file": "run-1.json", "name": "short"}]
    assert json.loads((site / "recorded" / "run-1.json").read_text())["events"]
    assert {"index.html", "app.js", "vendor"} <= {path.name for path in site.iterdir()}
    assert "<html data-static " in (site / "index.html").read_text()
    with pytest.raises(SystemExit, match="exists"):
        cli.main(["export", "1", str(site), *folder])
    with pytest.raises(SystemExit, match="one run"):
        cli.main(["export", "1", "2", str(tmp_path / "both.json"), *folder])


def test_overrides_reach_the_config(tmp_path):
    assert load(config(tmp_path, 5), steps=9, seed=None).steps == 9
