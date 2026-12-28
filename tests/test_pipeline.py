"""The whole loop, on the policy that needs no model."""

import threading

import numpy as np
import pytest

from reflexive.config import RL, Config, Eval, load
from reflexive.evals.evaluate import evaluate
from reflexive.pipeline import Pipeline
from reflexive.policy.linear import LinearPolicy
from reflexive.store import Store, plain


def _run(tmp_path, config, stop=None, listener=None):
    store = Store(tmp_path / "test.db")
    if listener:
        store.subscribe(listener)
    pipeline = Pipeline(config, store, tmp_path, stop)
    status = pipeline.run()
    return store, pipeline, status


def test_the_loop_learns_promotes_and_the_market_answers(tmp_path):
    config = Config(seed=1, steps=80, rl=RL(lr=0.04, tasks=8), eval=Eval(every=20, tasks=64, futures=4))
    store, pipeline, status = _run(tmp_path, config)
    events = store.events(pipeline.run_id)
    kinds = [event["type"] for event in events]
    assert status == "finished"
    assert kinds[:2] == ["loading", "started"]
    assert kinds[-1] == "finished"
    evals = [event for event in events if event["type"] == "eval"]
    assert evals[0]["score"] < 0 < evals[1]["score"]
    promoted = [event for event in events if event["type"] == "promoted"]
    assert promoted
    assert sum(promoted[0]["edges_after"]) < sum(promoted[0]["edges_before"])
    markets = [event for event in events if event["type"] == "market"]
    assert markets[1]["oracle"] < markets[0]["oracle"]
    assert (tmp_path / promoted[0]["checkpoint"] / "linear.json").exists()
    assert str(tmp_path) not in str(events), "recordings get published and must not name folders of this computer"


def test_a_rejected_checkpoint_changes_nothing(tmp_path):
    config = Config(seed=1, steps=2, rl=RL(lr=0.0), eval=Eval(every=1, tasks=24, futures=2))
    store, pipeline, _ = _run(tmp_path, config)
    events = store.events(pipeline.run_id)
    assert not any(event["type"] == "promoted" for event in events)
    assert pipeline.params.generation == 0


def test_exams_grade_an_average_and_training_goes_on_with_the_newest_weights(tmp_path, monkeypatch):
    graded = []

    def exam(policy, *rest, **options):
        graded.append(policy.get_state()["w"]["strategy"])
        return evaluate(policy, *rest, **options)

    monkeypatch.setattr("reflexive.pipeline.evaluate", exam)
    config = Config(steps=20, rl=RL(lr=0.04, average=0.9), eval=Eval(every=20, tasks=24, futures=1))
    _, pipeline, _ = _run(tmp_path, config)
    start, checkpoint, newest = graded[0], graded[1], pipeline.policy.get_state()["w"]["strategy"]
    assert 0 < np.linalg.norm(checkpoint - start) < np.linalg.norm(newest - start)


def test_the_gate_measures_the_drift_of_the_policy_it_examines(tmp_path):
    config = Config(rl=RL(average=0.9), eval=Eval(tasks=24, futures=1))
    store = Store(tmp_path / "test.db")
    pipeline = Pipeline(config, store, tmp_path)
    pipeline._prepare()
    pipeline._train_step()
    near = pipeline.policy.get_state()
    far = {**near, "w": {head: weights + 50 * np.eye(*weights.shape) for head, weights in near["w"].items()}}
    for state in (near, far):
        with pipeline._acting_as(state):
            pipeline._gate()
    drifts = [event["checks"][-1] for event in store.events(pipeline.run_id) if event["type"] == "gate"]
    assert [check["name"] for check in drifts] == ["still speaks the same language"] * 2
    assert drifts[0]["value"] < 0.5
    assert drifts[1]["value"] > 3, "certain of one call, where the warm start gave each of 40 the same chance"


def test_the_learning_rate_can_start_small(tmp_path, monkeypatch):
    rates, step = [], LinearPolicy.optim_step
    monkeypatch.setattr(LinearPolicy, "optim_step", lambda self, lr, norm: rates.append(lr) or step(self, lr, norm))
    _run(tmp_path, Config(steps=6, rl=RL(lr=0.04, ramp=4), eval=Eval(every=10, tasks=8, futures=1)))
    np.testing.assert_allclose(rates, [0.01, 0.02, 0.03, 0.04, 0.04, 0.04])


def test_every_look_at_the_same_held_out_set_is_counted_across_runs(tmp_path):
    store = Store(tmp_path / "looks.db")
    first, second = (store.start_run("a", {}, "same") for _ in range(2))
    assert store.look(first, ["monday", "tuesday"], 10, 0.1, 0.2) == 1
    assert store.look(second, ["tuesday"], 10, 0.3, 0.2) == 2
    assert store.look(second, ["tuesday"], 10, 0.1, 0.2) == 2, "an exact repeat is not a new look"
    assert store.look(second, ["wednesday"], 20, 0.1, 0.2) == 1
    assert store.look(second, ["monday", "tuesday", "wednesday"], 30, 0.5, 0.2) == 3, "the most used part counts"


def test_a_run_can_be_stopped_from_another_thread(tmp_path):
    stop = threading.Event()

    def stop_after_three_steps(event):
        if event["type"] == "train" and event["step"] == 3:
            stop.set()

    config = Config(steps=10_000, eval=Eval(every=10_000, tasks=16, futures=1))
    store, pipeline, status = _run(tmp_path, config, stop, stop_after_three_steps)
    assert status == "stopped"
    assert store.runs()[0]["status"] == "stopped"


def test_a_large_batch_trains_in_full_and_is_stored_in_part(tmp_path):
    config = Config(steps=1, rl=RL(tasks=16, samples=10), eval=Eval(every=5, tasks=8, futures=1))
    store, pipeline, _ = _run(tmp_path, config)
    events = {event["type"]: event for event in store.events(pipeline.run_id)}
    assert len(events["tasks"]["tasks"]) == len(events["episodes"]["groups"]) == 12
    assert {len(group["samples"]) for group in events["episodes"]["groups"]} == {8}
    assert events["train"]["groups_used"] == 16


def test_streamed_text_is_not_stored(tmp_path):
    seen = []
    config = Config(steps=1, eval=Eval(every=5, tasks=8, futures=1))
    store, pipeline, _ = _run(tmp_path, config, listener=lambda event: seen.append(event["type"]))
    assert "text" in seen
    assert "text" not in {event["type"] for event in store.events(pipeline.run_id)}


def test_numbers_are_made_plain():
    assert plain({"a": np.float64(1 / 3), "b": np.array([1, 2]), "c": float("nan"), "d": np.bool_(True)}) == {
        "a": 0.3333, "b": [1, 2], "c": None, "d": True,
    }


def test_config_files_reject_typos(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("[rl]\nlearning_rate = 1\n")
    with pytest.raises(ValueError, match="unknown RL setting: learning_rate"):
        load(path)
