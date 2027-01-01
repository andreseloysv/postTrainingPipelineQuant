"""The whole loop, on the policy that needs no model."""

import json
import threading
from dataclasses import replace

import numpy as np
import pytest

from reflexive.config import RL, Config, Eval, Market, load
from reflexive.evals.evaluate import evaluate, grade
from reflexive.pipeline import Pipeline
from reflexive.policy.linear import LinearPolicy
from reflexive.rl.orders import BOARD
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


def test_the_warm_start_writes_some_answers_and_the_policy_learns_from_them(tmp_path):
    rl = RL(tasks=4, samples=6, warm_samples=2, lr=0.04, advantage="softmax", kl_weight=0.1)
    pipeline = Pipeline(Config(rl=rl, eval=Eval(tasks=24, futures=1)), Store(tmp_path / "test.db"), tmp_path)
    pipeline._prepare()
    policy, batches, now = pipeline.policy, [], {}
    # a policy that has made up its mind, unlike the warm start
    policy._w["strategy"][3] += 40 * np.eye(10)[0]
    learn = policy.forward_backward

    def watched(data, loss):
        batches.append(data)
        now["logprobs"] = policy.logprobs(data)
        return learn(data, loss)

    policy.forward_backward = watched
    pipeline._train_step()
    events = {event["type"]: event for event in pipeline.store.events(pipeline.run_id)}
    groups = [group["samples"] for group in events["episodes"]["groups"]]
    assert [[bool(s.get("guest")) for s in group] for group in groups] == [[False] * 4 + [True] * 2] * 4
    flat = np.array([['"flat"' in s["turns"][0]["text"] for s in group] for group in groups])
    assert flat[:, :4].all()
    assert not flat[:, 4:].all(), "the warm start tries what the policy has given up"
    for datum, logprobs in zip(batches[0], now["logprobs"], strict=True):
        np.testing.assert_allclose(datum.logprobs, logprobs, err_msg="an update starts from the policy in training")
    for group in groups:
        assert sum(s["share"] for s in group) == pytest.approx(1, abs=1e-3)
        assert sum(s["advantage"] for s in group) == pytest.approx(0, abs=1e-3)
    own = [s for group in groups for s in group if not s.get("guest")]
    train = events["train"]
    assert train["reward"] == pytest.approx(np.mean([s["reward"] for s in own]), abs=1e-3)
    assert train["finished"] == pytest.approx(np.mean([s["order"] is not None for s in own]), abs=1e-3)


def test_the_loop_also_learns_with_answers_of_the_warm_start(tmp_path):
    rl = RL(lr=0.04, tasks=8, samples=6, warm_samples=1, advantage="softmax", kl_weight=0.1)
    config = Config(seed=1, steps=60, market=Market(futures=16), rl=rl, eval=Eval(every=20, tasks=64, futures=4))
    store, pipeline, _ = _run(tmp_path, config)
    scores = [event["score"] for event in store.events(pipeline.run_id) if event["type"] == "eval"]
    assert scores[0] < 0 < max(scores[1:])


def test_the_loop_learns_from_every_order_and_writes_none(tmp_path):
    rl = RL(learn_from="orders", lr=0.04, tasks=16, kl_weight=0.1, average=0.9)
    config = Config(seed=1, steps=40, market=Market(futures=16), rl=rl, eval=Eval(every=20, tasks=64, futures=4))
    store, pipeline, status = _run(tmp_path, config)
    events = store.events(pipeline.run_id)
    of = {kind: [event for event in events if event["type"] == kind] for kind in {event["type"] for event in events}}
    assert status == "finished"
    assert "episodes" not in of and "text" not in of
    assert "rollout" not in {event["stage"] for event in of["stage"]}
    orders = of["started"][0]["orders"]
    assert len(orders) == 49 and orders[-1]["strategy"] == "flat"
    assert len(of["orders"]) == len(of["train"]) == 40
    windows = of["orders"][-1]["windows"]
    assert [w["task"] for w in windows] == [task["id"] for task in of["tasks"][-1]["tasks"]] and len(windows) == 12
    for window in windows:
        assert len(window["rewards"]) == len(window["policy"]) == 49
        assert sum(window["policy"]) == pytest.approx(1, abs=0.01)
        assert window["rewards"][-1] == 0
    first, last = of["train"][0], of["train"][-1]
    assert first["finished"] == pytest.approx(0.5) and last["finished"] > 0.9, "it found out that unfinished orders fail"
    assert first["kl"] < last["kl"] and first["entropy"] > last["entropy"]
    assert first["reward"] < last["reward"]
    assert last["groups_used"] == 16 and last["format"] < first["format"]
    scores = [event["score"] for event in of["eval"]]
    assert scores[0] < 0 < scores[-1]


def test_the_charge_shrinks_with_what_the_market_pays(tmp_path):
    rl = RL(learn_from="orders", lr=0.04, tasks=8, kl_weight=0.25, cover=0.75, relative=True)
    pipeline = Pipeline(Config(rl=rl, market=Market(futures=16), eval=Eval(tasks=24, futures=1)), Store(tmp_path / "test.db"), tmp_path)
    pipeline._prepare()
    pipeline._train_step()
    easy = pipeline._aim()
    best = grade(pipeline.forge.train(-1 % 2**31, 320), BOARD.orders, pipeline.config).rewards.max(axis=0).mean()
    assert (easy.charge, easy.cover) == (pytest.approx(0.25 * best), pytest.approx(0.75 * best))
    pipeline.params = replace(pipeline.params, edges=tuple(edge / 2 for edge in pipeline.params.edges), generation=1)
    pipeline._open_market()
    pipeline._train_step()
    hard = pipeline._aim()
    assert hard.charge < 0.6 * easy.charge
    assert hard.cover / hard.charge == pytest.approx(3)
    shown = [event["aim"]["charge"] for event in pipeline.store.events(pipeline.run_id) if event["type"] == "orders"]
    assert shown == [pytest.approx(easy.charge, abs=1e-3), pytest.approx(hard.charge, abs=1e-3)]


@pytest.mark.parametrize(
    ("backend", "rl", "says"),
    [
        ("linear", {"learn_from": "books"}, "unknown learn_from"),
        ("linear", {"relative": True}, "relative"),
        ("linear", {"learn_from": "orders", "kl_weight": 0.0}, "above 0"),
        ("linear", {"learn_from": "orders", "cover": 0.0}, "above 0"),
        ("tinker", {"learn_from": "orders"}, "hosted service"),
    ],
)
def test_settings_for_learning_from_every_order_are_checked(backend, rl, says):
    with pytest.raises(ValueError, match=says):
        Config(backend=backend, rl=RL(**rl))


@pytest.mark.parametrize("wrong", [{"advantage": "centered"}, {"warm_samples": 6}, {"warm_samples": -1}])
def test_settings_for_answers_of_the_warm_start_are_checked(wrong):
    with pytest.raises(ValueError, match="warm_samples"):
        Config(rl=RL(**{"samples": 6, "warm_samples": 1, "advantage": "softmax", **wrong}))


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


def test_at_a_promotion_the_training_can_start_again_from_the_champion(tmp_path, monkeypatch):
    met, step = {}, LinearPolicy.optim_step

    def watched(self, lr, norm):
        met[pipeline.step] = (self.get_state()["w"], self._t, sum(np.abs(m).sum() for m in self._m.values()))
        return step(self, lr, norm)

    monkeypatch.setattr(LinearPolicy, "optim_step", watched)
    rl, rewards = RL(learn_from="orders", lr=0.04, tasks=16, kl_weight=0.1, average=0.9), {}
    for again in (False, True):
        config = Config(seed=1, steps=60, market=Market(futures=16), rl=replace(rl, restart=again), eval=Eval(every=20, tasks=64, futures=4))
        store = Store(tmp_path / f"{again}.db")
        pipeline = Pipeline(config, store, tmp_path / str(again))
        assert pipeline.run() == "finished"
        events = store.events(pipeline.run_id)
        promoted = [event for event in events if event["type"] == "promoted" and event["step"] < config.steps]
        assert promoted, "a promotion at the last step has no step after it"
        for event in promoted:
            champion = json.loads((tmp_path / str(again) / event["checkpoint"] / "linear.json").read_text())
            weights, steps, memory = met[event["step"] + 1]  # what the first step in the new market starts from
            same = all(np.allclose(weights[head], champion[head]) for head in champion)
            assert same == again, "the champion holds an average, the weights in training have moved on"
            assert (steps == 0 and memory == 0) == again, "and only a new optimizer has forgotten the market before"
        rewards[again] = {event["step"]: event["reward"] for event in events if event["type"] == "train"}
    first = promoted[0]["step"]
    assert all(rewards[True][s] == rewards[False][s] for s in range(1, first + 1)), "until a promotion nothing is different"
    assert any(rewards[True][s] != rewards[False][s] for s in range(first + 1, 61))


def test_every_batch_can_be_learned_twice(tmp_path, monkeypatch):
    read, learn = [], LinearPolicy.learn

    def watched(self, lessons, aim):
        before = self._t
        metrics, logprobs = learn(self, lessons, aim)
        read.append((pipeline.step, before, lessons, BOARD.on_board(np.zeros(49), np.exp(logprobs[0][0]))[1]))
        return metrics, logprobs

    monkeypatch.setattr(LinearPolicy, "learn", watched)
    rl = RL(learn_from="orders", lr=0.04, tasks=16, kl_weight=0.1, average=0.9, epochs=2)
    config = Config(seed=1, steps=3, market=Market(futures=16), rl=rl, eval=Eval(every=10, tasks=24, futures=1))
    store = Store(tmp_path / "test.db")
    pipeline = Pipeline(config, store, tmp_path)
    assert pipeline.run() == "finished"
    assert [step for step, *_ in read] == [1, 1, 2, 2, 3, 3]
    moved = [moves - read[0][1] for _, moves, *_ in read]
    assert moved == [0, 1, 2, 3, 4, 5], "the optimizer takes a step after each reading"
    shown = [event["windows"][0]["policy"] for event in store.events(pipeline.run_id) if event["type"] == "orders"]
    for (*_, lessons, before), (*_, again, after), policy in zip(read[::2], read[1::2], shown, strict=True):
        assert again is lessons, "the second step learns from the same windows"
        np.testing.assert_allclose(policy, before, atol=1e-4, err_msg="the page shows what the policy thought before it learned")
        assert np.abs(after - before).max() > 1e-3
    assert pipeline._averaged == 3, "the average takes the weights once per batch"


def test_starting_again_is_not_offered_where_it_is_not_written():
    with pytest.raises(ValueError, match="starting again at a promotion"):
        Config(backend="tinker", rl=RL(restart=True))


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


def test_the_learning_rate_can_settle_at_the_end(tmp_path, monkeypatch):
    rates, step = [], LinearPolicy.optim_step
    monkeypatch.setattr(LinearPolicy, "optim_step", lambda self, lr, norm: rates.append(lr) or step(self, lr, norm))
    _run(tmp_path, Config(steps=4, rl=RL(lr=0.04, settle=0.5), eval=Eval(every=10, tasks=8, futures=1)))
    np.testing.assert_allclose(rates, [0.035, 0.03, 0.025, 0.02])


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
