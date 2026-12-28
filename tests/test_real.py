"""Real history: what a fold may learn from, and what it is judged on. Runs without a network."""

from dataclasses import replace

import numpy as np
import pytest

from reflexive.config import RL, Config, Eval, Market
from reflexive.env.harness import describe
from reflexive.market import real
from reflexive.market.arena import HISTORY, HORIZON
from reflexive.market.real import EndOfHistory, History, RealForge, download, load_history
from reflexive.pipeline import Pipeline
from reflexive.store import Store

MARKET = Market(source="real", symbols=("AAA", "BBB"), start="2024-01-01", judge_from="2024-06-01", fold_days=60)
CONFIG = Config(market=MARKET)


@pytest.fixture(scope="module")
def history():
    rng = np.random.default_rng(0)
    bars = 300 * 24
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, (2, bars)), axis=1))
    return History(("AAAUSDT", "BBBUSDT"), real._hour("2024-01-01"), close, rng.lognormal(size=(2, bars)))


def test_everything_a_fold_learns_from_is_over_before_it_is_judged(history):
    for fold in (0, 1):
        forge = RealForge(CONFIG, fold, history)
        learned = forge.train(1, 2000)
        judged = forge.held_out(80)
        last_seen = max(task.cluster for task in learned) + HORIZON
        first_judged = min(task.cluster for task in judged)
        assert min(task.cluster for task in learned) >= HISTORY
        assert first_judged - last_seen >= MARKET.embargo_days * 24
        assert max(task.cluster for task in judged) + HORIZON <= forge.judged[1]


def test_the_next_fold_moves_forward_and_history_ends(history):
    first, second = (RealForge(CONFIG, fold, history) for fold in (0, 1))
    assert second.judged[0] == first.judged[1]
    assert second.train_until > first.train_until
    with pytest.raises(EndOfHistory, match="fold 2"):
        RealForge(CONFIG, 2, history)


def test_judged_futures_never_overlap_and_coins_share_their_hour(history):
    tasks = RealForge(CONFIG, 0, history).held_out(10_000)
    hours = sorted({task.cluster for task in tasks})
    assert min(np.diff(hours)) >= HORIZON
    assert len(tasks) == 2 * len(hours)


def test_used_days_stay_used_when_the_borders_move(history):
    store = Store(":memory:")

    def look(score, n=20, fold=0, **changes):
        forge = RealForge(replace(CONFIG, market=replace(MARKET, **changes)), fold, history)
        return store.look(1, forge.exam(forge.held_out(n)), 1, score, 0.0)

    assert look(0.1) == 1
    assert look(0.2, n=60) == 2, "more windows from the same days"
    assert look(0.3, judge_from="2024-06-02") == 3, "59 of the 60 days have been used"
    assert look(0.4, fold=1) == 2, "its first day was the last one of the moved exam"


def test_a_task_holds_the_prices_around_its_hour(history):
    task = RealForge(CONFIG, 0, history).held_out(4)[1]
    t = task.cluster
    log_price = np.log(history.close[1])
    np.testing.assert_allclose(task.history.sum(), log_price[t - 1] - log_price[t - HISTORY - 1])
    np.testing.assert_allclose(task.futures[0].sum(), log_price[t + HORIZON - 1] - log_price[t - 1])
    assert task.label == "BBB, 01 Jun 2024 00:00 UTC"
    assert task.regime is None


def test_prices_after_a_decision_change_nothing_that_is_read_before_it(history):
    """The placebo in the gate only covers the trading. This covers what the model reads."""

    def read(tasks):
        return [(describe(task), task.backtest(0, 24)) for task in tasks]

    forge = RealForge(CONFIG, 0, history)
    tasks = forge.held_out(120)
    for t in sorted({task.cluster for task in tasks})[::20]:
        close, volume = history.close.copy(), history.volume.copy()
        close[:, t:] *= np.linspace(1.5, 3, close.shape[1] - t)
        volume[:, t:] *= 10
        other = RealForge(CONFIG, 0, replace(history, close=close, volume=volume))
        until_now = [i for i, task in enumerate(tasks) if task.cluster <= t]
        changed = other.held_out(120)
        assert read(tasks[i] for i in until_now) == read(changed[i] for i in until_now)
        assert read(tasks) != read(changed) or t == max(task.cluster for task in tasks)
        assert read(forge.train(1, 50)) == read(other.train(1, 50))


def test_a_language_model_is_never_judged_on_days_it_may_have_read_about():
    early = Market(source="real", judge_from="2025-04-01")
    with pytest.raises(ValueError, match="released on 2025-04-28"):
        Config(backend="mlx", market=early)
    Config(backend="linear", market=early)  # the fast policy has never read anything


def test_the_calendar_marks_what_was_trained_on_and_what_was_judged():
    rng = np.random.default_rng(0)
    long = History(("AAAUSDT",), real._hour("2023-01-01"), 1 + rng.random((1, 700 * 24)), 1 + rng.random((1, 700 * 24)))
    calendar = RealForge(CONFIG, 0, long).calendar()
    split = calendar["split"]
    assert len(split) == 364
    assert (split == 2).sum() == MARKET.fold_days
    assert (split == 1).sum() == MARKET.embargo_days
    assert (np.diff(split) >= 0).all()


def test_outages_repeat_the_last_bar_and_pages_may_overlap(monkeypatch):
    def fetch(symbol, hour):
        hours = [h for h in range(hour, hour + 1200) if h % 7 != 3]
        return [[h * 3_600_000, "0", "0", "0", str(h), "1.5"] for h in hours]

    monkeypatch.setattr(real, "_fetch", fetch)
    close, volume = download("AAAUSDT", 7000, 9500)
    assert len(close) == 2500
    assert close[3] == close[2] == 7002
    assert close[-1] in (9499, 9498)
    assert not np.isnan(volume).any()


def test_prices_are_downloaded_once(monkeypatch, tmp_path):
    calls = []

    def fake(symbol, first, last):
        calls.append(symbol)
        return np.ones(last - first), np.ones(last - first)

    monkeypatch.setattr(real, "download", fake)
    for _ in range(2):
        load_history.cache_clear()
        load_history(("AAAUSDT", "BBBUSDT"), "2026-01-01", tmp_path)
    assert calls == ["AAAUSDT", "BBBUSDT"]


def test_a_run_on_real_prices_needs_no_ground_truth_and_stops_when_history_ends(monkeypatch, tmp_path, history):
    monkeypatch.setattr(real, "load_history", lambda *_: history)
    monkeypatch.setattr("reflexive.pipeline.decide", lambda *_: _Yes())
    config = Config(market=MARKET, steps=10, rl=RL(tasks=2, samples=4), eval=Eval(every=1, tasks=8))
    store = Store(tmp_path / "real.db")
    pipeline = Pipeline(config, store, tmp_path)
    assert pipeline.run() == "finished"
    events = store.events(pipeline.run_id)
    assert [e["generation"] for e in events if e["type"] == "market"] == [0, 1]
    assert [e["step"] for e in events if e["type"] == "history_ends"] == [2]
    assert all(e["oracle"] is None and e["edges"] is None for e in events if e["type"] == "market")


class _Yes:
    passed = True

    def to_dict(self):
        return {"passed": True, "checks": []}
