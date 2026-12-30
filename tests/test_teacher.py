"""The teacher averages, so that the policy does not have to."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from reflexive.config import RL, Config, Eval, Market
from reflexive.env.tasks import ArenaForge
from reflexive.evals.evaluate import grade
from reflexive.market.arena import MarketParams
from reflexive.pipeline import Pipeline
from reflexive.rl.gap import Gap
from reflexive.rl.orders import BOARD, order_list
from reflexive.rl.teacher import _PLACES, Teacher
from reflexive.store import Store

RULES = RL(learn_from="orders", teacher=4000, kl_weight=0.0, cover=0.1, relative=True, learn_gap=True)
CONFIG = Config(market=Market(futures=16, impact=0.3), rl=RULES)


class Watched(ArenaForge):
    """Remembers which windows it was asked for."""

    def __init__(self, *args):
        super().__init__(*args)
        self.asked, self.given = [], []

    def train(self, step, n, futures=None):
        tasks = super().train(step, n, futures)
        self.asked.append(step)
        self.given += tasks
        return tasks


@pytest.fixture(scope="module")
def forge():
    return Watched(CONFIG, MarketParams())


@pytest.fixture(scope="module")
def teacher(forge):
    return Teacher(forge, BOARD, CONFIG)


def _alike(tasks, words):
    return np.array([task.words == words for task in tasks])


def _by_hand(each, same):
    """[orders, windows] -> the average over the same windows, with two average windows on top."""
    return (each[:, same].sum(axis=1) + 2 * each.mean(axis=1)) / (same.sum() + 2)


def test_it_averages_windows_that_read_alike(forge, teacher):
    assert teacher.windows == len(forge.given) == 4000
    every, seen = grade(forge.given, BOARD.orders, CONFIG), Counter(task.words for task in forge.given)
    (often, _), *_, (rare, once) = seen.most_common()
    assert once < 3, "some words are rare, and there the average of all windows helps out"
    for words in (often, rare):
        same = _alike(forge.given, words)
        known = teacher.grades([forge.given[int(same.argmax())]])
        np.testing.assert_allclose(known.rewards[:, 0], _by_hand(every.rewards, same))
        for k in range(2):
            np.testing.assert_allclose(known.trades[:, 0, k], _by_hand(every.trades[:, :, k], same))


def test_words_that_no_window_had_get_the_average_of_all(forge, teacher):
    unseen = next(words for words in _PLACES if not _alike(forge.given, words).any())
    known = teacher.grades([replace(forge.given[0], words=unseen)]).rewards[:, 0]
    np.testing.assert_allclose(known, grade(forge.given, BOARD.orders, CONFIG).rewards.mean(axis=1))


def test_its_windows_are_its_own(forge, teacher):
    """No window of an exam, of a training step, of the yardsticks or of the warm start."""
    assert len(set(forge.asked)) == len(forge.asked) == 2
    assert min(forge.asked) > 10**9 and not {-1 % 2**31, -2 % 2**31} & set(forge.asked)
    own = {task.history.tobytes() for task in forge.given}
    fresh = ArenaForge(CONFIG, MarketParams())
    others = [*fresh.held_out(200), *(task for step in range(1, 20) for task in fresh.train(step, 18))]
    assert not own & {task.history.tobytes() for task in others}
    assert {task.costs.impact for task in forge.given} == {0.0}, "it sees replays, and these do not know the cost"


def test_a_corrected_average_is_the_average_of_corrected_windows(forge, teacher):
    """What real orders show is linear in how much an order trades. So nothing has to be replayed again."""
    rng, gap, listed = np.random.default_rng(0), Gap(), order_list(0.05)
    some = forge.given[:200]
    orders = [listed.orders[k] for k in rng.choice(len(listed), len(some), p=listed.prior)]
    gap.learn(some, orders, forge.place(some, orders, rng))
    every = grade(forge.given, BOARD.orders, CONFIG)
    single = every.rewards - gap.missing(BOARD.orders, every.trades)
    same = _alike(forge.given, forge.given[0].words)
    known = teacher.grades(forge.given[:1])
    corrected = known.rewards - gap.missing(BOARD.orders, known.trades)
    np.testing.assert_allclose(corrected[:, 0], _by_hand(single, same))
    assert np.abs(corrected - known.rewards).max() > 0.05


def test_the_loop_learns_from_a_teacher(tmp_path):
    rl = RL(learn_from="orders", lr=0.04, tasks=16, kl_weight=0.0, cover=0.1, relative=True, learn_gap=True, teacher=4000, average=0.9)
    config = Config(seed=1, steps=40, market=Market(futures=4, impact=0.3), rl=rl, eval=Eval(every=20, tasks=64, futures=4))
    store = Store(tmp_path / "test.db")
    pipeline = Pipeline(config, store, tmp_path)
    assert pipeline.run() == "finished"
    events = store.events(pipeline.run_id)
    of = {kind: [event for event in events if event["type"] == kind] for kind in {event["type"] for event in events}}
    lessons: dict[tuple, list] = {}
    for step, given in zip(of["orders"], of["tasks"], strict=True):
        for window, task in zip(step["windows"], given["tasks"], strict=True):
            facts = tuple(line.rpartition(", ")[2] for line in task["prompt"].splitlines()[1:5])
            lessons.setdefault((step["step"], given["tasks"][0]["id"][:2], facts), []).append(window["rewards"])
    twins = [rows for rows in lessons.values() if len(rows) > 1]
    assert twins and all(rows[0] == row for rows in twins for row in rows), "what reads alike is taught alike"
    assert of["eval"][0]["score"] < 0 < of["eval"][-1]["score"]
    assert {event["aim"]["charge"] for event in of["orders"]} == {0.0}
    # The page draws maps of all combinations of words: what a perfect copy of the lesson would do, and what the model did.
    words = of["started"][0]["words"]
    for task, place in zip(ArenaForge(config, MarketParams()).held_out(64), of["market"][0]["windows"]["place"], strict=True):
        assert task.words == tuple(phrases[place // 5 ** (3 - k) % 5] for k, phrases in enumerate(words))
    start, *later = of["eval"]
    assert "taught" not in start, "it draws its answers by lot, so there is nothing to compare"
    assert all(len(exam["taught"]) == 625 and set(exam["taught"]) == {0, 1, 2, 3} for exam in later)
    # An exam takes the likeliest strategy first. That is not always the one of the best order: a strategy with one good
    # size and many bad ones is less likely than staying out.
    known, cover = pipeline._corrected(pipeline.teacher.everywhere()), pipeline._aim().cover
    likely = BOARD.prior[:, None] * np.exp(known / cover)
    copied = np.array([part.sum(axis=0) for part in np.split(likely, [16, 32, 48])]).argmax(axis=0)
    now = pipeline._taught()
    assert now["taught"] == copied.tolist() != [BOARD.orders[k].strategy for k in known.argmax(axis=0)]
    assert 0 < now["teacher"] < now["within_reach"]


def test_settings_for_a_teacher_are_checked():
    with pytest.raises(ValueError, match="a teacher grades the orders of a list"):
        Config(rl=RL(teacher=1000))
    with pytest.raises(ValueError, match="only a teacher can do without kl_weight"):
        Config(rl=RL(learn_from="orders", kl_weight=0.0))
    with pytest.raises(ValueError, match="only a teacher can do without kl_weight"):
        Config(rl=RL(learn_from="orders", teacher=1000, kl_weight=-0.1))
    with pytest.raises(ValueError, match="cover above 0"):
        Config(rl=RL(learn_from="orders", teacher=1000, cover=0.0))
