"""The researcher: worlds from invented prices, what laws pay there, the notes, and a whole small run. Runs without a network."""

import io
import re
import zipfile
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from reflexive.market import archive
from reflexive.market.archive import Coin
from reflexive.research import laws, notes, pooled, report, rivals, study
from reflexive.research import steps as research
from reflexive.research.laws import NAMES, ORDER_FLOW, PLACE
from reflexive.research.steps import LINES, NONE, OF
from reflexive.research.worlds import HOUSE, PARTS, PRICE, Library, density, explained, fit, group, hour, invent, offers, shuffle, start_from
from reflexive.rl.tree import Aim
from reflexive.store import Store, plain


def coin(name: str, seed: int, first: str = "2020-06-01", last: str = "2026-12-01") -> Coin:
    """Moves that are large for days and small for days, and turnover that follows them a little."""
    rng, hours = np.random.default_rng(seed), hour(last) - hour(first)
    calm = np.zeros(hours)
    push = rng.normal(0, 0.06, hours)
    for decay in (0.98,):
        calm = np.convolve(push, decay ** np.arange(400))[:hours]
    move = 0.006 * np.exp(calm) * rng.standard_t(4, hours)
    close = 50 * np.exp(np.cumsum(move))
    high, low = (close * np.exp(sign * 0.004 * np.exp(calm) * rng.random(hours)) for sign in (1, -1))
    turnover = np.exp(13 + 0.5 * calm + rng.normal(0, 0.4, hours)).astype(np.float32)
    trades = (turnover / 900 * np.exp(rng.normal(0, 0.2, hours))).astype(np.float32)
    return Coin(name, hour(first), close, high, low, turnover, trades, turnover * rng.beta(20, 20, hours).astype(np.float32))


def some_coins(groups: range, each: int, first: str = "2020-06-01") -> dict[str, Coin]:
    """Names fall into ten groups by their hash, so names are tried until every group has its share."""
    found, tried = {}, 0
    while len(found) < len(groups) * each:
        name = f"C{tried}USDT"
        tried += 1
        if group(name) in groups and sum(group(n) == group(name) for n in found) < each:
            found[name] = coin(name, tried, first)
    return found


@pytest.fixture(scope="module")
def library():
    library = Library(some_coins(range(10), 2), some_coins(range(3), 1, "2026-04-01"))
    library.house = pooled.regression(SimpleNamespace(all=lambda make, jobs: [make(library, *job) for job in jobs]), 12, 0)
    return library


@pytest.fixture(scope="module")
def world(library):
    return library.draw("lessons", 0, 1)[0]


def test_no_law_reads_the_future(library):
    one = next(iter(library.coins.values()))
    cut = {c: getattr(one, c)[:3000] for c in archive.COLUMNS}
    whole, known = replace(one, **cut), 2500
    other = replace(whole, **{c: np.concatenate([x[:known], x[known:][::-1] * 1.5]) for c, x in cut.items()})
    before, after = (laws.table(laws.series(c), library.crowd)[:, :known] for c in (whole, other))
    np.testing.assert_array_equal(before, after)


def test_the_parts_share_no_coin_and_no_hour(library):
    for name in ("lessons", "gate", "exam"):
        part = PARTS[name]
        for number in range(6):
            w, _ = library.draw(name, number, 3)
            assert all(part.groups[0] <= group(c) < part.groups[1] for c in w.coins)
            assert hour(part.first) <= w.start + w.past and w.start + w.past + part.future <= hour(part.last)
    assert PARTS["lessons"].last <= PARTS["gate"].first and PARTS["gate"].last <= PARTS["exam"].first
    assert PARTS["lessons"].groups[1] <= PARTS["gate"].groups[0] and PARTS["gate"].groups[1] <= PARTS["exam"].groups[0]


def test_markets_of_the_other_kind_are_worlds_of_their_own(library):
    names = library.alone("shares")
    assert set(names) == set(library.shares)
    w, _ = library.draw("shares", 1, 0)
    assert w.coins == (names[1],) and w.table.shape[2] == PARTS["shares"].past + PARTS["shares"].future


def test_a_hidden_law_is_the_one_that_pays(library, world):
    for law in ("the clock, Monday", "its turnover, day, plain", "eager buyers, week, either way"):
        hidden = library.world("lessons", world.coins, world.start, {law: 0.6})
        known = [int(offers(world, []).seems.argmax())]
        found = offers(hidden, known)
        assert OF[found.seems.argmax()] == OF[PLACE[law]]
        assert found.pays[PLACE[law]] > max(0, offers(world, known).pays[PLACE[law]]) + 2


def test_a_law_that_reads_prices_cannot_be_hidden_in_them(library, world):
    with pytest.raises(ValueError, match="reads prices"):
        library.world("lessons", world.coins, world.start, {"its trend, day, plain": 0.4})


def test_a_known_law_pays_nothing_more(world):
    best = int(offers(world, []).pays.argmax())
    again = offers(world, [best])
    assert again.pays[best] == again.seems[best] == -PRICE


def test_the_quick_pay_is_close_to_the_exact_sum(world):
    told = invent(world, {"the clock, weekend": 0.15, "its trend, day, plain": -0.15})
    found, none = offers(told, []), explained(told, [])
    for name in ("the clock, weekend", "its trend, day, plain", "the clock, Monday"):
        assert found.pays[PLACE[name]] == pytest.approx(explained(told, [PLACE[name]]) - none - PRICE, abs=1.5)
    assert none == 0


def test_research_starts_where_the_house_model_ends(library):
    """One regression for all coins helps on a coin that it has not seen, and what it says pays no more."""
    worlds = [library.draw("gate", number, 1)[0] for number in range(4)]
    gains = [pooled.explains(library, number, 1, "gate") for number in range(4)]
    after = [start_from(world, library.house) for world in worlds]
    assert np.mean(gains) > 3
    assert np.mean([offers(w, []).pays.max() for w in after]) < np.mean([offers(w, []).pays.max() for w in worlds]) / 2
    for gain, world, now in zip(gains, worlds, after, strict=True):
        # The same sum in the units of what it expects
        later = slice(world.past, None)
        here, there = (density(w.move[0, later], fit(w, [])[-1]) for w in (world, now))
        told = (there - library.house @ world.table[:, 0, later] - here)[world.traded[0, later]]
        assert gain == pytest.approx(told.mean() * 1000, abs=0.2)


def test_a_regression_of_their_own_learns_what_only_these_markets_have(library):
    worlds = [library.world("shares", (name,), library.draw("shares", 0, 0)[0].start, {"the clock, weekend": -0.8}) for name in library.alone("shares")]
    markets = SimpleNamespace(house=library.house, draw=lambda part, number, seed: (worlds[number], None))
    before = [pooled.explains(markets, number, 0, "shares") for number in range(3)]
    assert np.mean(pooled.own(markets, 3, 0, "shares")) > np.mean(before) + 20
    with pytest.raises(ValueError, match="different months"):  # the past of one would be the future of another
        pooled.own(library, 3, 1, "gate")


def test_nothing_pays_when_the_hours_are_shuffled(world):
    mixed = shuffle(world, np.random.default_rng(0))
    np.testing.assert_array_equal(np.sort(mixed.move[0]), np.sort(world.move[0]))
    assert offers(mixed, []).pays.max() <= -PRICE


@pytest.fixture(scope="module")
def lessons(library):
    return [step for number in range(12) for step in research.lesson_steps(library, number, 1)]


def test_hours_that_nobody_traded_tell_nothing(library, world):
    """A coin that was removed, or a pause, must not look like a calm market."""
    name = world.coins[0]
    one, first = library.coins[name], world.start + world.past + 500 - library.coins[name].first_hour
    still = lambda x, y: np.concatenate([x[:first], y(x[first : first + 900]), x[first + 900 :]])  # noqa: E731
    paused = replace(one, **{c: still(getattr(one, c), lambda x, c=c: np.full_like(x, one.close[first - 1] if c in ("close", "high", "low") else 0)) for c in archive.COLUMNS})
    w = Library(library.coins | {name: paused}, library.shares).world("lessons", (name,), world.start)
    assert (~w.traded).sum() == 901  # the move into the first hour after it is one over the whole pause
    wild = replace(w, move=np.where(w.traded, w.move, 50))
    for some in ([], [3, 80]):
        for a, b in ((offers(w, some).pays, offers(wild, some).pays), (offers(w, some).seems, offers(wild, some).seems)):
            np.testing.assert_allclose(a, b)
        assert explained(w, some) == pytest.approx(explained(wild, some))


def test_lessons_never_speak_of_the_columns_that_come_later(lessons):
    words = {word for line in ORDER_FLOW for word in line.split()} - {"its", "of", "all", "coins", "size"}
    rng = np.random.default_rng(0)
    for step in lessons:
        text = notes.write(step, rng, 1.0).text
        assert not any(word in text.split() for word in words)
        assert not any(name in text for name in step.coins) and "202" not in text


def test_every_answer_means_one_law_and_its_line_says_what_is_known_about_it(lessons):
    rng, every = np.random.default_rng(0), set(notes.spellings())
    for step in lessons[:20]:
        page = notes.write(step, rng, 0.5)
        assert set(page.replies) == set(np.flatnonzero(step.open)) and len(set(page.replies.values())) == len(page.replies)
        assert set(page.replies.values()) <= every
        lines = dict(re.findall(r"^([A-Z])\. .+: (.+)$", page.text, re.MULTILINE))
        most = [max(map(abs, map(int, re.findall(r"[+-]?\d", line)))) for line in lines.values()]
        assert most == sorted(most, reverse=True)
        # Lines with the same highest digit are in order, too
        clearest = np.abs(step.clear[research.PLOTS]).max(axis=1)[step.order]
        assert len(lines) == len(step.order) == step.there.sum() and (np.diff(clearest) <= 0).all()
        assert all(list(lines).index(reply.split()[-1]) == list(step.order).index(OF[k]) for k, reply in page.replies.items() if k != NONE)
        for k, reply in page.replies.items():
            *span, use, letter = reply.split() if k != NONE and LINES[OF[k]] != NAMES[k] else ("", "", reply)
            if use:
                assert NAMES[k].endswith(f", {' '.join(span)}, {use}" + " way" * (use == "either"))
                shown = lines[letter].split(", either ")[use == "either"].split()
                level = {" ".join(span): shown[shown.index(span[0]) + 1]} if " ".join(span) in research.SHOWN else {}
            else:
                level = {"hours": lines[letter]} if k != NONE else {}
            for name, says in level.items():
                assert int(says) == step.plots[OF[k], research.SHOWN.index(name) + 3 * (use == "either")]


def test_lines_by_lot_keep_their_digits_and_lose_their_place(lessons):
    for step in lessons[:20]:
        mixed = replace(step, mixed=True)
        assert sorted(mixed.order) == sorted(step.order)
        one, other = (notes.write(s, np.random.default_rng(0), 0).text for s in (step, mixed))
        digits = lambda text: sorted(re.findall(r"^[A-Z]\. (.+)$", text, re.MULTILINE))  # noqa: E731
        assert digits(one) == digits(other)
    assert np.mean([replace(s, mixed=True).order[0] == s.order[0] for s in lessons]) < 0.3


def test_nobody_names_what_is_known_or_missing(lessons):
    ways = [rivals.fixed_list(lessons), rivals.full_search, rivals.hindsight, rivals.some_tries(30, np.random.default_rng(0)), rivals.Reader()]
    for way in ways:
        for step, k in zip(lessons, rivals.choose(lessons, way(lessons)), strict=True):
            assert step.open[k]
    assert rivals.earned(lessons, rivals.choose(lessons, rivals.hindsight(lessons))).min() >= 0


def test_who_knows_the_later_months_tells_every_lasting_law_from_luck(lessons):
    mean = lambda scores: np.nanmean(rivals.lasting(lessons, scores))  # noqa: E731
    assert mean(rivals.hindsight(lessons)) == 1 and mean(-rivals.hindsight(lessons)) == 0
    assert mean(np.zeros((len(lessons), NONE + 1))) == 0.5


def test_the_small_reader_learns_to_read(lessons):
    reader, aim = rivals.Reader(), Aim(0.05, 0.1)
    score = lambda: np.mean([rivals.rewards(s.pays, 3.0)[k] for s, k in zip(lessons, rivals.choose(lessons, reader(lessons)), strict=True)])  # noqa: E731
    before = score()
    for _ in range(60):
        reader.learn(lessons, aim, 3.0, 0.02)
    assert score() > before + 0.3


def test_a_monthly_file_is_read_in_memory():
    def packed(rows):
        file = io.BytesIO()
        with zipfile.ZipFile(file, "w") as z:
            z.writestr("A.csv", "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker,taker_quote,ignore\n" + "\n".join(rows))
        return file.getvalue()

    hours = [480_000, 480_001, 480_004]
    for unit in (3_600_000, 3_600_000_000):  # milliseconds, and the microseconds of newer files
        bars = archive.read_bars(packed([f"{h * unit},1,3,0.5,2,10,0,20,7,5,{h - 479_990},0" for h in hours]))
        one = archive.on_a_grid("AUSDT", bars)
        assert one.first_hour == 480_000 and len(one.close) == 5
        assert one.close.tolist() == [2] * 5 and one.high.tolist() == [3, 3, 2, 2, 3]
        assert one.turnover.tolist() == [20, 20, 0, 0, 20] and one.bought.tolist() == [10, 11, 0, 0, 14]
        # A market that was removed goes on in the files at its last price
        bars = np.vstack([bars, [[h, 2, 2, 2, 0, 0, 0] for h in range(480_005, 480_009)]])
        assert len(archive.on_a_grid("AUSDT", bars).close) == 5


def test_a_whole_run_with_the_small_reader(library, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for folder, some in ((archive.COINS, library.coins), (archive.SHARES, library.shares)):
        folder.mkdir(parents=True)
        for one in some.values():
            archive.save(one, folder)
    np.save(HOUSE, library.house)
    events: list[dict] = []
    store = Store(":memory:")
    store.subscribe(events.append)
    settings = study.Settings(learner="numbers", rate=0.02, steps=8, every=4, batch=4, gate_worlds=10, exam_worlds=8)
    assert study.Study(settings, store, tmp_path).run() == "finished"
    types = [event["type"] for event in events]
    assert types.count("learned") == 8 and types.count("gate") == 2 and types[-1] == "finished"
    parts = {event["part"] for event in events if event["type"] == "exam"}
    assert {"real", "real, house", "no names", "lines by lot", "shuffled", "clock 0.0", "new column 0.6"} <= parts
    assert (tmp_path / "research" / "run-1" / "examined" / "reader.npy").exists()
    alone = [event for event in events if event["type"] == "programme" and event["part"] in ("shares", "shares, house")]
    assert all(len(event["laws"]) == len(event["explains"]) == 3 for event in alone)
    for event in events:
        study.say(event)
    # What the page shows of it
    shown = plain(report.results(store, [1], tmp_path))
    assert len(shown["runs"][0]["scores"]) == 3 and set(shown["hidden"]) == set(research.KINDS)
    assert all(len(found) == len(study.STRENGTHS) for kind in shown["hidden"].values() for found in kind.values())
    for question in shown["questions"]:
        assert question["notes"].startswith("Laws that are known:")
        assert sum(answer["share"] for answer in question["answers"]) < 1.001
        assert max(answer["pays"] for answer in question["answers"]) >= 0  # the best answer is there, and none pays 0
    script = (report.TARGET.parents[1] / "research.js").read_text()
    assert all(0 <= row["value"] <= 1 for rows in shown["lasting"].values() for row in rows)
    everybody = {*shown["who"], *(row["who"] for rows in shown["alone"].values() for row in rows)}
    assert "own regression" in everybody
    assert all(re.search(rf'^  "?{name}"?: \[', script, re.MULTILINE) for name in everybody)
