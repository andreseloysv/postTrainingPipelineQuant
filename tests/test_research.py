"""The researcher: worlds from invented prices, what laws pay there, the notes, and a whole small run. Runs without a network."""

import io
import json
import re
import zipfile
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from reflexive.market import archive
from reflexive.market.archive import Coin
from reflexive.research import forward, laws, notes, pooled, report, rivals, sources, study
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
        assert "the most first" in one and "first" not in other  # the notes promise no order that they do not have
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


class Here(research.Workers):
    """The same work without other processes."""

    def __init__(self, library):
        self.library = library

    def __exit__(self, *_):
        pass

    def all(self, make, jobs, **settings):
        return [make(self.library, *job, **settings) for job in jobs]


@pytest.fixture(scope="module")
def paid(library):
    """The library with funding every eight hours, and strengths for the wide regression that are not fitted to anything."""
    for k, (name, one) in enumerate(library.coins.items()):
        settled = np.arange(one.first_hour - one.first_hour % 8, one.first_hour + len(one.close), 8)
        library.__dict__.setdefault("rates", {})[name] = settled, 1e-4 * np.random.default_rng(k).normal(1, 2, len(settled))
    library.__dict__.pop("everybody", None)
    library.wide = np.append(library.house, np.random.default_rng(0).normal(0, 0.02, len(sources.NAMES)))
    return library


def until(library, last: int, count: int = 99) -> Library:
    """The same coins, or the first ones of them, as they were known at the end of this hour."""
    cut = lambda one: replace(one, **{c: getattr(one, c)[: last + 1 - one.first_hour] for c in archive.COLUMNS})  # noqa: E731
    known = Library({name: cut(one) for name, one in list(library.coins.items())[:count]}, {})
    known.house, known.wide = library.house, library.wide
    known.rates = {name: tuple(x[settled <= last] for x in (settled, rate)) for name, (settled, rate) in library.rates.items()}
    return known


def test_the_wide_regression_reads_no_future(paid):
    world, _ = paid.draw("gate", 0, 1)
    hours = 3000
    before, after = (x.everything(x.world("gate", world.coins, world.start))[:, 0, :hours] for x in (until(paid, world.start + hours), paid))
    np.testing.assert_allclose(before, after, atol=1e-5)
    assert len(before) == len(NAMES) + len(sources.NAMES) == len(paid.wide)


def test_the_calendar_follows_the_clocks_of_new_york():
    utc = lambda text: int(np.datetime64(text, "h").astype(int))  # noqa: E731
    at = np.array([utc("2024-01-31T19"), utc("2024-03-20T18"), utc("2024-07-11T12"), utc("2024-07-11T13"), utc("2024-07-11T11"), utc("2024-07-13T12")])
    says = sources.news(at)
    fed, prices = says[:3], says[3:]
    assert fed[0].tolist() == [1, 1, 0, 0, 0, 0] and prices.tolist() == [[0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0]]
    week = sources.week(np.array([utc("2024-01-01T05"), utc("2024-07-01T04"), utc("2024-07-01T03")]))  # Monday begins there, twice, and an hour before
    assert week.argmax(axis=0).tolist() == [0, 0, 167] and week.sum() == 3


def test_memory_fades_and_funding_counts_after_it_was_settled():
    once = np.zeros(200)
    once[20] = 1
    faded = sources.fading(once, 8)
    assert faded[19] == 0 and faded[100] / faded[92] == pytest.approx(0.5) and sources.fading(np.ones(50), 4) == pytest.approx(1)
    settled, hours = np.array([16, 24, 28]), np.arange(14, 30)
    known = sources.rate(settled, np.array([1e-4, 3e-4, 2e-4]), hours)
    assert np.isnan(known[:2]).all() and known[2] == known[9] == 1e-4 and known[10] == 3e-4
    assert known[14] == pytest.approx(4e-4)  # for four hours, so twice as much for eight
    assert np.isnan(sources.rate(np.zeros(0, int), np.zeros(0), hours)).all()


def test_the_wide_regression_finds_an_hour_of_the_week(paid):
    """Somebody makes moves larger in one hour of the week, on all coins. No law can say that."""
    place = len(NAMES) + sources.KINDS["hours of the week"].index("Tuesday, 09:00 in New York")
    drawn = {number: paid.draw("lessons", number, 0) for number in range(6)}
    louder = {number: (replace(w, move=w.move * np.exp(0.7 * paid.everything(w)[place])), rng) for number, (w, rng) in drawn.items()}
    fitted = lambda worlds: pooled.regression(Here(SimpleNamespace(draw=lambda part, number, seed: worlds[number], everything=paid.everything)), 6, 0, wide=True)  # noqa: E731
    before, after = fitted(drawn), fitted(louder)
    assert (after - before).argmax() == place and (after - before)[place] == pytest.approx(0.7, abs=0.05)


def test_a_forecast_knows_nothing_of_the_months_that_it_is_judged_on(paid, lessons):
    part, last = "from 2026-08", hour("2026-08-01") - 1
    ways = {"fixed list": lambda steps, scores=rivals.fixed_list(lessons): rivals.choose(steps, scores(steps))}
    known, whole = until(paid, last, 5), until(paid, hour("2026-12-01") - 1, 5)
    then, later = (forward.forecast(Here(x), x, part, ways) for x in (known, whole))
    assert then == later and len(then) == 5
    for says in then.values():
        assert set(says) == {"no law", "house model", "wide regression", "fixed list"} and "no law" in says["fixed list"]
    judged = lambda first, coins=then: forward.judge(Here(whole), coins, part, forward._four("2026-08"), first, paid.house, paid.wide)  # noqa: E731
    found = judged("2026-08-01")
    assert list(found) == ["2026-08", "2026-09", "2026-10", "2026-11"]
    assert found["2026-08"]["hours"] - judged("2026-08-02")["2026-08"]["hours"] == 24 * len(then)  # the first day does not count
    # Who says what the description without laws says explains nothing
    empty = {name: says | {"fixed list": {"no law": says["no law"]}} for name, says in then.items()}
    assert judged("2026-08-01", empty)["2026-09"]["who"]["fixed list"]["explains"] == 0
    assert found["2026-09"]["who"]["house model"]["explains"] > 3


def test_the_frozen_file_is_judged_as_it_was_written(paid, lessons, tmp_path, monkeypatch, capsys):
    """Written when a month was over and read again after the next one, it says what the forecasts said, but for rounding."""
    then, later = until(paid, hour("2026-08-01") - 1, 4), until(paid, hour("2026-12-01") - 1, 4)
    chosen = [("old coins", 7)]
    for name, value in {
        "FROZEN": tmp_path / "frozen.json", "RESULTS": tmp_path / "forward.json", "PART": "from 2026-08", "FIRST": "2026-08-02", "REHEARSAL": "2026-07",
        "BEFORE": ["2026-05"], "Library": lambda months: then, "Workers": lambda count, months: Here(later if "2026-08" in months else then),
        "_books": lambda months, kept=None: (kept or chosen, {month: {"five books": 1.5} for month in months}),
    }.items():
        monkeypatch.setattr(forward, name, value)
    ways = {"first line": lambda steps, scores=rivals.first_line(lessons, 3.0): rivals.choose(steps, scores(steps))}
    (tmp_path / "adapters.safetensors").write_bytes(b"weights")
    forward.freeze(ways, {"model": tmp_path})
    with pytest.raises(ValueError, match="not to be changed"):
        forward.freeze(ways, {})
    frozen = json.loads((tmp_path / "frozen.json").read_text())
    assert len(frozen["wide regression"]) == len(paid.wide) and len(frozen["models"]["model"]["weights"]) == 64
    assert len(frozen["coins"]) == 4 and frozen["books"]["signal and days held"] == [["old coins", 7]]
    with pytest.raises(ValueError, match="not for 2026-12"):
        forward.add(["2026-11", "2026-12"])
    found = forward.add(["2026-08"])
    assert list(found["regressions"]) == list(json.loads((tmp_path / "forward.json").read_text())["regressions"]) == ["2026-05", "2026-06", "2026-07", "2026-08"]
    told = forward.forecast(Here(then), then, "from 2026-08", ways)
    exact = forward.judge(Here(later), told, "from 2026-08", ["2026-08"], "2026-08-02", paid.house, paid.wide)["2026-08"]
    for who, says in exact["who"].items():
        assert found["regressions"]["2026-08"]["who"][who]["explains"] == pytest.approx(says["explains"], abs=0.02)
    assert found["regressions"]["2026-08"]["hours"] == exact["hours"] == 30 * 24 * 4
    forward.say(found)
    assert capsys.readouterr().out.count("2026-08, 4 coins: house model") == 1
