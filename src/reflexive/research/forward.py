"""Forecasts for months that have not happened yet.

An exam on the past leaves a doubt: whoever made it may have known how the story went on. Here everything that could be chosen
later stands in one file, as plain numbers, and the file was public before the first hour that counts. For every coin that was
traded all through the last four months of 2026 it says how large its moves usually are and how strongly they follow what: as told
by the two regressions, by the language model, and by the simple ways to name laws. Once a month is over,

    uv run python -m reflexive.market.archive 2027-01
    uv run python -m reflexive.research.forward 2027-01

download it and do the sum. Nothing is fitted again, so a later month leans on an older past. The five books of market/books.py are
judged on the same months. They trade by a fixed rule and need no numbers of their own.

The same sum for older months says what a month usually brings: three times a year, all strengths as they are here, and the usual
size of every coin's moves from the four months before.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from reflexive.market import books
from reflexive.research import sources
from reflexive.research.laws import NAMES, PLACE
from reflexive.research.pooled import usual_size
from reflexive.research.steps import Step, Workers
from reflexive.research.worlds import PRICE, Library, density, fit, hour, part_of
from reflexive.store import plain

_PAGE = Path(__file__).parents[1] / "ui" / "recorded"
FROZEN, RESULTS = _PAGE / "frozen.json", _PAGE / "forward.json"
PART, FIRST = "from 2027-01", "2027-01-02"  # a day is left for the file to become public
REHEARSAL = "2026-12"  # the month before: nothing was chosen with it, but it was over when the file was made
BEFORE = [f"{year}-{month}" for year in (2024, 2025, 2026) for month in ("01", "05", "09")]
NOTHING, HOUSE, WIDE = "no law", "house model", "wide regression"
READINGS = (*NAMES, *sources.NAMES)


def _levels(library: Library, number: int, seed: int, part: str) -> tuple[str, dict[str, float]]:
    """What the past says about one coin before anybody has named a law."""
    world, _ = library.draw(part, number, seed)
    tables = {HOUSE: (library.house, world.table), WIDE: (library.wide, library.everything(world))}
    usual = {who: float(usual_size(world, 0, strengths @ table[:, 0].astype(float), slice(0, world.past))) for who, (strengths, table) in tables.items()}
    return world.coins[0], {NOTHING: float(fit(world, [])[-1])} | usual


def _strengths(library: Library, number: int, seed: int, part: str, known: tuple[int, ...], house: bool) -> dict[str, float]:
    """What the laws that somebody has named say about one coin: a strength for each, and the usual size of its moves."""
    w = fit(library.draw(part, number, seed)[0], list(known)).tolist()
    return {**{NAMES[k]: x for k, x in zip(known, w, strict=False)}, NOTHING: w[-1]}


def forecast(workers: Workers, library: Library, part: str, ways: dict[str, Callable[[Sequence[Step]], np.ndarray]] | None = None) -> dict[str, dict]:
    """For every coin what each of them says. `ways` name the next law for a list of steps, one after the other until it is none."""
    count = len(library.alone(part))
    coins = dict(workers.all(_levels, [(i, 0, part) for i in range(count)]))
    for who, choose in (ways or {}).items():
        for row, says in zip(coins.values(), workers.programmes(choose, count, 0, part, then=_strengths)[1], strict=True):
            row[who] = says
    return coins


def _inside(hours: np.ndarray, month: str) -> np.ndarray:
    first = np.datetime64(month, "M")
    return (hours >= hour(f"{first}-01")) & (hours < hour(f"{first + np.timedelta64(1, 'M')}-01"))


def _score(library: Library, name: str, says: dict, part: str, months: list[str], first: str, house: np.ndarray, wide: np.ndarray) -> dict[str, list]:
    """For one coin: the sum of what each forecast explains, and the hours, for every week of every month."""
    where = part_of(part)
    world = library.world(part, (name,), hour(where.last) - where.future - where.past)
    hours = world.start + 1 + np.arange(world.move.shape[1])  # the one that is forecast
    counts, tables = world.traded[0] & (hours >= hour(first)), {HOUSE: (house, world.table), WIDE: (wide, library.everything(world))}
    weeks = [[counts & _inside(hours, month) & ((hours - hour(f"{month}-01")) // 168 == week) for week in range(5)] for month in months]
    nothing, out = density(world.move[0], says[NOTHING]), {}
    for who, mine in says.items():
        if who in tables:
            strengths, table = tables[who]
            gain = density(world.move[0], strengths @ table[:, 0].astype(float) + mine) - nothing
        elif who != NOTHING:
            laws = [law for law in mine if law != NOTHING]
            width = sum((mine[law] * world.table[PLACE[law], 0].astype(float) for law in laws), np.full(len(hours), mine[NOTHING]))
            gain = density(world.move[0], width) - nothing - PRICE * len(laws) / 1000
        else:
            continue
        out[who] = [[(float(gain[some].sum()), int(some.sum())) for some in month] for month in weeks]
    return out


def judge(workers: Workers, coins: dict[str, dict], part: str, months: list[str], first: str, house: np.ndarray, wide: np.ndarray) -> dict[str, dict]:
    """What every forecast explained in every month, in nats per 1,000 hours. Every hour of every coin counts alike, and a law that
    was named costs its price, as in the exam. The error is one over the four or five weeks of a month, so it is a rough one."""
    rows, out = workers.all(_score, [(name, says, part, months, first, house, wide) for name, says in coins.items()]), {}
    per = lambda x: x[:, 0][x[:, 1] > 0] / x[:, 1][x[:, 1] > 0] * 1000  # noqa: E731
    for m, month in enumerate(months):
        table = {who: np.array([row[who][m] for row in rows]) for who in rows[0]}  # [coins, weeks, 2]
        hours = next(iter(table.values()))[..., 1].sum(axis=1)
        if hours.sum():
            out[month] = {"coins": int((hours > 0).sum()), "hours": int(hours.sum()), "who": {
                who: {"explains": x[..., 0].sum() / hours.sum() * 1000, "error": per(x.sum(axis=0)).std(ddof=1) / len(per(x.sum(axis=0))) ** 0.5,
                      "helps": float((per(x.sum(axis=1)) > 0).mean())} for who, x in table.items()}}
    return out


def _four(month: str) -> list[str]:
    return [str(np.datetime64(month, "M") + np.timedelta64(k, "M")) for k in range(4)]


def history(workers: Workers, library: Library, end: str) -> dict[str, dict]:
    """The two regressions month by month since 2024, up to the month before `end`."""
    out = {}
    for start in BEFORE:
        months = [month for month in _four(start) if month < end]
        out |= judge(workers, forecast(workers, library, f"from {start}"), f"from {start}", months, f"{start}-01", library.house, library.wide)
    return out


def _books(months: Sequence[str], chosen: list[tuple[str, int]] | None = None) -> tuple[list[tuple[str, int]], dict[str, dict]]:
    """What the five books earned in every month, in percent of the money on one side, next to bitcoin and to all books together. The
    first month of the forecasts begins with the close of the day before the first one that counts."""
    d = books.load(months)
    every = books.every(d)
    chosen = chosen or books.best(d, every)
    bitcoin = np.nan_to_num(np.expm1(np.diff(np.log(d.close[d.names.index("BTCUSDT")]), append=np.nan)))
    lines = {"five books": np.mean([every[key] for key in chosen], axis=0), "all 60 books": np.mean(list(every.values()), axis=0), "bitcoin": bitcoin}
    calendar = [str(m) for m in np.arange(np.datetime64("2024-01"), np.datetime64(int(d.date[-1]), "D").astype("datetime64[M]") + np.timedelta64(1, "M"))]
    days = {m: books.days_of(d, m) & ((m < FIRST[:7]) | (d.date >= books.day(FIRST) - 1)) for m in calendar if books.days_of(d, m).sum() >= 28}
    return chosen, {m: {name: float(x[some].sum() * 100) for name, x in lines.items()} for m, some in days.items()}


def freeze(ways: dict[str, Callable[[Sequence[Step]], np.ndarray]], models: dict[str, Path]) -> None:
    """Writes the file, and tells what the same forecasts would have been worth in the months before."""
    if FROZEN.exists():
        raise ValueError(f"{FROZEN} is there already. It is not to be changed")
    library = Library(months=(REHEARSAL,))
    with Workers(3, (REHEARSAL,)) as workers:
        rehearsal = forecast(workers, library, f"from {REHEARSAL}", ways)
        before = history(workers, library, REHEARSAL) | {
            month: row | {"rehearsal": True} for month, row in
            judge(workers, rehearsal, f"from {REHEARSAL}", [REHEARSAL], f"{REHEARSAL}-01", library.house, library.wide).items()}
        coins = forecast(workers, library, PART, ways)
    chosen, earned = _books([REHEARSAL])
    frozen = {
        "counts from": f"{FIRST}T00:00Z", "past": ["2026-09-01T07:00Z", "2026-12-31T23:59Z"],
        "models": {name: {"weights": hashlib.sha256((folder / "adapters.safetensors").read_bytes()).hexdigest()} for name, folder in models.items()},
        "books": {"signal and days held": chosen, "costs": books.COST}, HOUSE: dict(zip(NAMES, library.house, strict=True)), WIDE: dict(zip(READINGS, library.wide, strict=True)), "coins": coins,
    }
    FROZEN.write_text(json.dumps(plain(frozen, 5), separators=(",", ":")).replace('},"', '},\n"') + "\n")  # a line for every coin
    _keep({"first": FIRST, "coins": len(coins), "regressions": before, "books": earned})
    print(f"{FROZEN}: {len(coins)} coins, {FROZEN.stat().st_size / 1e3:.0f} KB")


def _keep(results: dict) -> None:
    RESULTS.write_text(json.dumps(plain(results), separators=(",", ":")) + "\n")


def add(months: list[str]) -> dict:
    """Judges the frozen forecasts on months that are over, and keeps what came out next to the months before."""
    if wrong := sorted(set(months) - set(_four(FIRST[:7]))):
        raise ValueError(f"The forecasts are for {FIRST[:7]} and the three months after it, not for {', '.join(wrong)}")
    frozen, results = json.loads(FROZEN.read_text()), json.loads(RESULTS.read_text())
    stored = [REHEARSAL, *sorted({month for month in results["regressions"] if month > REHEARSAL} | set(months))]
    house, wide = (np.array([frozen[who][name] for name in names]) for who, names in ((HOUSE, NAMES), (WIDE, READINGS)))
    with Workers(3, tuple(stored)) as workers:
        results["regressions"] |= judge(workers, frozen["coins"], PART, stored[1:], FIRST, house, wide)
    results["books"] = _books(stored, [(name, hold) for name, hold in frozen["books"]["signal and days held"]])[1]
    _keep(results)
    return results


def say(results: dict) -> None:
    for month, row in results["regressions"].items():
        cells = ", ".join(f"{who} {x['explains']:.1f} ± {x['error']:.1f}" for who, x in row["who"].items())
        print(f"{month}, {row['coins']} coins: {cells}; five books {results['books'].get(month, {}).get('five books', float('nan')):+.1f}%")


if __name__ == "__main__":
    say(add(sys.argv[1:]) if sys.argv[1:] else json.loads(RESULTS.read_text()))
