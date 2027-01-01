"""What the wide regression reads besides the laws: the hour of the week in New York, what longs pay to shorts, the days of the two
news that the whole market waits for, and a memory that fades.

None of this is a law that a researcher can name. It says the same about all coins, so one regression for all of them is the place
for it, see pooled.py. Everything is known before the hour that it speaks of. A funding rate counts from one hour after it was
settled, and the days of the Fed and of the inflation numbers are announced long before.
"""

from __future__ import annotations

from datetime import UTC, datetime
from functools import cache
from zoneinfo import ZoneInfo

import numpy as np

from reflexive.market.archive import Coin
from reflexive.research.laws import MONTH, Crowd, Series, mean, usual

NEW_YORK = ZoneInfo("America/New_York")
USUAL_RATE = 1e-4  # per eight hours; what the exchange asks for when both sides are even

# Checked on January 1, 2027. Days of 2027 are announced and may still be moved. There were no inflation numbers in November 2025.
# federalreserve.gov/monetarypolicy/fomccalendars.htm and federalreserve.gov/newsevents/pressreleases/monetary20261112a.htm
_FED = """
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09
2027-01-27 2027-03-17 2027-04-28 2027-06-09 2027-07-28 2027-09-15 2027-11-17
"""
# bls.gov/bls/news-release/cpi.htm and bls.gov/schedule/news_release/cpi.htm
_INFLATION = """
2021-01-13 2021-02-10 2021-03-10 2021-04-13 2021-05-12 2021-06-10 2021-07-13 2021-08-11 2021-09-14 2021-10-13 2021-11-10 2021-12-10
2022-01-12 2022-02-10 2022-03-10 2022-04-12 2022-05-11 2022-06-10 2022-07-13 2022-08-10 2022-09-13 2022-10-13 2022-11-10 2022-12-13
2023-01-12 2023-02-14 2023-03-14 2023-04-12 2023-05-10 2023-06-13 2023-07-12 2023-08-10 2023-09-13 2023-10-12 2023-11-14 2023-12-12
2024-01-11 2024-02-13 2024-03-12 2024-04-10 2024-05-15 2024-06-12 2024-07-11 2024-08-14 2024-09-11 2024-10-10 2024-11-13 2024-12-11
2025-01-15 2025-02-12 2025-03-12 2025-04-10 2025-05-13 2025-06-11 2025-07-15 2025-08-12 2025-09-11 2025-10-24 2025-12-18
2026-01-13 2026-02-13 2026-03-11 2026-04-10 2026-05-12 2026-06-10 2026-07-14 2026-08-12 2026-09-11 2026-10-14 2026-11-10 2026-12-10
2027-01-13 2027-02-11 2027-03-10 2027-04-13 2027-05-12 2027-06-10 2027-07-14 2027-08-11 2027-09-14 2027-10-14 2027-11-10 2027-12-10
"""


def _hours(days: str, clock: str) -> np.ndarray:
    """The hours since 1970 in which the news comes out."""
    at = (datetime.fromisoformat(f"{day}T{clock}").replace(tzinfo=NEW_YORK) for day in days.split())
    return np.array([int(t.timestamp()) // 3600 for t in at])


NEWS = {"decision of the Fed": _hours(_FED, "14:00"), "US inflation": _hours(_INFLATION, "08:30")}
_FADES = (1, 2, 4, 8, 16, 32, 64)
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
KINDS = {
    "hours of the week": tuple(f"{day}, {hour:02d}:00 in New York" for day in WEEKDAYS for hour in range(24)),
    "funding": (
        *(f"{whose} funding, {span}, {use}" for whose, spans in (("its", ("day", "three days", "week", "rise")), ("all coins'", ("day", "week")))
          for span in spans for use in ("plain", "either way")),
        "size of its funding", "its funding with its sign", "its funding against that of all coins",
    ),
    "news": tuple(f"{what}, {when}" for what in NEWS for when in ("its hour", "three hours after", "day before")),
    "memory": (
        *(f"its moves, fading in {hours} h" for hours in _FADES), "its falls, fading in 8 h", "its rises, fading in 8 h",
        "size of its last move", "its last move", "height of its last bar", "hours since a move of three usual ones", "hours since a move of five",
        "its usual size of moves", "this month against three", "money that is traded in a day", "its age",
        "size of bitcoin's last move", "bitcoin's moves, fading in 4 h", "size of all last moves", "last move of all coins",
        "its turnover in the last hour", "eager buyers in the last hour",
    ),
}
NAMES = tuple(name for names in KINDS.values() for name in names)


def part(kind: str) -> slice:
    """Where the readings of a kind stand."""
    first = NAMES.index(KINDS[kind][0])
    return slice(first, first + len(KINDS[kind]))


@cache
def _calendar() -> tuple[int, np.ndarray]:
    """The hour of the week in New York for every hour of many years. Their clocks change twice a year, and the market follows."""
    first, last = (int(datetime(year, 1, 1, tzinfo=UTC).timestamp()) // 3600 for year in (2019, 2031))
    local = (datetime.fromtimestamp(hour * 3600, NEW_YORK) for hour in range(first, last))
    return first, np.array([t.weekday() * 24 + t.hour for t in local])


def week(hours: np.ndarray) -> np.ndarray:
    """[168, hours]: one where it is that hour of the week."""
    first, calendar = _calendar()
    return (calendar[hours - first] == np.arange(168)[:, None]).astype(np.float32)


def news(hours: np.ndarray) -> np.ndarray:
    """[6, hours]: whether the news comes out in this hour, has come out in the last three, or will within a day."""
    spans = (np.array([0]), np.arange(1, 4), -np.arange(1, 25))
    return np.array([np.isin(hours, at[:, None] + span) for at in NEWS.values() for span in spans], np.float32)


def rate(settled: np.ndarray, rates: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """What longs pay to shorts, per eight hours, as it was known at the end of these hours. Not a number before the first one."""
    if not len(settled):
        return np.full(len(hours), np.nan)
    after = np.diff(settled, prepend=settled[0] - 8).clip(1, 8)  # some coins settle every four hours or every hour
    last = np.searchsorted(settled, hours, side="right") - 1
    return np.where(last >= 0, (rates * 8 / after)[last], np.nan)


def funding(own: np.ndarray, everybody: np.ndarray) -> np.ndarray:
    """[15, hours]: a coin's rate and the mean over all coins, hour by hour, in units of their own last month, and as they are."""
    own, rows = np.nan_to_num(own, nan=USUAL_RATE).clip(-0.03, 0.03), []
    for x in (*(mean(own, hours) for hours in (24, 72, 168)), mean(own, 8) - mean(own, 72), *(mean(everybody, hours) for hours in (24, 168))):
        rows += [usual(x), usual(np.abs(usual(x)))]
    size = lambda x: np.log1p(np.abs(x) / USUAL_RATE)  # noqa: E731
    return np.array([*rows, size(own) - 0.7, np.sign(own) * size(own), size(own - everybody) - 0.5], np.float32)


def fading(x: np.ndarray, half: float) -> np.ndarray:
    """A mean that forgets: what lies `half` hours back counts half. The first values lean on fewer hours than they should."""
    weight = 0.5 ** (np.arange(10 * half + 1) / half)
    return np.convolve(x, weight)[: len(x)] / np.cumsum(weight)[np.minimum(np.arange(len(x)), len(weight) - 1)]


def _since(happened: np.ndarray) -> np.ndarray:
    """How long ago it was, up to three months."""
    at = np.arange(len(happened))
    last = np.maximum.accumulate(np.where(happened, at, -3 * MONTH))
    return np.log1p(np.minimum(at - last, 3 * MONTH)) / 2.5 - 1.2


def memory(coin: Coin, one: Series, crowd: Crowd, listed: int) -> np.ndarray:
    """[24, hours]: what no law reads, as a law is a mean over a fixed span that forgets all hours at once. `listed` is the hour
    of its first bar: here `coin` and `one` may be a later piece of it."""
    move, size = one.move.astype(float), lambda x: np.log(x + 0.1)  # noqa: E731
    at = one.first_hour - crowd.first_hour
    of = lambda x: x[at : at + len(move)].astype(float)  # noqa: E731
    season, money = np.sqrt(mean(one.raw**2, 3 * MONTH)) + 1e-9, mean(coin.turnover.astype(float), MONTH) * 24
    bitcoin = np.exp(of(crowd.bitcoin)) - 0.1
    return np.array([
        *(size(fading(np.abs(move), hours)) for hours in _FADES), *(size(fading(np.maximum(side, 0), 8)) + 0.7 for side in (-move, move)),
        one.size, move / 2, one.height, _since(np.abs(move) > 3), _since(np.abs(move) > 5),
        np.log(one.risk) + 4.6, 3 * np.log(one.risk / season), 1.5 * np.log10(money + 1) - 11.25, 1.5 * np.log10(one.first_hour - listed + np.arange(len(move)) + 1.0) - 6,
        of(crowd.bitcoin), size(fading(bitcoin, 4)), of(crowd.size) + 1, of(crowd.move) * 2, one.turnover, one.eager * 6,
    ], np.float32).clip(-3, 3)
