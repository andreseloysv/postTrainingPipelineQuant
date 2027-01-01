"""Every perpetual future that Binance has listed against USDT, hour by hour, from its public archive. No account, no key.

`real.py` holds five coins that are known to have survived. Here are all of them, also the ones that were removed since: whoever
studies only what is still traded studies the winners. In 2026 the exchange began to list shares, metals, energy and funds in the
same way. They are markets of another kind and go into a folder of their own. So do the coins that are too young for research, or
did not live that long. Downloads once, one file per market, then works offline.

The archive of the exchange grows every month. This one ends in November 2026, so that whoever downloads it gets the same numbers.
Later months are added one by one, each in its own folder, for whoever asks for them.
"""

from __future__ import annotations

import http.client
import io
import json
import re
import sys
import threading
import time
import zipfile
from calendar import monthrange
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree

import numpy as np

COINS, SHARES, YOUNG = Path("data/archive"), Path("data/others"), Path("data/young")
FUNDING, MONTHS = Path("data/funding"), Path("data/months")
LAST = "2026-11"  # the last month of the archive
KINDS = Path(__file__).with_name("kinds.json")
_OTHER_KIND = ("XAU XAG XPD XPT TSLA AMZN COIN CRCL HOOD INTC MSTR PLTR COPPER EWJ EWY GOOGL META NVDA PAYP AAPL AVGO BABA BZ CL MSFT MU "
               "NATGAS QQQ SNDK SPY TSM").split()  # all with eight months or more in November 2026
_LISTING = ("s3-ap-northeast-1.amazonaws.com", "/data.binance.vision?delimiter=/&prefix=")
_FILES = "data.binance.vision"
_EXCHANGE = ("fapi.binance.com", "/fapi/v1/exchangeInfo")
_PREFIX = "data/futures/um/monthly/klines/"
_DAYS = "data/futures/um/daily/klines/"
_FUNDING = "data/futures/um/monthly/fundingRate/"
_TAG = "{http://s3.amazonaws.com/doc/2006-03-01/}"
COLUMNS = ("close", "high", "low", "turnover", "trades", "bought")  # turnover and aggressive buying in USDT
_PLACES = (4, 2, 3, 7, 8, 10)  # where they stand in the files
_open = threading.local()


@dataclass(frozen=True)
class Coin:
    """Hours without a bar repeat the last price and have no turnover."""

    name: str
    first_hour: int  # hours since 1970, UTC
    close: np.ndarray
    high: np.ndarray
    low: np.ndarray
    turnover: np.ndarray
    trades: np.ndarray
    bought: np.ndarray


def _get(host: str, path: str) -> bytes:
    """One request over a connection that this thread keeps open."""
    for attempt in range(5):
        connection = getattr(_open, host, None) or http.client.HTTPSConnection(host, timeout=30)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            body = response.read()
            if response.status == 200:
                setattr(_open, host, connection)
                return body
            if response.status < 500 and response.status != 429:
                raise ValueError(f"{host}{path} answers {response.status}")
        except (OSError, http.client.HTTPException):
            pass
        connection.close()
        setattr(_open, host, None)
        time.sleep(2**attempt)
    raise OSError(f"{host} does not answer")


def _list(prefix: str) -> tuple[list[tuple[str, int]], list[str]]:
    """Files with their sizes, and folders."""
    files, folders, marker = [], [], ""
    while True:
        page = ElementTree.fromstring(_get(_LISTING[0], _LISTING[1] + quote(prefix, safe="/") + (f"&marker={quote(marker, safe='')}" if marker else "")))
        files += [(item.findtext(f"{_TAG}Key"), int(item.findtext(f"{_TAG}Size"))) for item in page.iter(f"{_TAG}Contents")]
        folders += [item.findtext(f"{_TAG}Prefix") for item in page.iter(f"{_TAG}CommonPrefixes")]
        if page.findtext(f"{_TAG}IsTruncated") != "true":
            return files, folders
        marker = page.findtext(f"{_TAG}NextMarker") or files[-1][0]


def _monthly(prefix: str) -> list[tuple[str, int]]:
    """The files of one market up to the last month of the archive, such as BTCUSDT-1h-2026-11.zip."""
    return sorted(file for file in _list(prefix)[0] if file[0].endswith(".zip") and file[0][-11:-4] <= LAST)


def contents(pool: ThreadPoolExecutor) -> dict[str, list[tuple[str, int]]]:
    """The monthly files of every coin. Names with other than plain letters and digits are jokes and left out."""
    names = [folder.split("/")[-2] for folder in _list(_PREFIX)[1]]
    names = [name for name in names if re.fullmatch(r"[A-Z0-9]+USDT", name)]
    found = pool.map(lambda name: _monthly(f"{_PREFIX}{name}/1h/"), names)
    return {name: files for name, files in zip(names, found, strict=True) if files}


def _rows(body: bytes) -> list[list[str]]:
    with zipfile.ZipFile(io.BytesIO(body)) as packed:  # read in memory, nothing is unpacked to the disk
        text = packed.read(packed.namelist()[0]).decode()
    return [line.split(",") for line in text.splitlines() if line[:1].isdigit()]


def read_bars(body: bytes) -> np.ndarray:
    """Hours since 1970 and the columns of one file."""
    bars = np.array([[row[0], *(row[i] for i in _PLACES)] for row in _rows(body)], dtype=float)
    if len(bars):
        bars[:, 0] //= np.where(bars[:, 0] > 1e14, 3_600_000_000, 3_600_000)  # some files count microseconds
    return bars


def read_rates(body: bytes) -> np.ndarray:
    """Hours since 1970 in which funding was settled, and the share of a position that longs paid to shorts then."""
    return np.array([(round(int(row[0]) / (3.6e9 if len(row[0]) > 14 else 3.6e6)), float(row[2])) for row in _rows(body)], dtype=float).reshape(-1, 2)


def on_a_grid(name: str, bars: np.ndarray) -> Coin:
    """The exchange goes on writing bars for most of the markets that it has removed, all at the last price. They are cut off."""
    bars = bars[bars[:, 0] <= bars[bars[:, 4] > 0, 0].max()]
    first = int(bars[:, 0].min())
    at = bars[:, 0].astype(int) - first
    grid = np.full((len(COLUMNS), at.max() + 1), np.nan)
    grid[:, at] = bars[:, 1:].T
    missing = np.isnan(grid[0]) | (grid[0] <= 0)
    known = np.maximum.accumulate(np.where(missing, 0, np.arange(grid.shape[1])))
    close = grid[0, known]
    high, low = (np.where(missing, close, grid[i]) for i in (1, 2))
    flows = (np.where(missing, 0, grid[i]).astype(np.float32) for i in (3, 4, 5))
    return Coin(name, first, close, high, low, *flows)


def save(coin: Coin, folder: Path) -> None:
    half = folder / f"{coin.name}.part.npz"
    np.savez_compressed(half, first_hour=coin.first_hour, **{column: getattr(coin, column) for column in COLUMNS})
    half.rename(folder / f"{coin.name}.npz")  # so that a stopped download leaves no broken file


def load(name: str, folder: Path) -> Coin:
    with np.load(folder / f"{name}.npz") as saved:
        return Coin(name, int(saved["first_hour"]), *(saved[column] for column in COLUMNS))


def stored(folder: Path) -> list[str]:
    return sorted(path.stem for path in folder.glob("*USDT.npz"))


def download(folder: Path, months: int = 0, only: Iterable[str] = (), say: Callable[[str], None] = print) -> None:
    """The markets in `only`, or every coin with at least this many monthly files. Goes on where it was stopped."""
    folder.mkdir(parents=True, exist_ok=True)
    began = time.time()
    with ThreadPoolExecutor(16) as pool:
        archive = contents(pool)
        wanted = {name: files for name, files in archive.items() if (name in only if only else len(files) >= months)}
        say(f"{len(archive)} coins in the archive, {len(wanted)} with {months} months or more: "
            f"{sum(map(len, wanted.values())):,} files, {sum(size for files in wanted.values() for _, size in files) / 1e6:,.0f} MB")
        have, done, size = set(stored(folder)), 0, 0
        for name, files in wanted.items():
            if name not in have:
                bodies = list(pool.map(lambda file: _get(_FILES, "/" + file[0]), files))
                save(on_a_grid(name, np.concatenate([read_bars(body) for body in bodies])), folder)
                size += sum(map(len, bodies))
            done += 1
            if done % 50 == 0 or done == len(wanted):
                say(f"{done} of {len(wanted)} coins, {size / 1e6:,.0f} MB in {time.time() - began:.0f} s")


def kinds() -> dict[str, str]:
    """What the markets that are no coins are futures on. The list of January 1, 2027 comes with this code, as the exchange does not
    answer in every country. Where it answers, what it lists today counts as well."""
    known = {name: kind for kind, names in json.loads(KINDS.read_text()).items() for name in names}
    try:
        page = json.loads(_get(*_EXCHANGE))
    except (OSError, ValueError):
        return known
    return known | {market["symbol"]: market["underlyingType"] for market in page["symbols"]}


def download_young(say: Callable[[str], None] = print) -> None:
    """All other coins. Who leaves them out knows which coins will last. What the exchange does not list any more was a coin."""
    with ThreadPoolExecutor(16) as pool:
        every = contents(pool)
    known, kind = {*stored(COINS), *stored(SHARES)}, kinds()
    download(YOUNG, only=[name for name in every if name not in known and kind.get(name, "COIN") == "COIN"], say=say)


def download_funding(say: Callable[[str], None] = print) -> None:
    """What the two sides of every future on a coin paid each other."""
    FUNDING.mkdir(parents=True, exist_ok=True)
    names = [name for folder in (COINS, YOUNG) for name in stored(folder) if not (FUNDING / f"{name}.npz").exists()]
    with ThreadPoolExecutor(16) as pool:
        lists = pool.map(lambda name: _monthly(f"{_FUNDING}{name}/"), names)
        for name, files in zip(names, lists, strict=True):
            paid = [read_rates(body) for body in pool.map(lambda file: _get(_FILES, f"/{file[0]}"), files)]
            paid = np.concatenate([np.zeros((0, 2)), *paid])
            half = FUNDING / f"{name}.part.npz"
            np.savez_compressed(half, hour=paid[:, 0].astype(int), rate=paid[:, 1])
            half.rename(FUNDING / f"{name}.npz")
    say(f"{len(names)} more coins with funding")


def download_month(month: str, say: Callable[[str], None] = print) -> None:
    """One later month of every coin that is stored, such as "2027-01". Call it when the month is over. Some names of coins that
    were removed belong to shares by now: these get no more months."""
    folder, began = MONTHS / month, time.time()
    if (folder / "complete").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    days = [f"{month}-{day:02d}" for day in range(1, monthrange(*map(int, month.split("-")))[1] + 1)]

    def files(name: str) -> tuple[list[bytes], list[bytes]]:
        """The file of a month appears some days after it, the files of its days on the next day."""
        whole = _maybe(f"/{_PREFIX}{name}/1h/{name}-1h-{month}.zip")
        bars = [whole] if whole else [body for day in days if (body := _maybe(f"/{_DAYS}{name}/1h/{name}-1h-{day}.zip"))]
        return bars, [body for body in [_maybe(f"/{_FUNDING}{name}/{name}-fundingRate-{month}.zip")] if body]

    kind = kinds()
    names, last = [name for source in (COINS, YOUNG) for name in stored(source) if kind.get(name, "COIN") in ("COIN", "INDEX")], 0
    with ThreadPoolExecutor(24) as pool:
        for name, (bars, paid) in zip(names, pool.map(files, names), strict=True):
            bars = np.concatenate([np.zeros((0, 1 + len(COLUMNS))), *map(read_bars, bars)])
            if (bars[:, 4] > 0).any():
                np.savez_compressed(folder / f"{name}.npz", bars=bars, rates=np.concatenate([np.zeros((0, 2)), *map(read_rates, paid)]))
                last = max(last, int(bars[:, 0].max()))
    over = np.datetime64(days[-1], "h").astype(int) + 23
    if last < over:
        raise ValueError(f"{month} is not over in the archive yet: its last hour there is {np.datetime64(last, 'h')}")
    (folder / "complete").touch()
    say(f"{month}: {len(list(folder.glob('*.npz')))} coins in {time.time() - began:.0f} s")


def _maybe(path: str) -> bytes | None:
    try:
        return _get(_FILES, path)
    except ValueError:  # there is no such file
        return None


def _later(name: str, months: Iterable[str], what: str) -> list[np.ndarray]:
    """What was downloaded month by month. A coin that was removed has no file."""
    for month in months:
        if not (MONTHS / month / "complete").exists():
            raise ValueError(f"{month} is not stored: python -m reflexive.market.archive {month} downloads it")
    files = [MONTHS / month / f"{name}.npz" for month in months]
    return [np.load(file)[what] for file in files if file.exists()]


def grown(coin: Coin, months: Iterable[str]) -> Coin:
    """The coin with later months at its end."""
    if not (more := _later(coin.name, months, "bars")):
        return coin
    old = np.column_stack([coin.first_hour + np.arange(len(coin.close)), *(getattr(coin, column) for column in COLUMNS)])
    return on_a_grid(coin.name, np.vstack([old, *more]))


def rates(name: str, months: Iterable[str] = ()) -> tuple[np.ndarray, np.ndarray]:
    """When funding was settled, in hours since 1970, and what longs paid to shorts. Nothing if nothing is stored."""
    file, later = FUNDING / f"{name}.npz", _later(name, months, "rates")
    if not file.exists():
        return np.zeros(0, int), np.zeros(0)
    with np.load(file) as saved:
        hour = np.concatenate([saved["hour"], *(paid[:, 0] for paid in later)]).astype(int)
        rate = np.concatenate([saved["rate"], *(paid[:, 1] for paid in later)])
    hour, once = np.unique(hour, return_index=True)  # nothing counts twice, even if a month is stored twice
    return hour, rate[once]


if __name__ == "__main__":
    if sys.argv[1:]:
        for wanted in sys.argv[1:]:
            download_month(wanted)
    else:
        download(COINS, 16)
        download(SHARES, only=[f"{name}USDT" for name in _OTHER_KIND])
        download_young()
        download_funding()
        print(f"{len(stored(COINS))} coins, {len(stored(YOUNG))} young ones and {len(stored(SHARES))} other markets, {date.today()}")
