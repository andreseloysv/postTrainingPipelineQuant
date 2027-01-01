"""Every perpetual future that Binance has listed against USDT, hour by hour, from its public archive. No account, no key.

`real.py` holds five coins that are known to have survived. Here are all of them, also the ones that were removed since: whoever
studies only what is still traded studies the winners. In 2026 the exchange began to list shares, metals, energy and funds in the
same way. They are markets of another kind and go into a folder of their own. Downloads once, one file per market, then works
offline.
"""

from __future__ import annotations

import http.client
import io
import re
import threading
import time
import zipfile
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree

import numpy as np

COINS, SHARES = Path("data/archive"), Path("data/others")
_OTHER_KIND = ("XAU XAG XPD XPT TSLA AMZN COIN CRCL HOOD INTC MSTR PLTR COPPER EWJ EWY GOOGL META NVDA PAYP AAPL AVGO BABA BZ CL MSFT MU "
               "NATGAS QQQ SNDK SPY TSM").split()  # all with eight months or more in November 2026
_LISTING = ("s3-ap-northeast-1.amazonaws.com", "/data.binance.vision?delimiter=/&prefix=")
_FILES = "data.binance.vision"
_PREFIX = "data/futures/um/monthly/klines/"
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


def contents(pool: ThreadPoolExecutor) -> dict[str, list[tuple[str, int]]]:
    """The monthly files of every coin. Names with other than plain letters and digits are jokes and left out."""
    names = [folder.split("/")[-2] for folder in _list(_PREFIX)[1]]
    names = [name for name in names if re.fullmatch(r"[A-Z0-9]+USDT", name)]
    found = pool.map(lambda name: sorted(file for file in _list(f"{_PREFIX}{name}/1h/")[0] if file[0].endswith(".zip")), names)
    return {name: files for name, files in zip(names, found, strict=True) if files}


def read_bars(body: bytes) -> np.ndarray:
    """Hours since 1970 and the columns of one monthly file."""
    with zipfile.ZipFile(io.BytesIO(body)) as packed:  # read in memory, nothing is unpacked to the disk
        text = packed.read(packed.namelist()[0]).decode()
    rows = [line.split(",") for line in text.splitlines() if line[:1].isdigit()]
    bars = np.array([[row[0], *(row[i] for i in _PLACES)] for row in rows], dtype=float)
    if len(bars):
        bars[:, 0] //= np.where(bars[:, 0] > 1e14, 3_600_000_000, 3_600_000)  # some files count microseconds
    return bars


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
    """The markets in `only`, or every coin with at least this many monthly files. Goes on where it was stopped; the running month is not in the archive."""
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


if __name__ == "__main__":
    download(COINS, 16)
    download(SHARES, only=[f"{name}USDT" for name in _OTHER_KIND])
    print(f"{len(stored(COINS))} coins and {len(stored(SHARES))} other markets, {date.today()}")
