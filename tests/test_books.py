"""Coins against each other, and the months that are added to the archive later. From invented prices, without a network."""

import io
import json
import zipfile
from dataclasses import replace

import numpy as np
import pytest

from reflexive.market import archive, books
from reflexive.market.archive import Coin


@pytest.fixture(scope="module")
def days():
    rng, shape = np.random.default_rng(0), (40, 400)
    close = 10 * np.exp(np.cumsum(rng.normal(0, 0.03, shape), axis=1))
    close[3, 200:] = np.nan  # removed
    turnover = np.where(np.isnan(close), np.nan, np.exp(rng.normal(17, 0.5, shape)))
    return books.Days([f"C{k}USDT" for k in range(40)], books.day("2023-01-01"), close, close * 1.02, turnover, turnover * rng.uniform(0.4, 0.6, shape), np.zeros(shape))


def test_who_knows_tomorrow_earns_and_who_knows_nothing_pays_the_costs(days):
    can = books.tradable(days)
    tomorrow = np.nan_to_num(np.diff(np.log(days.close), axis=1, append=np.nan))
    knows, nothing = (books.net(days, books.book(signal, can), 1)[books.AGE : -1] for signal in (tomorrow, np.random.default_rng(1).normal(size=can.shape)))
    assert knows.mean() > 0.08
    assert nothing.mean() == pytest.approx(-books.COST * 3.6, abs=0.003)  # nine tenths of both sides are new every day
    assert np.isfinite(knows).all()


def test_no_signal_reads_the_future(days):
    now = 300
    later = replace(days, **{c: np.concatenate([x[:, :now], x[:, now:][:, ::-1] * 1.7], axis=1) for c in ("close", "high", "turnover", "bought") for x in [getattr(days, c)]})
    np.testing.assert_array_equal(books.tradable(days)[:, :now], books.tradable(later)[:, :now])
    for (name, before), after in zip(books.signals(days).items(), books.signals(later).values(), strict=True):
        np.testing.assert_allclose(before[:, :now], after[:, :now], rtol=1e-9, err_msg=name)


def test_a_coin_is_bought_when_it_is_old_enough_and_closed_when_it_is_removed(days):
    can = books.tradable(days)
    assert not can[:, : books.AGE].any() and can[0, books.AGE] and not can[3, 200:].any()
    weight = np.zeros(can.shape)
    weight[3, 190:200] = 1
    gross, traded, paid = books.earn(days, weight, 5)
    assert np.all(gross[200:] == 0) and traded[200] > 0 and traded[201:].sum() == paid.sum() == 0


def test_the_days_of_a_month_begin_with_the_close_before_it(days):
    some = days.date[books.days_of(days, "2023-02")]
    assert len(some) == 28 and some[0] == books.day("2023-01-31") and some[-1] == books.day("2023-02-27")


def test_the_archive_ends_in_the_same_month_for_everybody(monkeypatch):
    names = [f"data/A/1h/AUSDT-1h-{month}.zip{more}" for month in ("2026-12", "2026-11", "2024-02") for more in ("", ".CHECKSUM")]
    monkeypatch.setattr(archive, "_list", lambda prefix: ([(name, 5) for name in names], []))
    assert [name[-11:] for name, _ in archive._monthly("data/A/1h/")] == ["2024-02.zip", "2026-11.zip"]


def test_shares_are_known_where_the_exchange_does_not_answer(monkeypatch):
    def refused(host, path):
        raise ValueError(f"{host}{path} answers 451")

    monkeypatch.setattr(archive, "_get", refused)
    kind = archive.kinds()
    assert kind["TSLAUSDT"] == kind["ANTUSDT"] == "EQUITY" and kind["XAUUSDT"] == "COMMODITY" and "BTCUSDT" not in kind
    monkeypatch.setattr(archive, "_get", lambda host, path: json.dumps({"symbols": [{"symbol": "BTCUSDT", "underlyingType": "COIN"}]}).encode())
    assert archive.kinds() == kind | {"BTCUSDT": "COIN"}


def test_later_months_are_added_once_and_only_when_they_are_over(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = int(np.datetime64("2026-11-01", "h").astype(int))
    flat = lambda name, hours: Coin(name, first, *(np.full(hours, x) for x in (2.0, 2.1, 1.9)), *(np.full(hours, x, np.float32) for x in (50, 5, 30)))  # noqa: E731
    for folder, name in ((archive.COINS, "OLDUSDT"), (archive.COINS, "NOWASHAREUSDT"), (archive.YOUNG, "NEWUSDT")):
        folder.mkdir(parents=True, exist_ok=True)
        archive.save(flat(name, 30 * 24), folder)
    archive.FUNDING.mkdir(parents=True)
    settled = np.arange(first, first + 30 * 24 + 48, 8)  # two days of December are in there already
    np.savez(archive.FUNDING / "OLDUSDT.npz", hour=settled, rate=np.full(len(settled), 1e-4))

    def packed(rows):
        file = io.BytesIO()
        with zipfile.ZipFile(file, "w") as z:
            z.writestr("A.csv", "header\n" + "\n".join(rows))
        return file.getvalue()

    there, asked = {"days": 31}, []

    def get(host, path):
        asked.append(path)
        if "exchangeInfo" in path:
            return json.dumps({"symbols": [{"symbol": "OLDUSDT", "underlyingType": "COIN"}, {"symbol": "NOWASHAREUSDT", "underlyingType": "EQUITY"}]}).encode()
        if "fundingRate" in path and "OLD" in path:
            return packed([f"{h * 3_600_000},8,0.0002" for h in range(first + 720, first + 720 + 31 * 24, 8)])
        if "/daily/" in path and "NEW" not in path and int(path[-6:-4]) <= there["days"]:
            start = int(np.datetime64(path[-14:-4], "h").astype(int))
            return packed([f"{h * 3_600_000},1,3.1,2.9,3,10,0,20,7,5,10,0" for h in range(start, start + 24)])
        raise ValueError("there is no such file")

    monkeypatch.setattr(archive, "_get", get)
    there["days"] = 12
    with pytest.raises(ValueError, match="not over"):
        archive.download_month("2026-12")
    old = archive.load("OLDUSDT", archive.COINS)
    with pytest.raises(ValueError, match="not stored"):
        archive.grown(old, ["2026-12"])
    there["days"] = 31
    archive.download_month("2026-12")
    grown, (hour, rate) = archive.grown(old, ["2026-12"]), archive.rates("OLDUSDT", ["2026-12"])
    assert len(grown.close) == 61 * 24 and grown.close[719:721].tolist() == [2, 3] and grown.turnover[-1] == 20
    assert np.all(np.diff(hour) == 8) and rate[90] == 1e-4 and rate[-1] == 2e-4  # nothing counts twice
    assert not any("NOWASHARE" in path for path in asked)  # its name belongs to another market now
    assert len(archive.grown(archive.load("NEWUSDT", archive.YOUNG), ["2026-12"]).close) == 720
    # Books over the same files: what is settled at midnight is paid by who held the coin through the day before
    d = books.load(["2026-12"])
    assert d.names == ["NEWUSDT", "NOWASHAREUSDT", "OLDUSDT"] and d.close.shape[1] == books.day("2027-01-01") - books.day(books.FIRST)
    held = books.day("2026-11-10") - books.day(books.FIRST)
    assert d.funding[2, held] == pytest.approx(3e-4) and d.close[2, held] == 2 and d.turnover[2, held] == 50 * 24
    asked.clear()
    archive.download_month("2026-12")
    assert not asked
