"""The experiment store: every run, event, look at the held-out set, and checkpoint, in one SQLite file.

It is also a referee. The promotion gate asks it how often a held-out set has been used, so nobody
(human or agent) can try a hundred ideas and report only the best one.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

_SCHEMA = """
pragma journal_mode = wal;
pragma synchronous = normal;
create table if not exists runs (
    id integer primary key, name text, config text, digest text, status text, started real, ended real, pid integer
);
create table if not exists events (
    run integer, seq integer, at real, type text, payload text, primary key (run, seq)
);
create table if not exists looks (
    run integer, held_out text, step integer, score real, sharpe real, at real
);
create table if not exists checkpoints (
    run integer, generation integer, step integer, path text, score real, parent integer, at real
);
create index if not exists looks_by_set on looks (held_out);
"""

Listener = Callable[[dict], None]


def plain(value: Any, digits: int = 4) -> Any:
    """Numbers short enough to stream and store."""
    if isinstance(value, dict):
        return {key: plain(v, digits) for key, v in value.items()}
    if isinstance(value, np.ndarray):
        return plain(value.tolist(), digits)
    if isinstance(value, list | tuple):
        return [plain(v, digits) for v in value]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return round(float(value), digits) if np.isfinite(value) else None
    return value


class Store:
    def __init__(self, path: Path | str = "runs/reflexive.db"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.executescript(_SCHEMA)
        self._listeners: list[Listener] = []

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    def start_run(self, name: str, config: dict, digest: str) -> int:
        with self._lock, self._db:
            row = self._db.execute(
                "insert into runs (name, config, digest, status, started, pid) values (?, ?, ?, 'running', ?, ?)",
                (name, json.dumps(config), digest, time.time(), os.getpid()),
            )
        return row.lastrowid

    def end_run(self, run: int, status: str) -> None:
        with self._lock, self._db:
            self._db.execute("update runs set status = ?, ended = ? where id = ?", (status, time.time(), run))

    def emit(self, run: int, type_: str, payload: dict, keep: bool = True) -> None:
        """`keep=False` streams to listeners only, for text that is still being written."""
        event = {"run": run, "at": time.time(), "type": type_, **plain(payload)}
        if keep:
            with self._lock, self._db:
                last = self._db.execute("select max(seq) from events where run = ?", (run,)).fetchone()[0]
                event["seq"] = (last or 0) + 1
                self._db.execute(
                    "insert into events values (?, ?, ?, ?, ?)",
                    (run, event["seq"], event["at"], type_, json.dumps(event)),
                )
        for listener in list(self._listeners):
            listener(event)

    def look(self, run: int, held_out: list[str], step: int, score: float, sharpe: float) -> int:
        """Record one use of a held-out set and return how many different results it has given so far.
        A set is named by its parts, for example its days, and the part that was used most often counts.
        An exact repeat of an earlier run teaches nothing new, so it does not count again."""
        now = time.time()
        with self._lock, self._db:
            self._db.executemany(
                "insert into looks values (?, ?, ?, ?, ?, ?)",
                [(run, part, step, score, sharpe, now) for part in held_out],
            )
            count = "select count(distinct score) from looks where held_out = ?"
            return max(self._db.execute(count, (part,)).fetchone()[0] for part in held_out)

    def checkpoint(self, run: int, generation: int, step: int, path: Path, score: float) -> None:
        parent = generation - 1 if generation > 1 else None
        with self._lock, self._db:
            self._db.execute(
                "insert into checkpoints values (?, ?, ?, ?, ?, ?, ?)",
                (run, generation, step, str(path), score, parent, time.time()),
            )

    def runs(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "select id, name, digest, status, started, ended, config, pid,"
                " (select count(*) from events where run = runs.id) from runs order by id desc"
            ).fetchall()
        keys = ("id", "name", "digest", "status", "started", "ended", "config", "pid", "events")
        runs = [dict(zip(keys, row, strict=True)) for row in rows]
        for run in runs:
            run["config"] = json.loads(run["config"])
            if run["status"] == "running" and not _alive(run["pid"]):
                run["status"] = "interrupted"  # its process was killed, or the computer restarted
        return runs

    def status(self, run: int) -> str | None:
        with self._lock:
            row = self._db.execute("select status from runs where id = ?", (run,)).fetchone()
        return row and row[0]

    def events(self, run: int, after: int = 0) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "select payload from events where run = ? and seq > ? order by seq", (run, after)
            ).fetchall()
        return [json.loads(row[0]) for row in rows]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True
