"""Runs the pipeline in a process of its own, one run at a time.

A crash inside the GPU driver ends the process it happens in. Kept apart, it cannot take the page
down with it, and when a run ends, all of its memory is free again.
"""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import threading
from pathlib import Path

from reflexive.store import Store


class Busy(RuntimeError):
    pass


class Runner:
    def __init__(self, store: Store, folder: Path):
        self.store, self.folder = store, folder
        self.run: int | None = None
        self._process: subprocess.Popen | None = None
        self._listener: threading.Thread | None = None
        # The newest words of every answer that is being written: {(task, sample): (version, event)}.
        self._texts: dict[tuple[int, int], tuple[int, dict]] = {}
        self._version = 0
        self._step = -1

    @property
    def active(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self, config: Path) -> int:
        if self.active:
            raise Busy("A run is already going. Stop it, or let it finish.")
        log = self.folder / "last-run.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", "-m", "reflexive", "run", str(config), "--folder", str(self.folder), "--stream"]
        with log.open("w") as errors:
            self._process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, text=True)
        first = self._process.stdout.readline()
        if not first:
            self._process.wait()
            raise RuntimeError(_last_line(log) or f"The run did not start (exit code {self._process.returncode}).")
        self.run = json.loads(first)["run"]
        self._texts.clear()
        self._listener = threading.Thread(target=self._listen, args=(self._process, self.run, log), daemon=True)
        self._listener.start()
        return self.run

    def stop(self) -> None:
        """Asks the run to end after its current step; results and checkpoints are kept."""
        if self.active:
            self._process.send_signal(signal.SIGTERM)

    def close(self, patience: float = 20) -> None:
        self.stop()
        if self._listener is not None:
            self._listener.join(patience)
        if self.active:
            self._process.kill()

    def texts(self, run: int, after: int) -> tuple[int, list[dict]]:
        """What changed since version `after`, and the version to ask with next time."""
        if run != self.run:
            return after, []
        fresh = [event for version, event in list(self._texts.values()) if version > after]
        return self._version, fresh

    def _listen(self, process: subprocess.Popen, run: int, log: Path) -> None:
        for line in process.stdout:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # some library printed something
            if event["step"] != self._step:
                self._step = event["step"]
                self._texts = {}
            self._version += 1
            self._texts[event["task"], event["sample"]] = (self._version, event)
        code = process.wait()
        if self.store.status(run) == "running":  # it could not say goodbye
            reason = _last_line(log) or f"exit code {code}"
            self.store.emit(run, "failed", {"error": f"The training process ended unexpectedly: {reason}"})
            self.store.end_run(run, "failed")


def _last_line(log: Path) -> str:
    lines = [line.strip() for line in log.read_text(errors="replace").splitlines() if line.strip()]
    return lines[-1] if lines else ""
