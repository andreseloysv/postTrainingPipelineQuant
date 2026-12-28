"""Keeps a training run from taking the whole computer down.

On a Mac the GPU shares memory with everything else. When a job claims too much, macOS does not
fail the job, it swaps until the system stops responding and restarts. Swap lives on the disk, so a
full disk is just as dangerous. This guard refuses to start without headroom, and stops a run cleanly,
with its checkpoints kept, when headroom runs out.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

GB = 1024**3
_STOP_BELOW = 0.06  # share of memory still free
_TIGHT_BELOW = 0.2  # from here on, running out of swap as well is dangerous
_SWAP_LEFT_GB = 0.75
_DISK_TO_START_GB = 1.0  # swap grows by a gigabyte at a time
_DISK_TO_GO_ON_GB = 0.3
_WAIT_S, _TRIES = 5, 120


class LowMemory(RuntimeError):
    pass


@dataclass(frozen=True)
class Memory:
    total_gb: float
    free_share: float
    swap_total_gb: float
    swap_free_gb: float
    disk_free_gb: float

    @property
    def free_gb(self) -> float:
        return self.total_gb * self.free_share

    @property
    def cornered(self) -> bool:
        """Short of memory and nowhere left to put it. A full swap file alone is harmless: macOS keeps
        old pages there, and grows it on demand while the disk has room."""
        return self.free_share < _TIGHT_BELOW and self.swap_total_gb >= 8 and self.swap_free_gb < _SWAP_LEFT_GB

    def __str__(self) -> str:
        return (
            f"{self.free_gb:.1f} of {self.total_gb:.0f} GB free, {self.swap_free_gb:.1f} GB swap left "
            f"and {self.disk_free_gb:.1f} GB of disk to grow it"
        )


def _sysctl(name: str) -> str:
    return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True, timeout=5).stdout


def read() -> Memory | None:
    """None where the numbers are not available (anything but macOS)."""
    if sys.platform != "darwin":
        return None
    swap = {k: float(v) / 1024 for k, v in re.findall(r"(total|free) = ([\d.]+)M", _sysctl("vm.swapusage"))}
    return Memory(
        total_gb=int(_sysctl("hw.memsize")) / GB,
        free_share=int(_sysctl("kern.memorystatus_level")) / 100,
        swap_total_gb=swap.get("total", 0.0),
        swap_free_gb=swap.get("free", 0.0),
        disk_free_gb=shutil.disk_usage("/").free / GB,
    )


def require(budget_gb: float, memory: Memory | None = None) -> None:
    """Called once before a model is loaded."""
    memory = memory or read()
    if memory is None:
        return
    if memory.free_gb < budget_gb or memory.cornered:
        raise LowMemory(
            f"This run may use up to {budget_gb:g} GB, but the computer has {memory}. "
            "Close some apps, or lower memory_gb and rollout_batch in the config."
        )
    if memory.disk_free_gb < _DISK_TO_START_GB:
        raise LowMemory(f"The disk is almost full ({memory}). Free at least {_DISK_TO_START_GB:g} GB first.")


def check(look: Callable[[], Memory | None] = read, sleep: Callable[[float], None] = time.sleep) -> None:
    """Called between batches. A full disk is often a passing state, such as another program's build,
    so the run waits ten minutes for room before it gives up."""
    for tried in range(_TRIES):
        memory = look()
        if memory is None:
            return
        if memory.free_share < _STOP_BELOW or memory.cornered:
            raise LowMemory(f"Stopped before the computer runs out of memory ({memory}). Checkpoints are kept.")
        if memory.disk_free_gb >= _DISK_TO_GO_ON_GB:
            return
        if not tried:
            print(f"The disk is almost full ({memory}). Waiting for room.", file=sys.stderr, flush=True)
        sleep(_WAIT_S)
    raise LowMemory(f"Stopped because the disk stayed full ({memory}). Checkpoints are kept.")
