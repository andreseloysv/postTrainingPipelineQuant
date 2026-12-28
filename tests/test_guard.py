"""The guard that keeps a training run from taking the whole computer down."""

from dataclasses import replace

import pytest

from reflexive.policy import guard

FINE = guard.Memory(total_gb=24, free_share=0.7, swap_total_gb=9, swap_free_gb=2.0, disk_free_gb=20)
TIGHT = replace(FINE, free_share=0.11, swap_total_gb=10, swap_free_gb=1.4)


def test_a_tight_computer_may_finish_a_run_but_not_start_one():
    with pytest.raises(guard.LowMemory, match="may use up to 4 GB"):
        guard.require(4.0, TIGHT)
    guard.check(lambda: TIGHT)


def test_a_run_stops_when_memory_and_swap_are_both_gone():
    with pytest.raises(guard.LowMemory, match="out of memory .* Checkpoints are kept"):
        guard.check(lambda: replace(TIGHT, swap_free_gb=0.5))


def test_a_full_swap_file_alone_is_harmless():
    full_swap = replace(FINE, free_share=0.47, swap_free_gb=0.4)
    guard.require(4.0, full_swap)
    guard.check(lambda: full_swap)


def test_nothing_starts_on_a_full_disk():
    with pytest.raises(guard.LowMemory, match="disk is almost full"):
        guard.require(4.0, replace(FINE, disk_free_gb=0.6))


def test_a_run_waits_for_a_full_disk_and_then_gives_up():
    looks, waits = iter([replace(FINE, disk_free_gb=0.1)] * 2 + [FINE]), []
    guard.check(lambda: next(looks), waits.append)
    assert len(waits) == 2
    with pytest.raises(guard.LowMemory, match="disk stayed full"):
        guard.check(lambda: replace(FINE, disk_free_gb=0.1), waits.append)


def test_this_computer_can_be_read():
    memory = guard.read()
    assert memory is None or (0 <= memory.free_share <= 1 and memory.total_gb > 1 and memory.disk_free_gb >= 0)
