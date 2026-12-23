from __future__ import annotations

import numpy as np
import pytest

from lecarcache.bench.workloads import (
    BLOCK,
    BURST_KEYS,
    PHASE,
    SCAN_KEYS,
    WORKLOADS,
    ZIPF_ALPHA,
    load_trace,
    make_workload,
)

UNIVERSE = 10_000
FIRST_BURST_KEY = UNIVERSE + SCAN_KEYS


def is_scan(trace):
    return (trace >= UNIVERSE) & (trace < FIRST_BURST_KEY)


def is_burst(trace):
    return trace >= FIRST_BURST_KEY


def test_the_four_workloads_in_order():
    assert WORKLOADS == ["zipfian", "scan_heavy", "bursty", "phase_shift"]


@pytest.mark.parametrize("name", WORKLOADS)
def test_a_seed_fixes_the_trace(name):
    trace = make_workload(name, seed=3)
    assert trace.dtype == np.int64
    assert trace.shape == (200_000,)
    assert trace.min() >= 0
    assert np.array_equal(trace, make_workload(name, seed=3))
    assert not np.array_equal(trace, make_workload(name, seed=4))


@pytest.mark.parametrize("name", WORKLOADS)
@pytest.mark.parametrize("length", [0, 1, BLOCK - 1, BLOCK + 1, PHASE + 7])
def test_any_length_works(name, length):
    assert len(make_workload(name, n_requests=length)) == length


def test_unknown_workload_is_rejected():
    with pytest.raises(ValueError, match="unknown workload"):
        make_workload("steady")


def test_zipfian_frequencies_follow_the_power_law():
    counts = np.bincount(make_workload("zipfian"), minlength=UNIVERSE)
    assert len(counts) == UNIVERSE
    popular = np.sort(counts)[::-1][:100]
    slope, _ = np.polyfit(np.log(np.arange(1, 101)), np.log(popular), 1)
    assert slope == pytest.approx(-ZIPF_ALPHA, abs=0.05)


def test_zipfian_popularity_is_scattered_over_the_key_space():
    counts = np.bincount(make_workload("zipfian"), minlength=UNIVERSE)
    top = np.argsort(counts)[-200:]
    assert 0.35 < np.mean(top < UNIVERSE / 2) < 0.65


def test_zipfian_is_stationary():
    """Any stretch of the trace has the same key distribution as any other."""
    quarters = make_workload("zipfian").reshape(4, -1)
    top = np.argsort(np.bincount(quarters[0], minlength=UNIVERSE))[-50:]
    shares = [np.isin(quarter, top).mean() for quarter in quarters]
    # Choosing the keys on the first quarter favours it slightly, hence the tolerance.
    assert max(shares) - min(shares) < 0.02


def test_scans_fill_the_last_1500_of_every_5000_requests():
    blocks = make_workload("scan_heavy").reshape(-1, BLOCK)
    assert not is_scan(blocks[:, :3500]).any()
    assert is_scan(blocks[:, 3500:]).all()
    assert is_scan(blocks).mean() == pytest.approx(0.3)


def test_scans_are_sequential_and_wrap():
    trace = make_workload("scan_heavy")
    scanned = trace[is_scan(trace)] - UNIVERSE
    assert len(scanned) == 60_000
    assert np.array_equal(scanned, np.arange(60_000) % SCAN_KEYS)


def test_scan_foreground_is_the_zipfian_workload():
    trace = make_workload("scan_heavy", seed=2)
    foreground = ~is_scan(trace)
    assert np.array_equal(trace[foreground], make_workload("zipfian", seed=2)[foreground])


def test_half_of_every_bursty_block_goes_to_fifty_fresh_keys():
    blocks = make_workload("bursty").reshape(-1, BLOCK)
    assert (is_burst(blocks).sum(axis=1) == BLOCK // 2).all()
    for number, block in enumerate(blocks):
        crowd = np.unique(block[is_burst(block)])
        first = FIRST_BURST_KEY + number * BURST_KEYS
        assert np.array_equal(crowd, np.arange(first, first + BURST_KEYS))


@pytest.mark.parametrize("name", ["bursty", "phase_shift"])
def test_flash_crowd_keys_are_never_reused(name):
    trace = make_workload(name)
    positions = np.flatnonzero(is_burst(trace))
    for key in np.unique(trace[positions]):
        used_in = np.unique(positions[trace[positions] == key] // BLOCK)
        assert len(used_in) == 1


def test_phase_shift_cycles_through_the_other_three():
    segments = make_workload("phase_shift").reshape(-1, PHASE)
    kinds = ["zipfian", "scan_heavy", "bursty"]
    for number, segment in enumerate(segments):
        kind = kinds[number % 3]
        assert is_scan(segment).mean() == pytest.approx(0.3 if kind == "scan_heavy" else 0)
        assert is_burst(segment).mean() == pytest.approx(0.5 if kind == "bursty" else 0)


def test_phase_shift_scans_carry_on_where_they_stopped():
    trace = make_workload("phase_shift")
    scanned = trace[is_scan(trace)] - UNIVERSE
    assert np.array_equal(scanned, np.arange(len(scanned)))


def test_load_trace_numbers_keys_in_order_of_appearance(tmp_path):
    path = tmp_path / "trace.txt"
    path.write_text("user:7\nuser:3\n\nuser:7\n  user:9 \nuser:3\n", encoding="utf-8")
    trace = load_trace(path)
    assert trace.dtype == np.int64
    assert trace.tolist() == [0, 1, 0, 2, 1]
