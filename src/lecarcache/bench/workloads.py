"""Synthetic request traces, plus a loader for recorded ones.

Every workload starts from the same thing, independent draws from a stationary
Zipf distribution, and then overwrites some positions with traffic that a cache
handles badly: one-off scans, or short-lived flash crowds. Key ranges never
overlap, so the kind of traffic can be read off the key:

    [0, universe)                       Zipf background
    [universe, universe + SCAN_KEYS)    scans
    [universe + SCAN_KEYS, ...)         flash crowds, a new range per burst

The constants were fixed before any policy was measured.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Union

import numpy as np

ZIPF_ALPHA = 0.9
BLOCK = 5_000
SCAN_PER_BLOCK = 1_500
SCAN_KEYS = 50_000
BURST_SHARE = 0.5
BURST_KEYS = 50
PHASE = 25_000


def _zipf(n_requests: int, universe: int, rng: np.random.Generator) -> np.ndarray:
    """Zipf draws with ranks scattered over the key space, so key order says nothing."""
    weights = np.arange(1, universe + 1, dtype=np.float64) ** -ZIPF_ALPHA
    cdf = np.cumsum(weights)
    cdf /= cdf[-1]
    key_of_rank = rng.permutation(universe)
    ranks = np.searchsorted(cdf, rng.random(n_requests), side="right")
    return key_of_rank[ranks].astype(np.int64)


class _Overlay:
    """Writes scans and bursts over a trace, remembering which keys are used up.

    ``phase_shift`` returns to each kind of traffic several times, so the scan
    cursor and the flash-crowd counter have to carry over between segments.
    """

    def __init__(self, universe: int, rng: np.random.Generator) -> None:
        self._rng = rng
        self._scan_base = universe
        self._scan_cursor = 0
        self._next_burst_key = universe + SCAN_KEYS

    def scans(self, trace: np.ndarray) -> None:
        in_scan = np.arange(len(trace)) % BLOCK >= BLOCK - SCAN_PER_BLOCK
        steps = self._scan_cursor + np.arange(np.count_nonzero(in_scan))
        trace[in_scan] = self._scan_base + steps % SCAN_KEYS
        self._scan_cursor += len(steps)

    def bursts(self, trace: np.ndarray) -> None:
        for start in range(0, len(trace), BLOCK):
            block = trace[start : start + BLOCK]
            count = int(len(block) * BURST_SHARE)
            where = self._rng.choice(len(block), size=count, replace=False)
            block[where] = self._next_burst_key + self._rng.integers(BURST_KEYS, size=count)
            self._next_burst_key += BURST_KEYS


def _zipfian(trace: np.ndarray, overlay: _Overlay) -> None:
    """Plain background traffic: nothing to add."""


def _scan_heavy(trace: np.ndarray, overlay: _Overlay) -> None:
    overlay.scans(trace)


def _bursty(trace: np.ndarray, overlay: _Overlay) -> None:
    overlay.bursts(trace)


def _phase_shift(trace: np.ndarray, overlay: _Overlay) -> None:
    phases = (_zipfian, _scan_heavy, _bursty)
    for index, start in enumerate(range(0, len(trace), PHASE)):
        phases[index % len(phases)](trace[start : start + PHASE], overlay)


_BUILDERS: Dict[str, Callable[[np.ndarray, _Overlay], None]] = {
    "zipfian": _zipfian,
    "scan_heavy": _scan_heavy,
    "bursty": _bursty,
    "phase_shift": _phase_shift,
}
WORKLOADS: List[str] = list(_BUILDERS)


def make_workload(
    name: str, n_requests: int = 200_000, universe: int = 10_000, seed: int = 0
) -> np.ndarray:
    """Build a trace of int64 keys. The same arguments always give the same trace."""
    if name not in _BUILDERS:
        raise ValueError(f"unknown workload {name!r}; choose from {', '.join(WORKLOADS)}")
    rng = np.random.default_rng(seed)
    trace = _zipf(n_requests, universe, rng)
    _BUILDERS[name](trace, _Overlay(universe, rng))
    return trace


def load_trace(path: Union[str, Path]) -> np.ndarray:
    """Read a trace with one key per line, renumbering keys in order of appearance."""
    ids: Dict[str, int] = {}
    with open(path, encoding="utf-8") as lines:
        keys = (line.strip() for line in lines)
        return np.array([ids.setdefault(key, len(ids)) for key in keys if key], dtype=np.int64)
