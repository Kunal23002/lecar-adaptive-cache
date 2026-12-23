"""Replay a trace against a policy and score its evictions against the future."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..policies.base import EvictionPolicy, Key

NEVER = np.iinfo(np.int64).max


def next_use(trace: np.ndarray) -> np.ndarray:
    """For each request, the index of the next request for the same key, or NEVER."""
    trace = np.asarray(trace)
    order = np.argsort(trace, kind="stable")
    same_key = trace[order[:-1]] == trace[order[1:]]
    result = np.full(len(trace), NEVER, dtype=np.int64)
    result[order[:-1][same_key]] = order[1:][same_key]
    return result


class BeladyPolicy(EvictionPolicy):
    """Belady's MIN: evict the key whose next request is farthest away.

    It reads the future from the trace, so it is an upper bound and not something
    a cache can run. Like every other policy here it must admit each missed key;
    a policy allowed to skip admission could do slightly better.
    """

    name = "belady"

    def __init__(self, capacity: int, trace: np.ndarray) -> None:
        super().__init__(capacity)
        self._trace: List[Key] = np.asarray(trace).tolist()
        self._next: List[int] = next_use(trace).tolist()
        self._position = 0
        self._resident: Dict[Key, int] = {}
        self._farthest: List[Tuple[int, Key]] = []  # stale entries are skipped when popped

    def __contains__(self, key: Key) -> bool:
        return key in self._resident

    def __len__(self) -> int:
        return len(self._resident)

    def _record(self, key: Key) -> None:
        if self._position >= len(self._trace) or self._trace[self._position] != key:
            raise ValueError("BeladyPolicy must be driven by the trace it was built from")
        upcoming = self._next[self._position]
        self._position += 1
        self._resident[key] = upcoming
        heapq.heappush(self._farthest, (-upcoming, key))

    def touch(self, key: Key) -> None:
        if key not in self._resident:
            raise KeyError(key)
        self._record(key)

    def admit(self, key: Key) -> Optional[Key]:
        if key in self._resident:
            raise KeyError(f"{key!r} is already resident")
        victim = self._pop_farthest() if len(self._resident) >= self.capacity else None
        self._record(key)
        return victim

    def _pop_farthest(self) -> Key:
        while True:
            negated, key = heapq.heappop(self._farthest)
            if self._resident.get(key) == -negated:
                del self._resident[key]
                return key

    def remove(self, key: Key) -> bool:
        return self._resident.pop(key, None) is not None


@dataclass
class SimResult:
    hits: int
    misses: int
    evictions: int
    hit_ratio: float
    eviction_accuracy: float
    """Mean over evictions; NaN if nothing was evicted or scoring was off."""
    window_hit_ratios: List[float] = field(default_factory=list)
    window_w_lru: List[float] = field(default_factory=list)
    """LRU weight at the end of each window; empty for policies without weights."""


class _Residents:
    """Next request of every resident key, in a flat array so scoring is one comparison."""

    def __init__(self, capacity: int) -> None:
        self._slot: Dict[Key, int] = {}
        self._next = np.empty(capacity, dtype=np.int64)

    def update(self, key: Key, upcoming: int) -> None:
        self._next[self._slot[key]] = upcoming

    def insert(self, key: Key, upcoming: int, evicted: Optional[Key]) -> None:
        slot = len(self._slot) if evicted is None else self._slot.pop(evicted)
        self._slot[key] = slot
        self._next[slot] = upcoming

    def score(self, victim: Key) -> float:
        """Share of resident keys, victim included, needed no later than the victim."""
        size = len(self._slot)
        residents = self._next[:size]
        return np.count_nonzero(residents <= residents[self._slot[victim]]) / size


def simulate(
    trace: np.ndarray,
    policy: EvictionPolicy,
    accuracy: bool = True,
    window: Optional[int] = None,
) -> SimResult:
    """Replay ``trace`` through an empty ``policy``.

    ``window`` also reports the hit ratio of every run of that many requests (the
    last may be shorter) and samples LeCaR's weights at the same points.
    """
    keys = np.asarray(trace).tolist()
    upcoming = next_use(trace).tolist() if accuracy else keys
    residents = _Residents(policy.capacity)
    result = SimResult(0, 0, 0, 0.0, math.nan)
    total_score = 0.0
    window_start_hits = 0

    for position, key in enumerate(keys):
        hit, evicted = policy.request(key)
        if hit:
            result.hits += 1
        elif evicted is not None:
            result.evictions += 1
        if accuracy:
            if hit:
                residents.update(key, upcoming[position])
            else:
                if evicted is not None:
                    total_score += residents.score(evicted)
                residents.insert(key, upcoming[position], evicted)
        if window and ((position + 1) % window == 0 or position + 1 == len(keys)):
            length = position % window + 1
            result.window_hit_ratios.append((result.hits - window_start_hits) / length)
            window_start_hits = result.hits
            weight = policy.stats().get("w_lru")
            if weight is not None:
                result.window_w_lru.append(weight)

    result.misses = len(keys) - result.hits
    result.hit_ratio = result.hits / len(keys) if keys else 0.0
    if accuracy and result.evictions:
        result.eviction_accuracy = total_score / result.evictions
    return result
