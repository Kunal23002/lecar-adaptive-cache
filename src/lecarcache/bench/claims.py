"""Recompute the numbers the README quotes that are in none of the CSV files.

    python -m lecarcache.bench.claims
"""

from __future__ import annotations

import numpy as np

from ..policies import LearnedPolicy, make_policy
from ..ring import HashRing
from .simulate import simulate
from .workloads import BURST_KEYS, SCAN_KEYS, WORKLOADS, make_workload

CAPACITY = 500
UNIVERSE = 10_000


class _Guess:
    """A stand-in for the trained model that turns LearnedPolicy into random eviction."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng((seed, 2))

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self._rng.random(len(features))


def dead_keys(policy_name: str, seed: int) -> int:
    """Slots still held, after a bursty trace, by flash crowds that are over."""
    trace = make_workload("bursty", seed=seed)
    policy = make_policy(policy_name, CAPACITY)
    for key in trace.tolist():
        policy.request(key)
    first_burst_key = UNIVERSE + SCAN_KEYS
    last_burst = (int(trace.max()) - first_burst_key) // BURST_KEYS
    return sum(key in policy for key in
               range(first_burst_key, first_burst_key + last_burst * BURST_KEYS))


def moved_share(keys: int = 100_000) -> float:
    """Share of keys whose owner changes when a fourth node joins three."""
    ring = HashRing(["node-1", "node-2", "node-3"])
    names = [f"key:{i}" for i in range(keys)]
    before = [ring.node_for(name) for name in names]
    ring.add("node-4")
    after = [ring.node_for(name) for name in names]
    assert all(new in (old, "node-4") for old, new in zip(before, after))
    return sum(old != new for old, new in zip(before, after)) / keys


def main() -> None:
    print(f"slots of {CAPACITY} held by dead flash crowds, seeds 0-4")
    for name in ("lru", "lfu", "lecar"):
        print(f"  {name:<6}", *(dead_keys(name, seed) for seed in range(5)))
    print(f"keys moved when a fourth node joins: {moved_share():.1%}")
    print("eviction accuracy of random eviction, seed 0")
    for workload in WORKLOADS:
        policy = LearnedPolicy(CAPACITY, model=_Guess(0))
        print(f"  {workload:<12}{simulate(make_workload(workload), policy).eviction_accuracy:.1%}")


if __name__ == "__main__":
    main()
