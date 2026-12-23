"""What each policy costs in CPU time, per hit and per eviction.

    python -m lecarcache.bench.overhead

This is a tight loop with warm CPU caches, so read the numbers as a lower bound on
what the same calls cost inside a node that has other work to do.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ..policies import available_policies, make_policy
from .workloads import make_workload

OUTPUT = Path("docs/results/overhead.csv")


def _timer_cost() -> float:
    clock = time.perf_counter
    return float(np.median([-(clock() - clock()) for _ in range(10_000)]))


def policy_overhead(
    policies: Sequence[str], capacity: int = 500, n_requests: int = 200_000
) -> pd.DataFrame:
    """Median microseconds per request on the Zipfian trace, less the timer's own cost."""
    trace = make_workload("zipfian", n_requests=n_requests, seed=0).tolist()
    clock, timer_cost = time.perf_counter, _timer_cost()
    rows = []
    for name in policies:
        request = make_policy(name, capacity).request
        hits, evictions = [], []
        for key in trace:
            started = clock()
            hit, evicted = request(key)
            elapsed = clock() - started
            if hit:
                hits.append(elapsed)
            elif evicted is not None:
                evictions.append(elapsed)
        rows.append({
            "policy": name,
            "us_per_hit": (np.median(hits) - timer_cost) * 1e6,
            "us_per_eviction": (np.median(evictions) - timer_cost) * 1e6,
        })
    return pd.DataFrame(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Measure the CPU cost of each policy.")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    table = policy_overhead(available_policies())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.2f")
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
