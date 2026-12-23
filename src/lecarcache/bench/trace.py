"""Hit ratios on a recorded trace, which none of the policies was tuned or trained on.

    sh scripts/fetch_trace.sh
    python -m lecarcache.bench.trace data/cloudphysics.txt
"""

from __future__ import annotations

import argparse
import os
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from ..policies import make_policy
from .run import POLICIES, SEEDED_POLICIES, SEEDS
from .simulate import BeladyPolicy, simulate
from .workloads import load_trace

# Shares of the distinct keys in the trace.
CACHE_SHARES = (0.01, 0.02, 0.05, 0.10)
OUTPUT = Path("docs/results/trace.csv")


def _run(job: Tuple[np.ndarray, int, str, int]) -> Tuple[Any, ...]:
    trace, size, name, seed = job
    if name == BeladyPolicy.name:
        policy = BeladyPolicy(size, trace)
    else:
        policy = make_policy(name, size, **({"seed": seed} if name in SEEDED_POLICIES else {}))
    result = simulate(trace, policy)
    return size, name, seed, result.hit_ratio, result.eviction_accuracy, result.evictions


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Compare policies on a recorded trace.")
    parser.add_argument("trace", type=Path, help="text file with one key per line")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if not args.trace.is_file():
        parser.error(f"{args.trace} does not exist; scripts/fetch_trace.sh downloads one")

    import pandas as pd

    trace = load_trace(args.trace)
    distinct = int(trace.max()) + 1
    sizes = [max(1, round(distinct * share)) for share in CACHE_SHARES]
    # The trace is fixed, so only policies that draw random numbers need repeats.
    jobs = [
        (trace, size, name, seed)
        for size, name in product(sizes, POLICIES)
        for seed in (SEEDS if name in SEEDED_POLICIES else SEEDS[:1])
    ]
    with get_context("spawn").Pool(args.jobs) as pool:
        rows = pool.map(_run, jobs, chunksize=1)
    columns = ["cache_size", "policy", "seed", "hit_ratio", "eviction_accuracy", "evictions"]
    table = pd.DataFrame(rows, columns=columns)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6f")
    print(f"{len(trace):,} requests, {distinct:,} distinct keys")
    print(table.pivot_table("hit_ratio", "cache_size", "policy", sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
