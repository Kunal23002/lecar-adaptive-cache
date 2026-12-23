"""Does LeCaR's learning help, or would a fixed split between LRU and LFU do?

    python -m lecarcache.bench.ablation

Compares LeCaR with copies whose learning rate is zero. They keep everything else,
including the frequencies remembered for evicted keys, but follow LRU for a fixed
share of evictions: half of them, or a share close to where learning ends up.
"""

from __future__ import annotations

import argparse
import os
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

from ..policies import LeCaRPolicy
from .run import SEEDS
from .simulate import simulate
from .workloads import WORKLOADS, make_workload

CACHE_SIZES = (100, 500)
VARIANTS = {
    "learning": {},
    **{
        f"fixed_{share:.2f}": {"learning_rate": 0.0, "initial_w_lru": share}
        for share in (0.05, 0.10, 0.20, 0.50)
    },
}
OUTPUT = Path("docs/results/ablation.csv")


def _run(job: Tuple[str, int, str, int]) -> Tuple[Any, ...]:
    workload, size, variant, seed = job
    policy = LeCaRPolicy(size, seed=seed, **VARIANTS[variant])
    result = simulate(make_workload(workload, seed=seed), policy, accuracy=False, window=1_000)
    mean_w_lru = sum(result.window_w_lru) / len(result.window_w_lru)
    return (*job, result.hit_ratio, mean_w_lru)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Compare LeCaR with fixed LRU/LFU splits.")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)

    import pandas as pd

    grid = list(product(WORKLOADS, CACHE_SIZES, VARIANTS, SEEDS))
    with get_context("spawn").Pool(args.jobs) as pool:
        rows = pool.map(_run, grid, chunksize=1)
    columns = ["workload", "cache_size", "variant", "seed", "hit_ratio", "mean_w_lru"]
    table = pd.DataFrame(rows, columns=columns)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6f")
    summary = table.pivot_table("hit_ratio", ["workload", "cache_size"], "variant", sort=False)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
