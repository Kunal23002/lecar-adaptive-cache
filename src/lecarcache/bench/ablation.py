"""Does LeCaR's learning help, or would tossing a coin between LRU and LFU do?

    python -m lecarcache.bench.ablation

Compares LeCaR with a copy whose learning rate is zero. The copy keeps everything
else, including the frequencies remembered for evicted keys, but its weights stay
at 0.5 each.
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
VARIANTS = {"learning": 0.45, "coin_toss": 0.0}
OUTPUT = Path("docs/results/ablation.csv")


def _run(job: Tuple[str, int, str, int]) -> Tuple[Any, ...]:
    workload, size, variant, seed = job
    policy = LeCaRPolicy(size, learning_rate=VARIANTS[variant], seed=seed)
    result = simulate(make_workload(workload, seed=seed), policy, accuracy=False, window=1_000)
    mean_w_lru = sum(result.window_w_lru) / len(result.window_w_lru)
    return (*job, result.hit_ratio, mean_w_lru)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Compare LeCaR with and without learning.")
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
    print(table.pivot_table(["hit_ratio", "mean_w_lru"], ["workload", "cache_size"], "variant",
                            sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
