"""Simulate every combination of workload, cache size, policy and seed.

    python -m lecarcache.bench.run
"""

from __future__ import annotations

import argparse
import os
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Sequence, Tuple

from ..policies import available_policies, make_policy
from .simulate import BeladyPolicy, simulate
from .workloads import WORKLOADS, make_workload

if TYPE_CHECKING:
    import pandas as pd

CACHE_SIZES = (100, 200, 500, 1000)
POLICIES = (*available_policies(), BeladyPolicy.name)
SEEDS = (0, 1, 2, 3, 4)
SEEDED_POLICIES = ("lecar", "learned")
OUTPUT = Path("docs/results/simulation.csv")


class Job(NamedTuple):
    workload: str
    cache_size: int
    policy: str
    seed: int
    n_requests: int


def _run(job: Job) -> Tuple[Any, ...]:
    trace = make_workload(job.workload, n_requests=job.n_requests, seed=job.seed)
    if job.policy == BeladyPolicy.name:
        policy = BeladyPolicy(job.cache_size, trace)
    else:
        options = {"seed": job.seed} if job.policy in SEEDED_POLICIES else {}
        policy = make_policy(job.policy, job.cache_size, **options)
    result = simulate(trace, policy)
    return (*job[:4], result.hit_ratio, result.eviction_accuracy, result.evictions)


def run_grid(
    workloads: Sequence[str] = tuple(WORKLOADS),
    sizes: Sequence[int] = CACHE_SIZES,
    policies: Sequence[str] = POLICIES,
    seeds: Sequence[int] = SEEDS,
    jobs: Optional[int] = None,
    n_requests: int = 200_000,
) -> "pd.DataFrame":
    """One row per simulation, in grid order whatever order the workers finish in."""
    # Workers import this module too, and none of them needs pandas' memory.
    import pandas as pd

    grid = [Job(*cell, n_requests) for cell in product(workloads, sizes, policies, seeds)]
    with get_context("spawn").Pool(jobs or os.cpu_count()) as pool:
        rows = pool.map(_run, grid, chunksize=1)
    columns = [*Job._fields[:4], "hit_ratio", "eviction_accuracy", "evictions"]
    return pd.DataFrame(rows, columns=columns)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run the simulation grid and write a CSV.")
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=WORKLOADS)
    parser.add_argument("--sizes", nargs="+", type=int, default=CACHE_SIZES)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--requests", type=int, default=200_000)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)

    table = run_grid(
        args.workloads, args.sizes, args.policies, args.seeds, args.jobs, args.requests
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6f")
    summary = table.pivot_table("hit_ratio", ["workload", "cache_size"], "policy", sort=False)
    print(summary.round(3).to_string())
    print(f"{len(table)} runs written to {args.out}")


if __name__ == "__main__":
    main()
