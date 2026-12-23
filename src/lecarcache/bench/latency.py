"""Request latency through a real local cluster, and the CPU cost of each policy.

``run_latency`` starts three cache nodes, each with its own Redis, as separate
processes and replays a trace through ``ClusterClient`` the way an application
would: GET, and on a miss wait for the origin and SET the result. The origin is
a sleep, because the point is how much origin time a better policy avoids.
Everything else in the measurement (client, sockets, node, Redis) is real.

    REDIS_SERVER=/path/to/redis-server python -m lecarcache.bench.latency
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..client import ClusterClient
from ..policies import available_policies, make_policy
from .workloads import WORKLOADS, make_workload

NODES = 3
VALUE = b"x" * 512
RESULTS = Path("docs/results")


def _redis_binary() -> str:
    path = os.environ.get("REDIS_SERVER") or shutil.which("redis-server")
    if not path:
        raise RuntimeError("no redis-server found: put it on PATH or set REDIS_SERVER")
    return path


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_port(port: int, process: subprocess.Popen, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{process.args} exited with code {process.returncode}")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"nothing listening on port {port} after {timeout} s")


@contextmanager
def local_cluster(policy: str, total_capacity: int) -> Iterator[Dict[str, str]]:
    """Three node processes with a Redis each. Yields ``{node_id: "host:port"}``."""
    redis_binary = _redis_binary()
    processes: List[subprocess.Popen] = []
    workdir = tempfile.mkdtemp(prefix="lecar-bench-")
    try:
        addresses = {}
        for i in range(NODES):
            redis_port, node_port = _free_port(), _free_port()
            redis = subprocess.Popen(
                [redis_binary, "--port", str(redis_port), "--bind", "127.0.0.1",
                 "--save", "", "--appendonly", "no", "--dir", workdir],
                stdout=subprocess.DEVNULL,
            )
            processes.append(redis)
            _wait_for_port(redis_port, redis)
            node = subprocess.Popen(
                [sys.executable, "-m", "lecarcache", "node",
                 "--id", f"node-{i + 1}", "--host", "127.0.0.1", "--port", str(node_port),
                 "--policy", policy, "--capacity", str(total_capacity // NODES),
                 "--redis-url", f"redis://127.0.0.1:{redis_port}/0"],
                stdout=subprocess.DEVNULL,
            )
            processes.append(node)
            _wait_for_port(node_port, node)
            addresses[f"node-{i + 1}"] = f"127.0.0.1:{node_port}"
        yield addresses
    finally:
        for process in reversed(processes):
            process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        shutil.rmtree(workdir, ignore_errors=True)


def replay(
    client: ClusterClient, trace: np.ndarray, origin_ms: float, threads: int
) -> pd.DataFrame:
    """Replay ``trace`` in order from ``threads`` closed-loop workers."""
    keys = [b"key:%d" % k for k in trace.tolist()]
    latency = np.zeros(len(keys))
    hit = np.zeros(len(keys), dtype=bool)
    positions = iter(range(len(keys)))
    take = threading.Lock()
    failures: List[BaseException] = []

    def worker() -> None:
        try:
            while True:
                with take:
                    i = next(positions, None)
                if i is None:
                    return
                start = time.perf_counter()
                if client.get(keys[i]) is None:
                    time.sleep(origin_ms / 1000)
                    client.set(keys[i], VALUE)
                else:
                    hit[i] = True
                latency[i] = (time.perf_counter() - start) * 1000
        except BaseException as error:  # surfaced below, not swallowed
            failures.append(error)

    workers = [threading.Thread(target=worker) for _ in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    if failures:
        raise failures[0]
    return pd.DataFrame({"hit": hit, "ms": latency})


def run_latency(
    workloads: Sequence[str],
    policies: Sequence[str],
    seeds: Sequence[int] = (0, 1, 2),
    n_requests: int = 75_000,
    capacity: int = 500,
    origin_ms: float = 5.0,
    threads: int = 8,
    warmup: float = 0.2,
) -> pd.DataFrame:
    """One row per (workload, policy, seed). The first ``warmup`` share is dropped."""
    rows = []
    for seed in seeds:
        for workload in workloads:
            trace = make_workload(workload, n_requests=n_requests, seed=seed)
            # Rotate the order so that no policy always runs on a warmer machine.
            for policy in [policies[(i + seed) % len(policies)] for i in range(len(policies))]:
                with local_cluster(policy, capacity) as addresses:
                    client = ClusterClient(addresses)
                    try:
                        started = time.perf_counter()
                        samples = replay(client, trace, origin_ms, threads)
                        elapsed = time.perf_counter() - started
                    finally:
                        client.close()
                measured = samples.iloc[int(len(samples) * warmup):]
                p50, p95, p99 = np.percentile(measured.ms, [50, 95, 99])
                rows.append({
                    "workload": workload, "policy": policy, "seed": seed,
                    "requests": len(measured), "hit_ratio": measured.hit.mean(),
                    "mean_ms": measured.ms.mean(), "p50_ms": p50, "p95_ms": p95, "p99_ms": p99,
                    "hit_ms": measured.ms[measured.hit].mean(),
                    "miss_ms": measured.ms[~measured.hit].mean(),
                    "requests_per_s": len(samples) / elapsed,
                })
                print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                for k, v in rows[-1].items()), flush=True)
    return pd.DataFrame(rows)


def policy_overhead(
    policies: Sequence[str], capacity: int = 500, n_requests: int = 200_000, repeats: int = 3
) -> pd.DataFrame:
    """Microseconds of policy work per request on the Zipfian trace, best of ``repeats``."""
    trace = make_workload("zipfian", n_requests=n_requests, seed=0).tolist()
    rows = []
    for name in policies:
        best = float("inf")
        for _ in range(repeats):
            request = make_policy(name, capacity).request
            started = time.perf_counter()
            for key in trace:
                request(key)
            best = min(best, time.perf_counter() - started)
        rows.append({"policy": name, "us_per_request": best / n_requests * 1e6})
    return pd.DataFrame(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Measure request latency and policy CPU cost.")
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=WORKLOADS)
    parser.add_argument("--policies", nargs="+", default=available_policies())
    parser.add_argument("--seeds", nargs="+", type=int, default=(0, 1, 2))
    parser.add_argument("--requests", type=int, default=75_000)
    parser.add_argument("--capacity", type=int, default=500, help="keys across the whole cluster")
    parser.add_argument("--origin-ms", type=float, default=5.0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    overhead = policy_overhead(args.policies, args.capacity)
    overhead.to_csv(args.out / "overhead.csv", index=False, float_format="%.3f")
    print(overhead.round(2).to_string(index=False), flush=True)
    latency = run_latency(
        args.workloads, args.policies, args.seeds, args.requests,
        args.capacity, args.origin_ms, args.threads,
    )
    latency.to_csv(args.out / "latency.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
