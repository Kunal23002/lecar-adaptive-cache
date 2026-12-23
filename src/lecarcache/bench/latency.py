"""Request latency through a real local cluster.

Starts three cache nodes, each with its own Redis, as separate processes and
replays a trace through ``ClusterClient`` the way an application would: GET, and
on a miss wait for the origin and SET the result. The origin is a sleep, because
the point is how much origin time a better policy avoids. Everything else in the
measurement (client, sockets, node, Redis) is real.

    REDIS_SERVER=/path/to/redis-server python -m lecarcache.bench.latency

Run it on a machine that is doing nothing else.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..client import ClusterClient
from ..policies import available_policies
from .workloads import WORKLOADS, make_workload

NODES = 3
VALUE = b"x" * 512
WARMUP = 0.2  # share of each trace that fills the cache and is not measured
OUTPUT = Path("docs/results/latency.csv")


def _redis_binary() -> str:
    path = os.environ.get("REDIS_SERVER") or shutil.which("redis-server")
    if not path:
        raise RuntimeError("no redis-server found: put it on PATH or set REDIS_SERVER")
    return path


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start(command: List[str], port: int, processes: List[subprocess.Popen]) -> None:
    """Start a server and wait until something listens on ``port``."""
    package_root = str(Path(__file__).resolve().parents[2])
    python_path = os.pathsep.join(filter(None, [package_root, os.environ.get("PYTHONPATH")]))
    process = subprocess.Popen(
        command, stdout=subprocess.DEVNULL, env={**os.environ, "PYTHONPATH": python_path}
    )
    processes.append(process)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{command[0]} exited with code {process.returncode}")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"nothing listening on port {port}")


@contextmanager
def local_cluster(policy: str, total_capacity: int) -> Iterator[ClusterClient]:
    """A client for three node processes, each with its own empty Redis."""
    redis_binary = _redis_binary()
    capacity = total_capacity // NODES
    processes: List[subprocess.Popen] = []
    workdir = tempfile.mkdtemp(prefix="lecar-bench-")
    try:
        addresses = {}
        for i in range(1, NODES + 1):
            redis_port, node_port = _free_port(), _free_port()
            _start([redis_binary, "--port", str(redis_port), "--bind", "127.0.0.1",
                    "--save", "", "--appendonly", "no", "--dir", workdir],
                   redis_port, processes)
            _start([sys.executable, "-m", "lecarcache", "node",
                    "--id", f"node-{i}", "--host", "127.0.0.1", "--port", str(node_port),
                    "--policy", policy, "--capacity", str(capacity),
                    "--redis-url", f"redis://127.0.0.1:{redis_port}/0"],
                   node_port, processes)
            addresses[f"node-{i}"] = f"127.0.0.1:{node_port}"
        with ClusterClient(addresses) as client:
            # Another process could have taken a port between choosing and using it.
            for node_id, stats in client.stats().items():
                found = stats and (stats["node"], stats["policy"], stats["capacity"])
                if found != (node_id, policy, capacity):
                    raise RuntimeError(f"{addresses[node_id]} is not the node started there")
            yield client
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
    stop = threading.Event()
    failures: List[Exception] = []

    def worker() -> None:
        try:
            while not stop.is_set():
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
        except Exception as error:  # raised below, in the caller's thread
            failures.append(error)
            stop.set()

    workers = [threading.Thread(target=worker, daemon=True) for _ in range(threads)]
    try:
        for thread in workers:
            thread.start()
        for thread in workers:
            thread.join()
    finally:
        stop.set()
    if failures:
        raise failures[0]
    _check_nodes_saw_everything(client, len(keys))
    return pd.DataFrame({"hit": hit, "ms": latency})


def _check_nodes_saw_everything(client: ClusterClient, requests: int) -> None:
    """The client treats an outage as a miss. Here that would be a wrong result."""
    stats = client.stats()
    silent = [node_id for node_id, node in stats.items() if node is None]
    if silent:
        raise RuntimeError(f"{', '.join(silent)} went down during the run")
    seen = sum(node["gets"] for node in stats.values())
    if seen != requests:
        raise RuntimeError(f"the nodes saw {seen} of {requests} reads, so some timed out")


def summarize(samples: pd.DataFrame) -> Dict[str, float]:
    """Percentiles are per path. A mixed p50 only says which side of 50% the hit ratio is on."""
    measured = samples.iloc[int(len(samples) * WARMUP):]
    hits, misses = measured.ms[measured.hit], measured.ms[~measured.hit]
    return {
        "requests": len(measured),
        "hit_ratio": measured.hit.mean(),
        "mean_ms": measured.ms.mean(),
        "hit_p50_ms": hits.quantile(0.50),
        "hit_p99_ms": hits.quantile(0.99),
        "miss_p50_ms": misses.quantile(0.50),
        "miss_p99_ms": misses.quantile(0.99),
    }


def run_latency(
    workloads: Sequence[str],
    policies: Sequence[str],
    seeds: Sequence[int],
    n_requests: int,
    capacity: int,
    origin_ms: float,
    threads: int,
) -> Iterator[Dict[str, Any]]:
    """Yield one row per (workload, policy, seed) as each run finishes."""
    for seed in seeds:
        # Rotate the order so that no policy always runs first on a cold machine.
        shift = seed % len(policies)
        for workload in workloads:
            trace = make_workload(workload, n_requests=n_requests, seed=seed)
            for policy in [*policies[shift:], *policies[:shift]]:
                with local_cluster(policy, capacity) as client:
                    samples = replay(client, trace, origin_ms, threads)
                yield {"workload": workload, "policy": policy, "seed": seed, **summarize(samples)}


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Measure request latency through a cluster.")
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=WORKLOADS)
    parser.add_argument("--policies", nargs="+", choices=available_policies(),
                        default=available_policies())
    parser.add_argument("--seeds", nargs="+", type=int, default=(0, 1, 2))
    parser.add_argument("--requests", type=int, default=75_000)
    parser.add_argument("--capacity", type=int, default=500, help="keys across the whole cluster")
    parser.add_argument("--origin-ms", type=float, default=5.0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)

    # The default for SIGTERM skips the clean-up and would leave six servers running.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = run_latency(args.workloads, args.policies, args.seeds, args.requests,
                       args.capacity, args.origin_ms, args.threads)
    with args.out.open("w", newline="") as file:
        writer = None
        for row in rows:
            row = {k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()}
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()  # an interrupted benchmark keeps the runs it finished
            print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)


if __name__ == "__main__":
    main()
