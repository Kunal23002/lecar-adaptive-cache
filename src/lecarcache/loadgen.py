"""Traffic for a running cluster, generated the way an application would.

Each request is a cache-aside read: GET, and on a miss fetch from the origin and
SET the result. The origin is a sleep, so ``origin_ms`` is the price of a miss.
"""

from __future__ import annotations

import itertools
import threading
import time
from typing import Iterator, List, Optional, Tuple

from .bench.workloads import PHASE, WORKLOADS, make_workload

CYCLE = "cycle"
PHASES = ("zipfian", "scan_heavy", "bursty")
"""The order in which the ``phase_shift`` trace, and so ``cycle``, visits them."""

CHOICES = [name for name in WORKLOADS if name != "phase_shift"] + [CYCLE]
CYCLES_PER_TRACE = 4
VALUE_BYTES = 256


def traffic(workload: str, seed: int = 0) -> Iterator[Tuple[str, int]]:
    """Endless ``(phase, key)`` pairs.

    ``cycle`` is the benchmark's ``phase_shift`` trace, so what the dashboard shows
    is the traffic the benchmark measures. When a trace runs out, the next one uses
    a new seed, which also moves the popular keys somewhere else.
    """
    length = CYCLES_PER_TRACE * len(PHASES) * PHASE
    for trace_seed in itertools.count(seed):
        if workload == CYCLE:
            trace = make_workload("phase_shift", n_requests=length, seed=trace_seed)
            for i, key in enumerate(trace.tolist()):
                yield PHASES[i // PHASE % len(PHASES)], key
        else:
            for key in make_workload(workload, n_requests=length, seed=trace_seed).tolist():
                yield workload, key


class LoadGenerator:
    """Paced cache-aside traffic from a few threads.

    ``client`` needs only ``get_or_load(key, loader, ttl=...)``. Requests start on a
    fixed schedule of ``rate`` per second. If the cluster can't keep up, the
    schedule slips instead of saving up a burst for later.
    """

    MAX_BACKLOG_S = 0.25

    def __init__(
        self,
        client,
        workload: str = CYCLE,
        rate: float = 1000.0,
        origin_ms: float = 0.0,
        ttl: Optional[int] = None,
        workers: int = 4,
        seed: int = 0,
        limit: Optional[int] = None,
    ) -> None:
        if workload not in CHOICES:
            raise ValueError(f"unknown workload {workload!r}; choose from {', '.join(CHOICES)}")
        if rate <= 0:
            raise ValueError("rate must be positive")
        self._client = client
        self._interval = 1.0 / rate
        self._origin_s = origin_ms / 1000.0
        self._ttl = ttl
        self._limit = limit
        self._traffic = traffic(workload, seed)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._due = 0.0
        self._taken = 0
        self._threads: List[threading.Thread] = [
            threading.Thread(target=self._work, name=f"load-{i}", daemon=True)
            for i in range(workers)
        ]
        self.phase: Optional[str] = None
        self.requests = 0
        self.misses = 0

    def start(self) -> None:
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.join()

    def join(self, timeout: Optional[float] = None) -> bool:
        """Wait for the workers. True once they have all finished."""
        deadline = None if timeout is None else time.monotonic() + timeout
        for thread in self._threads:
            thread.join(None if deadline is None else max(0.0, deadline - time.monotonic()))
        return not any(thread.is_alive() for thread in self._threads)

    @property
    def hit_ratio(self) -> float:
        with self._lock:
            return 1 - self.misses / self.requests if self.requests else 0.0

    def _next(self) -> Optional[Tuple[int, float]]:
        """Take the next key and the time its request should start."""
        with self._lock:
            if self._limit is not None and self._taken >= self._limit:
                return None
            self.phase, key = next(self._traffic)
            self._taken += 1
            earliest = time.monotonic() - self.MAX_BACKLOG_S
            self._due = max(self._due + self._interval, earliest)
            return key, self._due

    def _request(self, key: int) -> None:
        missed = False

        def origin() -> bytes:
            nonlocal missed
            missed = True
            if self._origin_s:
                time.sleep(self._origin_s)
            return (b"value of %d " % key).ljust(VALUE_BYTES, b".")

        self._client.get_or_load(f"key:{key}", origin, ttl=self._ttl)
        with self._lock:  # only now, or a request still on its way would pass for a hit
            self.requests += 1
            self.misses += missed

    def _work(self) -> None:
        while not self._stop.is_set():
            item = self._next()
            if item is None:
                return
            key, due = item
            wait = due - time.monotonic()
            if wait > 0 and self._stop.wait(wait):
                return
            self._request(key)
