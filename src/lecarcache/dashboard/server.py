"""Polls the cluster once a second and serves what it saw.

Sampling happens here rather than in the page, so the history survives a reload
and ten open tabs cost the cache nodes no more than one.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

log = logging.getLogger(__name__)

HISTORY_SAMPLES = 600
TRAILING_SAMPLES = 5
"""Rates cover this many samples: one is too noisy at low traffic, many hide a phase change."""

PHASE_TTL_S = 5.0
"""A phase not repeated for this long is dropped, so a stopped load generator doesn't linger."""

MAX_BODY = 1024
_PHASE_NAME = re.compile(r"[A-Za-z0-9_-]{1,32}")

COUNTERS = ("gets", "hits", "evictions", "expirations")
NODE_FIELDS = ("policy", "capacity", "size", "gets", "hits", "hit_ratio", "sets",
               "evictions", "expirations", "deletes", "uptime_s")
POLICY_FIELDS = ("w_lru", "w_lfu", "evictions_lru", "evictions_lfu", "evictions_agreed")


class Sampler:
    """Turns the nodes' running counters into a short history of rates."""

    def __init__(self, client, clock: Callable[[], float] = time.time) -> None:
        self._client = client
        self._clock = clock
        self._lock = threading.Lock()
        self._last_counts: Dict[str, Tuple[int, ...]] = {}
        self._last_seen: Dict[str, Dict[str, Any]] = {}
        self._deltas: Deque[Tuple[float, ...]] = deque(maxlen=TRAILING_SAMPLES)
        self._samples: Deque[Dict[str, Any]] = deque(maxlen=HISTORY_SAMPLES)
        self._phase: Optional[str] = None
        self._phase_at = 0.0
        self._sampled_at: Optional[float] = None
        self._latest: Dict[str, Any] = {"t": None, "phase": None, "cluster": None, "nodes": []}

    def report_phase(self, phase: Optional[str]) -> None:
        with self._lock:
            self._phase, self._phase_at = phase, self._clock()

    def _count_since_last(self, node_id: str, stats: Dict[str, Any]) -> Tuple[int, ...]:
        """How far each of one node's COUNTERS moved since the previous sample."""
        counts = tuple(stats[name] for name in COUNTERS)
        before = self._last_counts.get(node_id, counts)
        self._last_counts[node_id] = counts
        if any(now < then for now, then in zip(counts, before)):
            return counts  # it restarted and counts from zero again
        return tuple(now - then for now, then in zip(counts, before))

    def sample(self) -> None:
        """Take one reading. Does the network calls outside the lock."""
        replies = self._client.stats()
        share = self._client.ring.ownership()
        now = self._clock()
        with self._lock:
            elapsed = now - self._sampled_at if self._sampled_at is not None else 0.0
            self._sampled_at = now
            moved = [(0,) * len(COUNTERS)]
            nodes: List[Dict[str, Any]] = []
            for node_id, stats in replies.items():
                store_down = stats is not None and not stats.get("store_ok", True)
                if stats is not None:
                    moved.append(self._count_since_last(node_id, stats))
                    policy_stats = stats.get("policy_stats", {})
                    self._last_seen[node_id] = {
                        **{name: stats.get(name) for name in NODE_FIELDS},
                        **{name: policy_stats.get(name) for name in POLICY_FIELDS},
                    }
                nodes.append({
                    "id": node_id,
                    "up": stats is not None and not store_down,
                    "store_down": store_down,
                    "ring_share": share.get(node_id, 0.0),
                    **self._last_seen.get(node_id, {}),
                })
            self._deltas.append((elapsed, *map(sum, zip(*moved))))
            seconds, gets, hits, evictions, expirations = map(sum, zip(*self._deltas))
            phase = self._phase if now - self._phase_at <= PHASE_TTL_S else None
            hit_ratio = hits / gets if gets else None

            up = [node for node in nodes if node["up"]]
            self._latest = {
                "t": now,
                "phase": phase,
                "cluster": {
                    "hit_ratio": hit_ratio,
                    "reads_per_s": gets / seconds if seconds else None,
                    "evictions_per_s": evictions / seconds if seconds else None,
                    "expirations_per_s": expirations / seconds if seconds else None,
                    "size": sum(node["size"] for node in up),
                    "capacity": sum(node["capacity"] for node in up),
                },
                "nodes": nodes,
            }
            self._samples.append({
                "t": now,
                "phase": phase,
                "hit_ratio": hit_ratio,
                "w_lru": {node["id"]: node.get("w_lru") if node["up"] else None
                          for node in nodes},
            })

    def snapshot(self, since: float = 0.0) -> Dict[str, Any]:
        """The latest reading, plus every sample newer than ``since``."""
        with self._lock:
            return {**self._latest, "samples": [s for s in self._samples if s["t"] > since]}


def _content_security_policy(page: str) -> str:
    """Allow the page's own script and nothing else, even if something slipped past escaping."""
    script = re.search(r"<script>(.*?)</script>", page, re.DOTALL).group(1)
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return ("default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; img-src data:; "
            f"script-src 'sha256-{digest}'; base-uri 'none'; frame-ancestors 'none'")


class _Handler(BaseHTTPRequestHandler):
    sampler: Sampler
    page: str
    page_policy: str
    timeout = 10

    def _reply(self, status: HTTPStatus, body: bytes = b"", content_type: str = "text/plain",
               headers: Optional[Dict[str, str]] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        if url.path == "/":
            self._reply(HTTPStatus.OK, self.page.encode(), "text/html",
                        {"Content-Security-Policy": self.page_policy})
        elif url.path == "/api/stats":
            try:
                since = float(parse_qs(url.query).get("since", ["0"])[0])
            except ValueError:
                self._reply(HTTPStatus.BAD_REQUEST, b"since must be a number\n")
                return
            body = json.dumps(self.sampler.snapshot(since)).encode()
            self._reply(HTTPStatus.OK, body, "application/json")
        elif url.path == "/healthz":
            self._reply(HTTPStatus.OK, b"ok\n")
        else:
            self._reply(HTTPStatus.NOT_FOUND, b"not found\n")

    def do_POST(self) -> None:
        """``/api/phase`` takes ``{"phase": "scan_heavy"}`` from a load generator.

        Insisting on a JSON content type stops other websites from posting here through
        the visitor's browser: that would need a CORS preflight, which gets no answer.
        """
        if self.path != "/api/phase":
            self._reply(HTTPStatus.NOT_FOUND, b"not found\n")
            return
        if self.headers.get_content_type() != "application/json":
            self._reply(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, b"send application/json\n")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
            if not 0 <= length <= MAX_BODY:
                raise ValueError("bad length")
            phase = json.loads(self.rfile.read(length))["phase"]
            if not _PHASE_NAME.fullmatch(phase):
                raise ValueError("bad phase name")
        except (ValueError, KeyError, TypeError):
            self.close_connection = True
            self._reply(HTTPStatus.BAD_REQUEST, b'expected {"phase": "<name>"}\n')
            return
        self.sampler.report_phase(phase)
        self._reply(HTTPStatus.OK, b"ok\n")

    def log_message(self, format: str, *args: Any) -> None:
        """One line per poll per tab would bury everything else in the log."""


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True


class DashboardServer:
    """Serves the page and samples ``client`` in the background.

    ``client`` is a ``ClusterClient``; only ``stats()`` and ``ring.ownership()`` are used.
    """

    def __init__(self, client, host: str = "127.0.0.1", port: int = 8080,
                 interval: float = 1.0) -> None:
        self.sampler = Sampler(client)
        self._interval = interval
        self._stop = threading.Event()
        page = resources.files(__package__).joinpath("index.html").read_text(encoding="utf-8")
        handler = type("Handler", (_Handler,), {
            "sampler": self.sampler,
            "page": page,
            "page_policy": _content_security_policy(page),
        })
        self._http = _HTTPServer((host, port), handler)
        self._threads = [
            threading.Thread(target=self._sample_forever, name="dashboard-sampler", daemon=True),
            threading.Thread(target=self._http.serve_forever, kwargs={"poll_interval": 0.1},
                             name="dashboard-http", daemon=True),
        ]

    @property
    def port(self) -> int:
        return self._http.server_address[1]

    def report_phase(self, phase: Optional[str]) -> None:
        self.sampler.report_phase(phase)

    def start(self) -> None:
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._http.shutdown()
        self._http.server_close()
        self._threads[0].join()

    def _sample_forever(self) -> None:
        due = time.monotonic()
        while not self._stop.is_set():
            try:
                self.sampler.sample()
            except Exception:  # one odd reply must not freeze the dashboard for good
                log.exception("could not sample the cluster")
            due = max(due + self._interval, time.monotonic())
            self._stop.wait(due - time.monotonic())
