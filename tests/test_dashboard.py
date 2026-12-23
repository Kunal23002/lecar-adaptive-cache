"""The dashboard's sampling, its HTTP interface, and what its page is allowed to do."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import time
import urllib.error
import urllib.request

import pytest

from lecarcache.dashboard import DashboardServer, Sampler
from lecarcache.ring import HashRing


class FakeCluster:
    """Stands in for ClusterClient: replies are whatever the test puts in ``replies``."""

    def __init__(self, *node_ids):
        self.ring = HashRing(node_ids)
        self.replies = {node_id: node_stats() for node_id in node_ids}

    def stats(self):
        return dict(self.replies)


def node_stats(gets=0, hits=0, w_lru=0.5, **more):
    return {"policy": "lecar", "capacity": 10, "size": 4, "gets": gets, "hits": hits,
            "misses": gets - hits, "hit_ratio": hits / gets if gets else 0.0, "sets": 0,
            "evictions": 0, "expirations": 0, "deletes": 0, "uptime_s": 1.0, "node": "x",
            "policy_stats": {"w_lru": w_lru, "w_lfu": 1 - w_lru}, **more}


@pytest.fixture
def world():
    """A two-node cluster and a sampler whose clock the test moves by hand."""

    class World:
        now = 1_000.0
        cluster = FakeCluster("a", "b")

        def tick(self, seconds=1.0, **replies):
            self.now += seconds
            self.cluster.replies.update(replies)
            self.sampler.sample()
            return self.sampler.snapshot()

    world = World()
    world.sampler = Sampler(world.cluster, clock=lambda: world.now)
    world.sampler.sample()
    return world


def test_rates_come_from_what_changed_since_the_last_sample(world):
    before = world.tick(a=node_stats(gets=1_000, hits=900))
    assert before["cluster"]["hit_ratio"] == 0.9
    for _ in range(5):  # nothing new for as long as the trailing window
        quiet = world.tick()
    assert quiet["cluster"]["hit_ratio"] is None
    assert quiet["cluster"]["reads_per_s"] == 0

    after = world.tick(a=node_stats(gets=1_100, hits=925, evictions=50),
                       b=node_stats(gets=100, hits=25))
    assert after["cluster"]["hit_ratio"] == 0.25
    assert after["cluster"]["reads_per_s"] == 200 / 5
    assert after["cluster"]["evictions_per_s"] == 50 / 5


def test_counters_found_running_are_not_taken_for_new_traffic():
    cluster = FakeCluster("a")
    cluster.replies["a"] = node_stats(gets=5_000, hits=5_000)
    sampler = Sampler(cluster, clock=lambda: 1.0)
    sampler.sample()
    assert sampler.snapshot()["cluster"]["hit_ratio"] is None


def test_a_restarted_node_does_not_count_backwards(world):
    world.tick(a=node_stats(gets=1_000, hits=1_000))
    for _ in range(5):
        world.tick()
    latest = world.tick(a=node_stats(gets=10, hits=5))
    assert latest["cluster"]["hit_ratio"] == 0.5


def test_a_node_that_is_down_keeps_its_last_numbers_but_leaves_the_totals(world):
    world.tick(b=node_stats(size=9))
    latest = world.tick(b=None)
    a, b = latest["nodes"]
    assert (a["up"], b["up"]) == (True, False)
    assert b["size"] == 9
    assert latest["cluster"]["size"] == a["size"]
    assert latest["samples"][-1]["w_lru"] == {"a": 0.5, "b": None}


def test_a_node_never_seen_is_listed_as_down():
    cluster = FakeCluster("a")
    cluster.replies["a"] = None
    sampler = Sampler(cluster)
    sampler.sample()
    assert sampler.snapshot()["nodes"] == [{"id": "a", "up": False, "store_down": False, "ring_share": 1.0}]


def test_policies_without_weights_have_none(world):
    latest = world.tick(a={**node_stats(), "policy": "lru", "policy_stats": {}})
    assert latest["nodes"][0]["w_lru"] is None


def test_ring_shares_add_up(world):
    assert sum(node["ring_share"] for node in world.tick()["nodes"]) == pytest.approx(1.0)


def test_a_phase_lasts_only_while_it_is_repeated(world):
    world.sampler.report_phase("bursty")
    assert world.tick()["phase"] == "bursty"
    assert world.tick(seconds=10)["phase"] is None


def test_since_returns_only_newer_samples(world):
    first = world.tick()["samples"][-1]["t"]
    world.tick()
    world.tick()
    assert [s["t"] for s in world.sampler.snapshot(first)["samples"]] == [first + 1, first + 2]


@pytest.fixture
def server():
    dashboard = DashboardServer(FakeCluster("a", "<img src=x>"), port=0, interval=0.02)
    dashboard.start()
    yield dashboard
    dashboard.stop()


def wait_until(condition):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def fetch(server, path, body=None, content_type="application/json"):
    headers = {} if body is None else {"Content-Type": content_type}
    request = urllib.request.Request(f"http://127.0.0.1:{server.port}{path}", body, headers)
    try:
        with urllib.request.urlopen(request, timeout=5) as reply:
            return reply.status, reply.headers, reply.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read().decode()


def test_stats_over_http(server):
    status, headers, body = fetch(server, "/api/stats")
    assert status == 200 and headers.get_content_type() == "application/json"
    assert set(json.loads(body)) == {"t", "phase", "cluster", "nodes", "samples"}
    assert fetch(server, "/api/stats?since=soon")[0] == 400
    assert fetch(server, "/api/stats?since=99999999999")[0] == 200


def test_other_paths(server):
    assert fetch(server, "/healthz")[0] == 200
    assert fetch(server, "/../server.py")[0] == 404
    assert fetch(server, "/api/stats", b"{}")[0] == 404


def test_phase_can_be_posted(server):
    assert fetch(server, "/api/phase", b'{"phase": "scan_heavy"}')[0] == 200
    server.sampler.sample()
    assert server.sampler.snapshot()["phase"] == "scan_heavy"


BAD_PHASES = {
    "empty": b"",
    "not json": b"{",
    "a list": b"[]",
    "no phase": b"{}",
    "a number": b'{"phase": 3}',
    "null": b'{"phase": null}',
    "markup": b'{"phase": "<b>"}',
    "too long a name": b'{"phase": "' + b"a" * 33 + b'"}',
    "too long a body": b'{"phase": "ok", "pad": "' + b"a" * 2000 + b'"}',
}


@pytest.mark.parametrize("body", BAD_PHASES.values(), ids=BAD_PHASES.keys())
def test_bad_phases_are_refused(server, body):
    assert fetch(server, "/api/phase", body)[0] == 400
    assert server.sampler.snapshot()["phase"] is None


def test_other_websites_cannot_post_a_phase(server):
    """A form or a no-cors fetch can only send these types without a preflight."""
    for content_type in ("text/plain", "application/x-www-form-urlencoded"):
        assert fetch(server, "/api/phase", b'{"phase": "x"}', content_type)[0] == 415


def test_listens_on_localhost_by_default(server):
    assert server._http.server_address[0] == "127.0.0.1"


def test_a_failed_sample_does_not_stop_the_next_one(caplog):
    cluster = FakeCluster("a")
    good, cluster.stats = cluster.stats, lambda: {"a": {"nonsense": True}}
    dashboard = DashboardServer(cluster, port=0, interval=0.01)
    dashboard.start()
    try:
        wait_until(lambda: caplog.records)
        assert dashboard.sampler.snapshot()["t"] is None
        cluster.stats = good
        wait_until(lambda: dashboard.sampler.snapshot()["t"] is not None)
    finally:
        dashboard.stop()


def test_the_page_can_run_only_its_own_script(server):
    _, headers, page = fetch(server, "/")
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", page, re.DOTALL)
    assert len(scripts) == 1
    digest = base64.b64encode(hashlib.sha256(scripts[0].encode()).digest()).decode()
    policy = headers["Content-Security-Policy"]
    assert f"script-src 'sha256-{digest}'" in policy
    assert "default-src 'none'" in policy


def test_the_page_can_hide_what_does_not_apply(server):
    """A class that sets ``display`` beats the browser's own rule for ``hidden``."""
    page = fetch(server, "/")[2]
    assert re.search(r"\[hidden\]\s*{\s*display:\s*none\s*!important", page)


def test_the_page_never_builds_markup_from_data_or_loads_anything_remote(server):
    page = fetch(server, "/")[2]
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(",
                  "DOMParser"):
        assert risky not in page
    remote = set(re.findall(r"https?://[^\s\"']+", page))
    assert remote == {"http://www.w3.org/2000/svg"}


def test_a_node_without_its_redis_is_not_shown_as_up(world):
    nodes = {node["id"]: node for node in world.tick(a=node_stats(store_ok=False))["nodes"]}
    assert (nodes["a"]["up"], nodes["a"]["store_down"]) == (False, True)
    assert (nodes["b"]["up"], nodes["b"]["store_down"]) == (True, False)
