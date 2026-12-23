import asyncio
import os
import random
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import redis

from lecarcache import cli
from lecarcache.client import ClusterClient
from lecarcache.resp import MAX_BULK
from lecarcache.store import MemoryStore, RedisStore, StoreError

NODES = ["node-1", "node-2", "node-3"]


@pytest.fixture
def cluster(start_node):
    return {name: start_node(name, capacity=1000) for name in NODES}


@pytest.fixture
def make_client(clock):
    """Clients whose ``retry_after`` runs on the fake clock."""
    clients = []

    def build(nodes, **options):
        addresses = {name: getattr(node, "address", node) for name, node in nodes.items()}
        options.setdefault("timeout", 5)  # a busy machine must not look like a dead node
        clients.append(ClusterClient(addresses, clock=clock, **options))
        return clients[-1]

    yield build
    for client in clients:
        client.close()


def keys_on(node):
    async def scan():
        return {key.decode() async for key, _ in node.engine.store.scan()}

    return node.run(scan())


def key_owned_by(client, *order):
    """A key whose walk around the ring starts with these nodes."""
    return next(
        f"key:{i}"
        for i in range(10_000)
        if client.ring.owners(f"key:{i}", len(order)) == list(order)
    )


def test_keys_live_on_the_node_the_ring_names(cluster, make_client):
    client = make_client(cluster)
    keys = [f"key:{i}" for i in range(200)]
    assert all(client.set(key, key) for key in keys)
    assert all(client.get(key) == key.encode() for key in keys)
    for name, node in cluster.items():
        assert keys_on(node) == {key for key in keys if client.ring.node_for(key) == name}
        assert keys_on(node)


def test_set_get_delete(cluster, make_client):
    client = make_client(cluster)
    assert client.get("k") is None
    assert client.set("k", b"\x00\xff")
    assert client.get(b"k") == b"\x00\xff"
    assert client.delete("k")
    assert not client.delete("k")
    assert client.get("k") is None
    with pytest.raises(TypeError):
        client.set("k", {"a": 1})


def test_ttl_is_in_seconds(cluster, make_client, connect):
    client = make_client(cluster)
    client.set("k", "v", ttl=1.5)
    node = connect(cluster[client.ring.node_for("k")])
    assert 1000 < node.pttl("k") <= 1500
    client.set("k", "v")
    assert node.pttl("k") == -1
    with pytest.raises(ValueError):
        client.set("k", "v", ttl=0)


def test_get_or_load_calls_the_loader_once(cluster, make_client):
    client = make_client(cluster)
    calls = []

    def load():
        calls.append(1)
        return "caf\u00e9"

    assert client.get_or_load("k", load, ttl=60) == "caf\u00e9".encode()
    assert client.get_or_load("k", load, ttl=60) == "caf\u00e9".encode()
    assert len(calls) == 1
    assert client.get_or_load("absent", lambda: None) is None
    assert client.get("absent") is None


def test_replicas_receive_every_write(cluster, make_client):
    client = make_client(cluster, replicas=2)
    client.set("k", "v")
    owners = client.ring.owners("k", 2)
    assert {name for name, node in cluster.items() if "k" in keys_on(node)} == set(owners)
    client.delete("k")
    assert not any(keys_on(node) for node in cluster.values())


def test_a_dead_node_is_skipped_until_retry_after(cluster, make_client, start_node, clock):
    client = make_client(cluster, retry_after=2.0)
    key = key_owned_by(client, "node-1", "node-2")
    port = cluster["node-1"].node.port
    client.set(key, "v1")
    cluster["node-1"].stop()

    assert client.get(key) is None
    assert client.set(key, "v2")
    assert client.get(key) == b"v2"
    assert key in keys_on(cluster["node-2"])

    back = start_node("node-1", port=port)
    clock.advance(1.9)
    assert client.get(key) == b"v2"
    assert back.engine.stats()["gets"] == 0
    clock.advance(0.2)
    assert client.get(key) is None
    assert back.engine.stats()["gets"] == 1
    client.set(key, "v3")
    assert key in keys_on(back)


def test_two_replicas_still_serve_after_losing_the_primary(cluster, make_client):
    client = make_client(cluster, replicas=2)
    keys = [f"key:{i}" for i in range(100)]
    for key in keys:
        client.set(key, key)
    cluster["node-1"].stop()
    assert all(client.get(key) == key.encode() for key in keys)
    lost = [key for key in keys if "node-1" in client.ring.owners(key, 2)]
    for key in lost:
        client.set(key, "again")
    assert set(lost) <= keys_on(cluster["node-2"]) & keys_on(cluster["node-3"])


def test_a_total_outage_is_a_miss_not_an_exception(cluster, make_client):
    client = make_client(cluster)
    client.set("k", "v")
    for node in cluster.values():
        node.stop()
    assert client.get("k") is None
    assert client.set("k", "v") is False
    assert client.delete("k") is False
    assert client.get_or_load("k", lambda: "from the origin") == b"from the origin"
    assert client.stats() == dict.fromkeys(NODES)


def test_a_node_that_hangs_costs_one_timeout(make_client, start_node, clock):
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen(8)
        address = f"127.0.0.1:{silent.getsockname()[1]}"
        client = make_client({"node-1": address, "node-2": start_node("node-2")}, timeout=0.2)
        key = key_owned_by(client, "node-1")
        started = time.monotonic()
        assert client.set(key, "v")
        assert 0.15 < time.monotonic() - started < 1.5
        started = time.monotonic()
        assert all(client.get(key) == b"v" for _ in range(20))
        assert time.monotonic() - started < 2  # twenty timeouts would take four seconds


def test_only_one_caller_probes_a_node_that_may_be_back(make_client, clock):
    client = make_client({"node-1": "127.0.0.1:1"}, retry_after=2.0)
    assert client.get("k") is None
    clock.advance(2)
    assert [client._may_try("node-1") for _ in range(3)] == [True, False, False]


class BrokenStore(MemoryStore):
    async def put(self, *args, **kwargs):
        raise StoreError("connection refused")


def test_a_node_without_its_store_counts_as_down(start_node, make_client):
    nodes = {"node-1": start_node("node-1", make_store=BrokenStore), "node-2": start_node("node-2")}
    client = make_client(nodes)
    key = key_owned_by(client, "node-1")
    assert client.set(key, "v")
    assert client.get(key) == b"v"
    assert key in keys_on(nodes["node-2"])


def test_a_refused_command_is_raised_and_the_node_stays_up(cluster, make_client):
    client = make_client(cluster)
    with pytest.raises(redis.ResponseError, match="invalid expire time"):
        client.set("k", "v", ttl=9e15)
    assert client._down_until == {}


def test_an_oversized_value_is_not_cached_and_no_node_is_blamed(cluster, make_client):
    client = make_client(cluster)
    oversized = bytes(MAX_BULK + 1)
    assert client.set("k", oversized) is False
    assert client.get_or_load("k", lambda: oversized) == oversized
    assert client.get(oversized) is None
    assert client._down_until == {}
    assert client.set("k", bytes(MAX_BULK))


def test_stats_cover_every_node(cluster, make_client):
    client = make_client(cluster)
    client.set("k", "v")
    client.get("k")
    cluster["node-3"].stop()
    stats = client.stats()
    assert list(stats) == NODES
    assert stats["node-3"] is None
    assert sum(s["sets"] for s in stats.values() if s) == (client.ring.node_for("k") != "node-3")
    assert stats["node-1"]["node"] == "node-1"


def test_stats_notice_a_node_that_is_back(cluster, make_client, start_node):
    client = make_client(cluster)
    key = key_owned_by(client, "node-1")
    port = cluster["node-1"].node.port
    cluster["node-1"].stop()
    client.get(key)
    back = start_node("node-1", port=port)
    assert client.stats()["node-1"] is not None
    client.set(key, "v")
    assert key in keys_on(back)


def test_adding_and_removing_nodes(cluster, make_client, start_node):
    client = make_client(cluster)
    keys = [f"key:{i}" for i in range(200)]
    for key in keys:
        client.set(key, key)
    client.add_node("node-4", start_node("node-4").address)
    moved = {key for key in keys if client.ring.node_for(key) == "node-4"}
    assert moved and {key for key in keys if client.get(key) is None} == moved
    client.remove_node("node-4")
    assert all(client.get(key) == key.encode() for key in keys)
    with pytest.raises(ValueError):
        client.add_node("node-1", "127.0.0.1:1")
    assert client.get(keys[0]) == keys[0].encode()


class SlowStore(MemoryStore):
    """Holds every GET until the test lets it go."""

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    async def get(self, key):
        self.entered.set()
        while not self.release.is_set():
            await asyncio.sleep(0.005)
        return await super().get(key)


@pytest.mark.parametrize("disconnect", ["remove_node", "close"])
def test_a_call_in_progress_survives_its_node_being_removed(start_node, make_client, disconnect):
    node = start_node(make_store=SlowStore)
    client = make_client({"node-1": node})
    client.set("k", "v")
    outcome = []

    def read():
        try:
            outcome.append(client.get("k"))
        except Exception as error:
            outcome.append(error)

    reader = threading.Thread(target=read)
    reader.start()
    assert node.engine.store.entered.wait(5)
    if disconnect == "remove_node":
        client.remove_node("node-1")
    else:
        client.close()
    node.engine.store.release.set()
    reader.join()
    assert outcome == [b"v"]
    assert client.get("k") is None

    async def all_disconnected():
        while node.node._connections:
            await asyncio.sleep(0.005)

    node.run(asyncio.wait_for(all_disconnected(), 5))


def test_a_failure_of_the_old_node_is_not_held_against_its_replacement(start_node, make_client):
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen(8)
        silent.settimeout(5)
        address = f"127.0.0.1:{silent.getsockname()[1]}"
        client = make_client({"node-1": address}, timeout=0.3)
        reader = threading.Thread(target=client.get, args=("k",))
        reader.start()
        conn, _ = silent.accept()
        client.remove_node("node-1")
        client.add_node("node-1", start_node("node-1").address)
        reader.join()  # timed out waiting for the old node
        conn.close()
    assert client._down_until == {}
    assert client.set("k", "v")


def test_bad_configuration():
    for address in ("localhost", ":7001", "host:", "host:http"):
        with pytest.raises(ValueError):
            ClusterClient({"node-1": address})
    with pytest.raises(ValueError):
        ClusterClient({"node-1": "127.0.0.1:1"}, replicas=0)


NODE_SCRIPT = """
import asyncio, sys
from lecarcache.engine import CacheEngine
from lecarcache.policies.lru import LRUPolicy
from lecarcache.server import CacheNode
from lecarcache.store import MemoryStore

async def main():
    node = CacheNode(sys.argv[1], CacheEngine(1000, LRUPolicy(1000), MemoryStore()))
    await node.start()
    print(node.address, flush=True)
    await asyncio.Event().wait()

asyncio.run(main())
"""


@pytest.fixture
def node_processes():
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")}
    processes = {
        name: subprocess.Popen(
            [sys.executable, "-c", NODE_SCRIPT, name], env=env, stdout=subprocess.PIPE, text=True
        )
        for name in NODES
    }
    yield processes
    for process in processes.values():
        process.kill()
        process.wait()
        process.stdout.close()


def test_sigkill_during_traffic_never_reaches_the_callers(node_processes, make_client):
    addresses = {name: p.stdout.readline().strip() for name, p in node_processes.items()}
    client = make_client(addresses, replicas=2)
    keys = [f"key:{i}" for i in range(300)]
    for key in keys:
        assert client.set(key, key)
    failures = []
    served = []
    killed = threading.Event()

    def caller(seed):
        generator = random.Random(seed)
        after_kill = 0
        try:
            while after_kill < 100:
                after_kill += killed.is_set()
                key = generator.choice(keys)
                if client.get(key) != key.encode():
                    failures.append(key)
                if not client.set(key, key):
                    failures.append(key)
                served.append(key)
        except Exception as error:
            failures.append(error)

    threads = [threading.Thread(target=caller, args=(seed,)) for seed in range(6)]
    for thread in threads:
        thread.start()
    while len(served) < 200 and any(thread.is_alive() for thread in threads):
        time.sleep(0.001)
    os.kill(node_processes["node-1"].pid, signal.SIGKILL)
    killed.set()
    for thread in threads:
        thread.join()

    assert failures == []
    assert {name for name, stats in client.stats().items() if stats is None} == {"node-1"}


def test_the_client_can_be_used_as_a_context_manager(cluster):
    addresses = {name: node.address for name, node in cluster.items()}
    with ClusterClient(addresses) as client:
        assert client.set("k", "v")


@pytest.mark.redis
def test_a_node_reports_that_its_redis_died_and_that_it_came_back(
    start_node, make_client, private_redis, capsys
):
    node = start_node("node-1", make_store=lambda: RedisStore(private_redis.url, "node-1"))
    client = make_client({"node-1": node})

    def store_ok():
        return client.stats()["node-1"]["store_ok"]

    def wait_until(expected):
        deadline = time.monotonic() + 8
        while store_ok() is not expected:
            assert time.monotonic() < deadline
            time.sleep(0.05)

    assert store_ok()
    private_redis.stop()
    wait_until(False)
    # Asking for stats must not send traffic back to a node that cannot serve it.
    assert "node-1" in client._down_until
    assert cli.main(["stats", "--nodes", f"node-1={node.address}"]) == 1
    assert "its Redis does not answer" in capsys.readouterr().out

    private_redis.start()
    wait_until(True)
    assert cli.main(["stats", "--nodes", f"node-1={node.address}"]) == 0
