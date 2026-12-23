"""Shared fixtures: a private Redis, stores, and nodes running on real sockets."""

from __future__ import annotations

import asyncio
import inspect
import os
import shutil
import socket
import subprocess
import threading
import time

import pytest
import redis

from lecarcache.engine import CacheEngine
from lecarcache.policies import make_policy
from lecarcache.server import CacheNode
from lecarcache.store import MemoryStore, RedisStore


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    """Run ``async def`` tests without needing an asyncio plugin."""
    if not inspect.iscoroutinefunction(pyfuncitem.obj):
        return None
    names = inspect.signature(pyfuncitem.obj).parameters
    arguments = {name: pyfuncitem.funcargs[name] for name in names}

    async def run():
        try:
            await pyfuncitem.obj(**arguments)
        finally:
            for store in pyfuncitem.funcargs.get("opened_stores", ()):
                await store.close()

    asyncio.run(run())
    return True


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return FakeClock()


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class RedisServer:
    """A throwaway redis-server without persistence. It can be stopped and started again."""

    def __init__(self, binary, directory):
        self.port = free_port()
        self.url = f"redis://127.0.0.1:{self.port}/0"
        self.client = redis.Redis(port=self.port)
        self._command = [binary, "--port", str(self.port), "--bind", "127.0.0.1"]
        self._command += ["--save", "", "--appendonly", "no", "--dir", str(directory)]
        self.start()

    def start(self):
        self._process = subprocess.Popen(self._command, stdout=subprocess.DEVNULL)
        for _ in range(100):
            try:
                self.client.ping()
                return
            except redis.ConnectionError:
                time.sleep(0.05)
        self.stop()
        raise RuntimeError("redis-server did not start")

    def stop(self):
        self.client.close()
        self._process.terminate()
        self._process.wait(timeout=5)


@pytest.fixture(scope="session")
def redis_binary():
    binary = os.environ.get("REDIS_SERVER") or shutil.which("redis-server")
    if not binary or not os.access(binary, os.X_OK):
        pytest.skip("no redis-server on PATH or in $REDIS_SERVER")
    return binary


@pytest.fixture(scope="session")
def shared_redis(redis_binary, tmp_path_factory):
    server = RedisServer(redis_binary, tmp_path_factory.mktemp("redis"))
    yield server
    server.stop()


@pytest.fixture
def redis_server(shared_redis):
    """The shared Redis, emptied for this test."""
    shared_redis.client.flushall()
    return shared_redis


@pytest.fixture
def private_redis(redis_binary, tmp_path):
    """A Redis of the test's own, for tests that stop it."""
    server = RedisServer(redis_binary, tmp_path)
    yield server
    server.stop()


@pytest.fixture
def opened_stores():
    """Stores that the test runner closes inside the test's own event loop."""
    return []


@pytest.fixture(params=["memory", pytest.param("redis", marks=pytest.mark.redis)])
def make_store(request, clock, opened_stores):
    """Open the same data again and again: a dict first, then a Redis namespace."""
    if request.param == "memory":
        memory = MemoryStore(clock)
        return lambda: memory
    url = request.getfixturevalue("redis_server").url

    def build():
        store = RedisStore(url, "node-1")
        opened_stores.append(store)
        return store

    return build


@pytest.fixture
def make_engine(make_store, clock):
    """Build engines over the same underlying data, as a restarted node would."""

    def build(capacity=3, policy="lru", store=None):
        return CacheEngine(
            capacity, make_policy(policy, capacity), store or make_store(), clock=clock
        )

    return build


class RunningNode:
    """A CacheNode on its own event loop in a background thread."""

    def __init__(self, node_id, capacity, policy, port, make_store):
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

        async def start():
            engine = CacheEngine(capacity, make_policy(policy, capacity), make_store())
            node = CacheNode(node_id, engine, port=port)
            await node.start()
            return node

        try:
            self.node = self.run(start())
        except BaseException:
            self._stop_loop()
            raise
        self.running = True

    @property
    def engine(self):
        return self.node.engine

    @property
    def address(self):
        return self.node.address

    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _stop_loop(self):
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        self._loop.close()

    def run(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result(timeout=10)

    def stop(self):
        if self.running:
            self.running = False
            self.run(self.node.stop())
            self._stop_loop()


@pytest.fixture
def start_node():
    """Start nodes on real sockets; whatever is still running is stopped at the end."""
    nodes = []

    def start(node_id="node-1", capacity=100, policy="lru", port=0, make_store=MemoryStore):
        node = RunningNode(node_id, capacity, policy, port, make_store)
        nodes.append(node)
        return node

    yield start
    for node in nodes:
        node.stop()


@pytest.fixture
def connect():
    """Open stock redis-py clients; all are closed at the end."""
    clients = []

    def open_client(node):
        client = redis.Redis(host=node.node.host, port=node.node.port, socket_timeout=5)
        clients.append(client)
        return client

    yield open_client
    for client in clients:
        client.close()
