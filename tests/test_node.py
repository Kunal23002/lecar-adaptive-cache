import asyncio
import json
import random
import socket
import threading
import time

import pytest
import redis

from lecarcache import server
from lecarcache.engine import CacheEngine
from lecarcache.policies import make_policy
from lecarcache.resp import MAX_BULK, encode
from lecarcache.server import CacheNode
from lecarcache.store import MemoryStore, RedisStore, StoreError


@pytest.fixture
def client(start_node, connect):
    return connect(start_node(capacity=5))


def talk(node, request):
    """Send raw bytes, half-close, and return everything the node says."""
    with socket.create_connection((node.node.host, node.node.port), timeout=5) as conn:
        conn.sendall(request)
        conn.shutdown(socket.SHUT_WR)
        chunks = iter(lambda: conn.recv(65536), b"")
        return b"".join(chunks)


# Driven by redis-py, which knows nothing about this project


def test_strings_round_trip(client):
    value = bytes(range(256)) * 300
    assert client.ping()
    assert client.echo("hello") == b"hello"
    assert client.get("k") is None
    assert client.set("k", value)
    assert client.get("k") == value
    assert client.exists("k", "k", "missing") == 2
    assert client.dbsize() == 1
    assert client.delete("k", "missing") == 1
    assert client.get("k") is None


def test_expiry_commands(client):
    client.set("ex", "v", ex=100)
    client.set("px", "v", px=100_000)
    client.set("none", "v")
    assert client.ttl("ex") == client.ttl("px") == 100
    assert 99_000 < client.pttl("ex") <= 100_000
    assert client.ttl("none") == client.pttl("none") == -1
    assert client.ttl("missing") == client.pttl("missing") == -2
    assert client.persist("ex") and client.ttl("ex") == -1
    assert client.expire("none", 50) and client.ttl("none") == 50
    assert client.pexpire("none", 70_000) and client.ttl("none") == 70
    assert not client.expire("missing", 50)
    assert client.expire("none", 0) and not client.exists("none")


def test_the_node_sweeps_expired_keys_without_being_asked(client):
    client.set("k", "v", px=20)
    deadline = time.monotonic() + 5
    while client.dbsize() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert client.dbsize() == 0


def test_flush_select_client_and_command(client):
    for flush in (client.flushdb, client.flushall):
        client.set("k", "v")
        assert flush()
        assert client.dbsize() == 0
    assert client.execute_command("SELECT", 0)
    with pytest.raises(redis.ResponseError, match="out of range"):
        client.execute_command("SELECT", 1)
    assert client.client_setname("me")
    assert client.execute_command("COMMAND DOCS") in ([], {})


def test_pipeline(client):
    pipeline = client.pipeline(transaction=False)
    for i in range(500):
        pipeline.set("k", i)
        pipeline.get("k")
    assert pipeline.execute()[1::2] == [b"%d" % i for i in range(500)]


def test_info_and_cache_stats(client):
    for i in range(7):
        client.set(i, "v")
    client.get(6)
    client.get(0)
    info = client.info()
    assert info["node_id"] == "node-1"
    assert (info["policy"], info["capacity"], info["size"]) == ("lru", 5, 5)
    assert (info["keyspace_hits"], info["keyspace_misses"], info["evicted_keys"]) == (1, 1, 2)
    assert info["connected_clients"] == 1

    stats = json.loads(client.execute_command("CACHE.STATS"))
    assert stats.pop("uptime_s") >= 0
    assert stats == {
        "node": "node-1",
        "store_ok": True,
        "policy": "lru",
        "capacity": 5,
        "size": 5,
        "gets": 2,
        "hits": 1,
        "misses": 1,
        "hit_ratio": 0.5,
        "sets": 7,
        "evictions": 2,
        "expirations": 0,
        "deletes": 0,
        "policy_stats": {},
    }
    client.execute_command("CACHE.RESETSTATS")
    stats = json.loads(client.execute_command("CACHE.STATS"))
    assert (stats["gets"], stats["sets"], stats["size"]) == (0, 0, 5)


@pytest.mark.parametrize(
    "command, message",
    [
        (["NOPE", "x"], "unknown command 'NOPE'"),
        (["GET"], "wrong number of arguments for 'get' command"),
        (["GET", "a", "b"], "wrong number of arguments"),
        (["SET", "k"], "wrong number of arguments"),
        (["SET", "k", "v", "NX"], "syntax error"),
        (["SET", "k", "v", "EX"], "syntax error"),
        (["SET", "k", "v", "EX", "soon"], "not an integer"),
        (["SET", "k", "v", "EX", "0"], "invalid expire time"),
        (["SET", "k", "v", "PX", "-5"], "invalid expire time"),
        (["SET", "k", "v", "EX", "9223372036854775807"], "invalid expire time"),
        (["EXPIRE", "k", "1.5"], "not an integer"),
        (["FLUSHALL", "NOW"], "syntax error"),
    ],
)
def test_misuse_gets_an_error_and_the_connection_survives(client, command, message):
    with client.client() as one_connection:
        with pytest.raises(redis.ResponseError, match=message):
            one_connection.execute_command(*command)
        assert one_connection.ping()
        assert one_connection.dbsize() == 0


# Raw sockets


def test_inline_pipelined_and_split_input(start_node):
    node = start_node()
    assert talk(node, b"PING\r\nset k v\r\nGET k\r\n") == b"+PONG\r\n+OK\r\n$1\r\nv\r\n"
    with socket.create_connection((node.node.host, node.node.port), timeout=5) as conn:
        for byte in encode([b"GET", b"k"]):
            conn.sendall(bytes([byte]))
        assert conn.recv(100) == b"$1\r\nv\r\n"


def test_a_protocol_error_is_reported_after_earlier_replies_then_the_connection_closes(start_node):
    node = start_node()
    reply = talk(node, b"PING\r\n*1\r\n:5\r\nPING\r\n")
    assert reply == b"+PONG\r\n-ERR Protocol error: expected '$', got ':'\r\n"
    oversized = b"*3\r\n$3\r\nSET\r\n$1\r\nk\r\n$%d\r\n" % (MAX_BULK + 1)
    assert talk(node, oversized) == b"-ERR Protocol error: invalid bulk length\r\n"
    assert talk(node, b"PING\r\n") == b"+PONG\r\n"


def test_quit_answers_then_ignores_the_rest(start_node):
    assert talk(start_node(), b"QUIT\r\nPING\r\n") == b"+OK\r\n"


def test_a_client_that_vanishes_mid_command_does_no_harm(start_node, connect):
    node = start_node()
    conn = socket.create_connection((node.node.host, node.node.port))
    conn.sendall(b"*3\r\n$3\r\nSET\r\n$1\r\nk\r\n$100\r\nabc")
    conn.close()
    assert connect(node).get("k") is None


def test_more_replies_than_fit_in_the_socket_buffers(start_node):
    node = start_node()
    value = b"x" * 100_000
    request = encode([b"SET", b"k", value]) + encode([b"GET", b"k"]) * 100
    assert talk(node, request) == b"+OK\r\n" + encode(value) * 100


# Concurrency, failure, restart


@pytest.mark.parametrize("policy", ["lru", "lecar"])
def test_concurrent_clients_never_push_a_node_past_capacity(start_node, connect, policy):
    node = start_node(capacity=20, policy=policy)
    sizes = []
    errors = []

    def work(seed):
        generator = random.Random(seed)
        client = connect(node)
        try:
            for _ in range(150):
                key = f"key:{generator.randrange(100)}"
                cached = client.get(key)
                if cached is None:
                    client.set(key, key, px=generator.choice([5, 50, 60_000]))
                elif cached != key.encode():
                    errors.append((key, cached))
                sizes.append(client.dbsize())
        except redis.RedisError as error:
            errors.append(error)

    threads = [threading.Thread(target=work, args=(seed,)) for seed in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(sizes) == 8 * 150 and max(sizes) <= 20

    async def compare():
        await node.engine.sweep()
        keys = {key async for key, _ in node.engine.store.scan()}
        return len(keys) == node.engine.size and all(key in node.engine.policy for key in keys)

    assert node.run(compare())


class BrokenStore(MemoryStore):
    broken = False

    async def get(self, key):
        if self.broken:
            raise StoreError("connection refused")
        return await super().get(key)

    async def put(self, *args, **kwargs):
        if self.broken:
            raise RuntimeError("a bug")
        await super().put(*args, **kwargs)


def test_a_store_failure_is_an_error_reply_and_service_resumes(start_node, connect):
    node = start_node(make_store=BrokenStore)
    client = connect(node)
    client.set("k", "v")
    node.engine.store.broken = True
    with pytest.raises(redis.ResponseError, match="store unavailable: connection refused"):
        client.get("k")
    with pytest.raises(redis.ResponseError, match="internal error"):
        client.set("other", "v")
    assert client.ping()
    node.engine.store.broken = False
    assert client.get("k") == b"v"


class SlowStore(MemoryStore):
    entered = None

    async def put(self, *args, **kwargs):
        self.entered.set()
        await asyncio.sleep(0.1)
        await super().put(*args, **kwargs)


def test_stop_finishes_the_command_in_progress_and_drops_idle_clients(start_node, connect):
    node = start_node(make_store=SlowStore)
    node.engine.store.entered = threading.Event()
    idle, busy = connect(node), connect(node)
    idle.ping()
    outcome = []
    writer = threading.Thread(target=lambda: outcome.append(busy.set("k", "v")))
    writer.start()
    assert node.engine.store.entered.wait(5)
    node.stop()
    writer.join()
    assert outcome == [True]
    with pytest.raises(redis.ConnectionError):
        idle.ping()


async def test_stop_ends_the_sweeper_even_if_its_cancellation_is_swallowed():
    deleting = asyncio.Event()

    class Store(MemoryStore):
        async def delete(self, *keys):
            async def send():
                await MemoryStore.delete(self, *keys)
                deleting.set()

            # redis-py sends like this. On Python 3.9 a cancel that arrives just
            # as send() finishes is lost.
            await asyncio.wait_for(send(), 1)

    node = CacheNode("node-1", CacheEngine(1, make_policy("lru", 1), Store()))
    await node.start()
    await node.engine.set(b"k", b"v", ttl_ms=1)
    await deleting.wait()
    stop = asyncio.ensure_future(node.stop())
    done, _ = await asyncio.wait([stop], timeout=2)
    node._sweeper.cancel()  # so that a failure here does not hang the test run
    assert done


MEGABYTE = b"x" * 1_000_000
BACKLOG = 8  # megabytes, more than the kernel buffers for one connection


async def request_backlog(node, high_water=None):
    """Ask for many large replies without reading any.

    Returns the client's socket and the node's transport for it, with replies
    waiting in the transport's buffer.
    """
    await node.start()
    await node.engine.set(b"k", MEGABYTE)
    conn = socket.socket()
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    conn.settimeout(5)
    conn.connect((node.host, node.port))
    while not node._connections:
        await asyncio.sleep(0.005)
    (writer,) = node._connections.values()
    writer.transport.set_write_buffer_limits(high=high_water)
    conn.sendall(encode([b"GET", b"k"]) * BACKLOG)
    while not writer.transport.get_write_buffer_size():
        await asyncio.sleep(0.005)
    return conn, writer.transport


async def test_stop_disconnects_a_client_that_never_reads(monkeypatch):
    monkeypatch.setattr(server, "STOP_GRACE", 0.1)
    node = CacheNode("node-1", CacheEngine(1, make_policy("lru", 1), MemoryStore()))
    conn, transport = await request_backlog(node)
    with conn:
        await asyncio.wait_for(node.stop(), 5)
        assert transport.get_write_buffer_size() == 0
        assert node._connections == {}
        assert asyncio.all_tasks() == {asyncio.current_task()}


async def test_stop_waits_until_a_slow_reader_has_its_replies():
    node = CacheNode("node-1", CacheEngine(1, make_policy("lru", 1), MemoryStore()))
    # A high-water mark above the backlog, so that the handler is done and idle
    # while its replies are still in the buffer.
    conn, transport = await request_backlog(node, high_water=2 * BACKLOG * len(MEGABYTE))
    while not node._idle or node.engine.stats()["gets"] < BACKLOG:
        await asyncio.sleep(0.005)
    received = []
    reader = threading.Thread(
        target=lambda: received.extend(iter(lambda: conn.recv(1 << 20), b""))
    )
    with conn:
        reader.start()
        await node.stop()
        # A process would exit here and take what is still in the buffer with it.
        assert transport.get_write_buffer_size() == 0
        await asyncio.get_running_loop().run_in_executor(None, reader.join)
    assert b"".join(received) == encode(MEGABYTE) * BACKLOG


async def test_a_node_that_cannot_listen_closes_its_store():
    class Store(MemoryStore):
        closed = False

        async def close(self):
            self.closed = True

    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        store = Store()
        engine = CacheEngine(1, make_policy("lru", 1), store)
        with pytest.raises(OSError):
            await CacheNode("node-1", engine, port=taken.getsockname()[1]).start()
        assert store.closed


async def test_stop_is_safe_before_start_and_twice():
    node = CacheNode("node-1", CacheEngine(1, make_policy("lru", 1), MemoryStore()))
    await node.stop()
    await node.stop()


@pytest.mark.redis
def test_warm_restart_from_redis(start_node, connect, redis_server):
    def make_store():
        return RedisStore(redis_server.url, "node-1")

    first = start_node(capacity=50, make_store=make_store)
    client = connect(first)
    for i in range(40):
        client.set(f"k{i}", i)
    client.set("timed", "v", ex=100)
    first.stop()

    second = start_node(capacity=50, make_store=make_store)
    client = connect(second)
    assert client.dbsize() == 41
    assert [client.get(f"k{i}") for i in range(40)] == [b"%d" % i for i in range(40)]
    assert 90 < client.ttl("timed") <= 100
    second.stop()

    smaller = start_node(capacity=10, make_store=make_store)
    assert connect(smaller).dbsize() == 10
    assert redis_server.client.dbsize() == 10


@pytest.mark.redis
def test_nodes_sharing_a_redis_keep_apart(start_node, connect, redis_server):
    clients = [
        connect(start_node(name, make_store=lambda name=name: RedisStore(redis_server.url, name)))
        for name in ("node-1", "node-2")
    ]
    for number, client in enumerate(clients):
        client.set("k", number)
    clients[0].flushall()
    assert clients[0].get("k") is None
    assert clients[1].get("k") == b"1"


@pytest.mark.redis
def test_a_node_survives_losing_redis(start_node, connect, private_redis):
    node = start_node(make_store=lambda: RedisStore(private_redis.url, "node-1"))
    client = connect(node)
    client.set("k", "v")
    private_redis.stop()
    for command in (["GET", "k"], ["SET", "new", "v"], ["DEL", "k"]):
        with pytest.raises(redis.ResponseError, match="store unavailable"):
            client.execute_command(*command)
    assert client.ping()
    assert client.get("never stored") is None

    private_redis.start()
    assert client.get("k") is None
    assert client.set("k", "v2")
    assert client.get("k") == b"v2"
