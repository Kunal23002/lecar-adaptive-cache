import asyncio
import json
import random

import pytest

from lecarcache.engine import CacheEngine
from lecarcache.policies import available_policies, make_policy
from lecarcache.store import MemoryStore, RedisStore, StoreError


async def stored(engine):
    return {key async for key, _ in engine.store.scan()}


async def assert_in_step(engine):
    """The store holds what the policy calls resident, once garbage is collected."""
    await engine.sweep()
    keys = await stored(engine)
    assert len(keys) == engine.size <= engine.capacity
    assert all(key in engine.policy for key in keys)


class FlakyStore(MemoryStore):
    """Fails on demand, either before or after the write has taken effect."""

    fail = None

    async def _maybe_fail(self, when):
        if self.fail == when:
            raise StoreError("down")

    async def get(self, key):
        await self._maybe_fail("before")
        return await super().get(key)

    async def put(self, *args, **kwargs):
        await self._maybe_fail("before")
        await super().put(*args, **kwargs)
        await self._maybe_fail("after")

    async def delete(self, *keys):
        await self._maybe_fail("before")
        await super().delete(*keys)
        await self._maybe_fail("after")

    async def clear(self):
        await self._maybe_fail("before")
        await super().clear()


class YieldingStore(MemoryStore):
    """Gives other tasks a turn inside every operation and records the fullest it got."""

    fullest = 0

    async def get(self, key):
        await asyncio.sleep(0)
        value = await super().get(key)
        await asyncio.sleep(0)
        return value

    async def put(self, *args, **kwargs):
        await asyncio.sleep(0)
        await super().put(*args, **kwargs)
        self.fullest = max(self.fullest, len(self))
        await asyncio.sleep(0)

    async def delete(self, *keys):
        await asyncio.sleep(0)
        await super().delete(*keys)


# Both stores


async def test_get_set_delete(make_engine):
    engine = make_engine()
    assert await engine.get(b"k") is None
    await engine.set(b"k", b"\x00v\r\n")
    assert await engine.get(b"k") == b"\x00v\r\n"
    await engine.set(b"k", b"v2")
    assert await engine.get(b"k") == b"v2"
    assert engine.size == 1
    assert await engine.delete(b"k", b"k", b"other") == 1
    assert await engine.get(b"k") is None
    await assert_in_step(engine)


async def test_a_full_cache_evicts_from_policy_and_store(make_engine):
    engine = make_engine(capacity=2)
    await engine.set(b"a", b"1")
    await engine.set(b"b", b"2")
    await engine.get(b"a")
    await engine.set(b"c", b"3")
    assert await stored(engine) == {b"a", b"c"}
    assert engine.stats()["evictions"] == 1
    await assert_in_step(engine)


async def test_a_key_expires_exactly_at_its_deadline(make_engine, clock):
    engine = make_engine()
    await engine.set(b"k", b"v", ttl_ms=60_000)
    clock.advance(59.5)
    assert await engine.get(b"k") == b"v"
    assert await engine.pttl(b"k") == 500
    clock.advance(0.5)
    assert await engine.get(b"k") is None
    assert not await engine.exists(b"k")
    assert await engine.pttl(b"k") == -2
    assert engine.stats()["expirations"] == 1
    assert engine.stats()["evictions"] == 0
    await assert_in_step(engine)


async def test_an_expired_key_gives_up_its_slot_before_a_live_key_is_evicted(make_engine, clock):
    engine = make_engine(capacity=2)
    await engine.set(b"live", b"1")
    await engine.set(b"short", b"2", ttl_ms=60_000)
    clock.advance(61)
    await engine.set(b"new", b"3")
    assert await stored(engine) == {b"live", b"new"}
    assert engine.stats()["evictions"] == 0


async def test_sweep_removes_only_what_is_due(make_engine, clock):
    engine = make_engine(capacity=5)
    await engine.set(b"a", b"1", ttl_ms=60_000)
    await engine.set(b"b", b"2", ttl_ms=120_000)
    await engine.set(b"c", b"3")
    assert await engine.sweep() == 0
    clock.advance(61)
    assert await engine.sweep() == 1
    assert await stored(engine) == {b"b", b"c"}


async def test_rewriting_a_key_replaces_its_deadline(make_engine, clock):
    engine = make_engine()
    await engine.set(b"longer", b"1", ttl_ms=60_000)
    await engine.set(b"longer", b"2", ttl_ms=600_000)
    await engine.set(b"forever", b"1", ttl_ms=60_000)
    await engine.set(b"forever", b"2")
    clock.advance(61)
    assert await engine.sweep() == 0
    assert await engine.pttl(b"longer") == 539_000
    assert await engine.pttl(b"forever") == -1


async def test_expire_and_persist(make_engine, clock):
    engine = make_engine()
    assert not await engine.expire(b"k", 60_000)
    assert not await engine.persist(b"k")
    await engine.set(b"k", b"v")
    assert not await engine.persist(b"k")
    assert await engine.expire(b"k", 60_000)
    assert await engine.pttl(b"k") == 60_000
    assert await engine.persist(b"k")
    clock.advance(61)
    assert await engine.get(b"k") == b"v"
    assert await engine.expire(b"k", 60_000)
    clock.advance(61)
    assert await engine.get(b"k") is None


async def test_expire_with_no_time_left_deletes(make_engine):
    engine = make_engine()
    await engine.set(b"k", b"v")
    assert await engine.expire(b"k", 0)
    assert not await engine.exists(b"k")
    assert not await engine.expire(b"k", -1)
    await assert_in_step(engine)


async def test_the_store_carries_the_expiry_too(make_engine):
    engine = make_engine()
    await engine.set(b"set", b"v", ttl_ms=60_000)
    await engine.set(b"expire", b"v")
    await engine.expire(b"expire", 60_000)
    await engine.set(b"persist", b"v", ttl_ms=60_000)
    await engine.persist(b"persist")
    ttls = {key: ttl_ms async for key, ttl_ms in engine.store.scan()}
    assert 50_000 < ttls[b"set"] <= 60_000
    assert 50_000 < ttls[b"expire"] <= 60_000
    assert ttls[b"persist"] is None


async def test_clear(make_engine, clock):
    engine = make_engine()
    await engine.set(b"a", b"1", ttl_ms=60_000)
    await engine.set(b"b", b"2")
    await engine.clear()
    assert engine.size == 0
    assert await stored(engine) == set()
    clock.advance(61)
    assert await engine.sweep() == 0


async def test_a_value_the_store_lost_is_a_miss(make_engine):
    engine = make_engine(capacity=2)
    await engine.set(b"a", b"1")
    await engine.set(b"b", b"2")
    await engine.store.delete(b"a")
    assert await engine.get(b"a") is None
    assert engine.size == 1
    assert engine.stats()["misses"] == 1
    await engine.set(b"c", b"3")
    assert engine.stats()["evictions"] == 0
    await assert_in_step(engine)


async def test_restore_adopts_values_and_expiry(make_engine, clock):
    first = make_engine()
    await first.set(b"a", b"1")
    await first.set(b"b", b"2", ttl_ms=60_000)
    second = make_engine()
    assert await second.restore() == 2
    assert await second.get(b"a") == b"1"
    assert await second.pttl(b"a") == -1
    assert 50_000 < await second.pttl(b"b") <= 60_000
    clock.advance(61)
    assert await second.get(b"b") is None
    await assert_in_step(second)


async def test_restore_into_a_smaller_cache_deletes_the_excess(make_engine):
    first = make_engine(capacity=10)
    for i in range(10):
        await first.set(b"%d" % i, b"v")
    second = make_engine(capacity=4)
    assert await second.restore() == 4
    assert second.stats()["evictions"] == 0
    await assert_in_step(second)


@pytest.mark.parametrize("policy", available_policies())
async def test_cache_aside_equals_the_policy_on_its_own(make_engine, policy):
    generator = random.Random(7)
    trace = [int(generator.paretovariate(0.8)) % 60 for _ in range(400)]
    engine = make_engine(capacity=8, policy=policy)
    alone = make_policy(policy, 8)
    for number in trace:
        key = b"%d" % number
        hit, _ = alone.request(key)
        value = await engine.get(key)
        assert (value is not None) == hit
        if value is None:
            await engine.set(key, b"v")
    stats = engine.stats()
    assert stats["hits"] + stats["misses"] == stats["gets"] == len(trace)
    assert stats["policy_stats"] == alone.stats()
    await assert_in_step(engine)


@pytest.mark.parametrize("policy", available_policies())
async def test_random_operations_keep_policy_and_store_in_step(make_engine, clock, policy):
    engine = make_engine(capacity=6, policy=policy)
    generator = random.Random(3)
    for step in range(300):
        key = b"%d" % generator.randrange(15)
        action = generator.randrange(8)
        if action <= 2:
            await engine.set(key, b"v", generator.choice([None, 60_000, 90_000]))
        elif action <= 4:
            await engine.get(key)
        elif action == 5:
            await engine.delete(key)
        elif action == 6:
            await engine.expire(key, 60_000)
        else:
            clock.advance(10)
        if step % 25 == 0:
            await assert_in_step(engine)
    await assert_in_step(engine)


# Memory only


async def test_expired_values_are_not_served_before_the_sweep(clock):
    engine = CacheEngine(2, make_policy("lru", 2), MemoryStore(clock), clock=clock)
    await engine.set(b"k", b"v", ttl_ms=1000)
    clock.advance(1)
    assert await engine.get(b"k") is None
    assert engine.size == 0


async def test_rewriting_expiry_does_not_grow_memory(clock):
    engine = CacheEngine(10, make_policy("lru", 10), MemoryStore(clock), clock=clock)
    for i in range(5000):
        await engine.set(b"%d" % (i % 10), b"v", ttl_ms=60_000 + i)
        assert len(engine._expiry_heap) <= 2 * 10 + 64
    clock.advance(66)
    assert await engine.sweep() == 10


@pytest.mark.parametrize("moment", ["before", "after"])
async def test_a_failed_write_leaves_nothing_behind(clock, moment):
    store = FlakyStore(clock)
    engine = CacheEngine(2, make_policy("lru", 2), store, clock=clock)
    await engine.set(b"a", b"1")
    await engine.set(b"b", b"2")
    store.fail = moment
    with pytest.raises(StoreError):
        await engine.set(b"new", b"3")
    store.fail = None
    assert await engine.get(b"new") is None
    assert not await engine.exists(b"new")
    assert await engine.get(b"b") == b"2"
    await assert_in_step(engine)
    assert await stored(engine) == {b"b"}


@pytest.mark.parametrize("moment", ["before", "after"])
async def test_a_failed_overwrite_never_serves_the_old_value(clock, moment):
    store = FlakyStore(clock)
    engine = CacheEngine(2, make_policy("lru", 2), store, clock=clock)
    await engine.set(b"k", b"old")
    store.fail = moment
    with pytest.raises(StoreError):
        await engine.set(b"k", b"new")
    store.fail = None
    assert await engine.get(b"k") is None
    await assert_in_step(engine)


async def test_a_failed_overwrite_drops_the_old_value_even_if_the_write_was_never_sent(clock):
    store = FlakyStore(clock)
    engine = CacheEngine(3, make_policy("lru", 3), store, clock=clock)
    for key in (b"deleted", b"k", b"bystander"):
        await engine.set(key, b"old")
    store.fail = "before"
    with pytest.raises(StoreError):
        await engine.delete(b"deleted")
    with pytest.raises(StoreError):  # raised by the delete still owed, before the write
        await engine.set(b"k", b"new")
    store.fail = None
    assert await engine.get(b"k") is None
    assert await engine.get(b"bystander") == b"old"
    await assert_in_step(engine)


async def test_an_outage_costs_at_most_one_resident_key(clock):
    store = FlakyStore(clock)
    engine = CacheEngine(5, make_policy("lru", 5), store, clock=clock)
    for i in range(5):
        await engine.set(b"%d" % i, b"v")
    store.fail = "before"
    for i in range(100):
        with pytest.raises(StoreError):
            await engine.set(b"new%d" % i, b"v")
    assert engine.size == 4
    assert len(engine._garbage) == 2
    store.fail = None
    await assert_in_step(engine)


async def test_a_failed_delete_or_clear_is_finished_later(clock):
    store = FlakyStore(clock)
    engine = CacheEngine(3, make_policy("lru", 3), store, clock=clock)
    for key in (b"a", b"b", b"c"):
        await engine.set(key, b"v")
    store.fail = "before"
    with pytest.raises(StoreError):
        await engine.delete(b"a")
    assert not await engine.exists(b"a")
    with pytest.raises(StoreError):
        await engine.clear()
    assert engine.size == 0
    store.fail = None
    await engine.set(b"a", b"again")
    assert await stored(engine) == {b"a"}


async def test_a_cancelled_write_leaves_policy_and_store_in_step(clock):
    engine = CacheEngine(2, make_policy("lru", 2), YieldingStore(clock), clock=clock)
    for turns in range(4):
        task = asyncio.create_task(engine.set(b"k%d" % turns, b"v"))
        for _ in range(turns):
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await assert_in_step(engine)


@pytest.mark.parametrize("policy", available_policies())
async def test_concurrent_callers_stay_within_capacity(clock, policy):
    store = YieldingStore(clock)
    engine = CacheEngine(10, make_policy(policy, 10), store, clock=clock)

    async def caller(seed):
        generator = random.Random(seed)
        for _ in range(60):
            key = b"%d" % generator.randrange(40)
            if await engine.get(key) is None:
                await engine.set(key, b"v")
            if generator.random() < 0.1:
                await engine.delete(key)

    await asyncio.gather(*(caller(seed) for seed in range(10)))
    assert store.fullest == 10
    await assert_in_step(engine)


async def test_stats_fields(clock):
    engine = CacheEngine(2, make_policy("lru", 2), MemoryStore(clock), clock=clock)
    assert engine.stats()["hit_ratio"] == 0.0
    for key in (b"a", b"b", b"c"):
        await engine.set(key, b"v")
    await engine.get(b"c")
    await engine.get(b"c")
    await engine.get(b"a")
    await engine.delete(b"b")
    expected = {
        "policy": "lru",
        "capacity": 2,
        "size": 1,
        "gets": 3,
        "hits": 2,
        "misses": 1,
        "hit_ratio": 2 / 3,
        "sets": 3,
        "evictions": 1,
        "expirations": 0,
        "deletes": 1,
        "policy_stats": {},
    }
    assert engine.stats() == expected
    json.dumps(engine.stats())
    engine.reset_stats()
    assert engine.stats()["gets"] == engine.stats()["sets"] == 0
    assert engine.size == 1


def test_an_engine_built_outside_the_event_loop_works_inside_it():
    engine = CacheEngine(1, make_policy("lru", 1), YieldingStore())

    async def contend():
        await asyncio.gather(*(engine.set(b"%d" % i, b"v") for i in range(5)))

    asyncio.run(contend())
    assert engine.size == 1


async def test_bad_arguments():
    with pytest.raises(ValueError):
        CacheEngine(2, make_policy("lru", 3), MemoryStore())
    engine = CacheEngine(2, make_policy("lru", 2), MemoryStore())
    with pytest.raises(ValueError):
        await engine.set(b"k", b"v", ttl_ms=0)


@pytest.mark.parametrize("namespace", ["", "a:b"])
def test_redis_namespace_must_be_unambiguous(namespace):
    with pytest.raises(ValueError):
        RedisStore("redis://127.0.0.1:1/0", namespace)


# Redis only


@pytest.mark.redis
async def test_redis_keys_are_namespaced_and_clear_spares_the_neighbours(
    redis_server, opened_stores
):
    names = ["node-1", "node-10", "node[1]", "node*"]
    stores = {name: RedisStore(redis_server.url, name) for name in names}
    opened_stores.extend(stores.values())
    redis_server.client.set("unrelated", "x")
    for name, store in stores.items():
        await store.put(b"k", name.encode(), None)
    assert redis_server.client.get("lecar:node-1:k") == b"node-1"
    for cleared in ("node*", "node[1]", "node-1"):
        await stores[cleared].clear()
        assert [key async for key, _ in stores[cleared].scan()] == []
    assert redis_server.client.get("lecar:node-10:k") == b"node-10"
    assert redis_server.client.get("unrelated") == b"x"


@pytest.mark.redis
async def test_redis_scan_covers_more_than_one_batch(redis_server, opened_stores):
    store = RedisStore(redis_server.url, "node-1")
    opened_stores.append(store)
    keys = {b"%d" % i for i in range(2500)}
    redis_server.client.mset({b"lecar:node-1:" + key: b"v" for key in keys})
    assert {key async for key, _ in store.scan()} == keys
    await store.delete(*keys)
    assert redis_server.client.dbsize() == 0


@pytest.mark.redis
async def test_redis_px_removes_a_key_even_if_the_node_is_gone(redis_server, opened_stores):
    store = RedisStore(redis_server.url, "node-1")
    opened_stores.append(store)
    await store.put(b"k", b"v", 30)
    for _ in range(100):
        if await store.get(b"k") is None:
            break
        await asyncio.sleep(0.01)
    assert redis_server.client.dbsize() == 0


async def test_an_unreachable_redis_raises_store_error(opened_stores):
    store = RedisStore("redis://127.0.0.1:1/0", "node-1")
    opened_stores.append(store)
    with pytest.raises(StoreError):
        await store.get(b"k")
    with pytest.raises(StoreError):
        await store.put(b"k", b"v", None, evict=b"old")
    with pytest.raises(StoreError):
        [key async for key, _ in store.scan()]
