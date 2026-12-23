"""One node's cache: an eviction policy, a value store and expiry times, in step."""

from __future__ import annotations

import asyncio
import heapq
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .policies.base import EvictionPolicy
from .store import Store


class CacheEngine:
    """Bounded key-value cache.

    Between operations the store holds exactly the keys the policy calls
    resident, plus any in ``_garbage``: keys the policy has already forgotten
    whose stored copies still have to be deleted. Garbage is never served, and
    every write deletes it before adding anything. A failing store therefore
    cannot leave behind values that nobody tracks.

    A GET miss leaves the policy alone and the SET that follows admits the key,
    so one cache-aside lookup is one request in the trace simulator.
    """

    def __init__(
        self,
        capacity: int,
        policy: EvictionPolicy,
        store: Store,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if policy.capacity != capacity:
            raise ValueError(f"policy capacity is {policy.capacity}, engine capacity is {capacity}")
        self.capacity = capacity
        self.policy = policy
        self.store = store
        self._clock = clock
        self._deadlines: Dict[bytes, Optional[float]] = {}  # one entry per resident key
        self._expiry_heap: List[Tuple[float, bytes]] = []  # may hold superseded deadlines
        self._garbage: Set[bytes] = set()
        self._lock: Optional[asyncio.Lock] = None
        self.reset_stats()

    @property
    def size(self) -> int:
        """Resident keys, counting any that expired since the last operation."""
        return len(self.policy)

    async def get(self, key: bytes) -> Optional[bytes]:
        async with self._exclusive():
            self._drop_due()
            value = await self.store.get(key) if key in self.policy else None
            if value is None:
                if key in self.policy:  # the store lost it, e.g. Redis restarted
                    self._drop(key)
                self._misses += 1
                return None
            self.policy.touch(key)
            self._hits += 1
            return value

    async def set(self, key: bytes, value: bytes, ttl_ms: Optional[int] = None) -> None:
        if ttl_ms is not None and ttl_ms <= 0:
            raise ValueError("ttl_ms must be positive")
        async with self._exclusive():
            # Expired keys go first so that none of them costs a live key its slot.
            self._drop_due()
            victim = None
            try:
                await self._collect_garbage()
                if key in self.policy:
                    self.policy.touch(key)
                else:
                    victim = self.policy.admit(key)
                    if victim is not None:
                        del self._deadlines[victim]
                        self._evictions += 1
                # Read before the write is sent, so Redis never expires a key first.
                deadline = self._deadline(ttl_ms)
                await self.store.put(key, value, ttl_ms, evict=victim)
            except BaseException:  # cancellation too: the write may or may not have landed
                # The caller has a newer value, so the old one must not be served either.
                if key in self.policy:
                    self._drop(key)
                if victim is not None:
                    self._garbage.add(victim)
                raise
            self._set_deadline(key, deadline)
            self._sets += 1

    async def delete(self, *keys: bytes) -> int:
        async with self._exclusive():
            self._drop_due()
            found = {key for key in keys if key in self.policy}
            for key in found:
                self._drop(key)
            self._deletes += len(found)
            await self._collect_garbage()
            return len(found)

    async def exists(self, key: bytes) -> bool:
        async with self._exclusive():
            self._drop_due()
            return key in self.policy

    async def expire(self, key: bytes, ttl_ms: int) -> bool:
        """Set the time to live. As in Redis, zero or less deletes the key."""
        if ttl_ms <= 0:
            return await self.delete(key) == 1
        async with self._exclusive():
            self._drop_due()
            if key not in self.policy:
                return False
            deadline = self._deadline(ttl_ms)
            await self.store.set_ttl(key, ttl_ms)
            self._set_deadline(key, deadline)
            return True

    async def persist(self, key: bytes) -> bool:
        """Remove the expiry. False if the key is missing or has none."""
        async with self._exclusive():
            self._drop_due()
            if self._deadlines.get(key) is None:
                return False
            await self.store.set_ttl(key, None)
            self._set_deadline(key, None)
            return True

    async def pttl(self, key: bytes) -> int:
        """Milliseconds left, -1 without an expiry, -2 if the key is missing."""
        async with self._exclusive():
            self._drop_due()
            if key not in self.policy:
                return -2
            deadline = self._deadlines[key]
            if deadline is None:
                return -1
            return max(1, round((deadline - self._clock()) * 1000))

    async def sweep(self) -> int:
        """Delete everything that is due and return how many keys that was."""
        async with self._exclusive():
            dropped = self._drop_due()
            await self._collect_garbage()
            return dropped

    async def clear(self) -> None:
        """Drop every key. What the policy has learned stays."""
        async with self._exclusive():
            for key in list(self._deadlines):
                self._drop(key)
            self._expiry_heap.clear()
            await self.store.clear()
            self._garbage.clear()

    async def restore(self) -> int:
        """Adopt what a previous run left in the store, for a warm restart.

        Keys come back in the store's order because recency and frequency were
        only ever in memory. Whatever exceeds the capacity is deleted.
        """
        async with self._exclusive():
            await self._collect_garbage()
            restored = 0
            async for key, ttl_ms in self.store.scan():
                if key in self.policy:
                    continue
                if len(self.policy) >= self.capacity:
                    self._garbage.add(key)
                    continue
                self.policy.admit(key)
                self._set_deadline(key, self._deadline(ttl_ms))
                restored += 1
            await self._collect_garbage()
            return restored

    def stats(self) -> Dict[str, Any]:
        gets = self._hits + self._misses
        return {
            "policy": self.policy.name,
            "capacity": self.capacity,
            "size": self.size,
            "gets": gets,
            "hits": self._hits,
            "misses": self._misses,
            "hit_ratio": self._hits / gets if gets else 0.0,
            "sets": self._sets,
            "evictions": self._evictions,
            "expirations": self._expirations,
            "deletes": self._deletes,
            "policy_stats": self.policy.stats(),
        }

    def reset_stats(self) -> None:
        """Zero the engine's counters. The policy's own numbers are its state."""
        self._hits = self._misses = self._sets = 0
        self._evictions = self._expirations = self._deletes = 0

    def _exclusive(self) -> asyncio.Lock:
        # Python 3.9 ties a Lock to the event loop current when it is created,
        # and an engine is often built before its loop is running.
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def _deadline(self, ttl_ms: Optional[int]) -> Optional[float]:
        return None if ttl_ms is None else self._clock() + ttl_ms / 1000

    def _set_deadline(self, key: bytes, deadline: Optional[float]) -> None:
        self._deadlines[key] = deadline
        if deadline is None:
            return
        heapq.heappush(self._expiry_heap, (deadline, key))
        if len(self._expiry_heap) > 2 * len(self._deadlines) + 64:
            # Every rewritten TTL leaves its old entry behind.
            self._expiry_heap = [(d, k) for k, d in self._deadlines.items() if d is not None]
            heapq.heapify(self._expiry_heap)

    def _drop_due(self) -> int:
        now = self._clock()
        dropped = 0
        while self._expiry_heap and self._expiry_heap[0][0] <= now:
            deadline, key = heapq.heappop(self._expiry_heap)
            if self._deadlines.get(key) == deadline:
                self._drop(key)
                dropped += 1
        self._expirations += dropped
        return dropped

    def _drop(self, key: bytes) -> None:
        self.policy.remove(key)
        self._deadlines.pop(key, None)
        self._garbage.add(key)

    async def _collect_garbage(self) -> None:
        if self._garbage:
            await self.store.delete(*self._garbage)
            self._garbage.clear()
