"""Where a node keeps its values: in process memory, or in Redis.

Stores never decide what to evict or when a key has expired. The engine does
that, and a store only has to do what it is told or raise.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import AsyncIterator, Callable, Dict, Iterator, Optional, Protocol, Tuple

import redis.asyncio
from redis.exceptions import RedisError

_BATCH = 1000


class StoreError(Exception):
    """The backing store failed. Whether the operation took effect is unknown."""


class Store(Protocol):
    async def get(self, key: bytes) -> Optional[bytes]:
        ...

    async def put(
        self,
        key: bytes,
        value: bytes,
        ttl_ms: Optional[int],
        evict: Optional[bytes] = None,
    ) -> None:
        """Write ``key`` and delete ``evict`` as one step."""

    async def delete(self, *keys: bytes) -> None:
        ...

    async def set_ttl(self, key: bytes, ttl_ms: Optional[int]) -> None:
        """Replace the expiry of ``key``; None removes it."""

    def scan(self) -> AsyncIterator[Tuple[bytes, Optional[int]]]:
        """Yield ``(key, ttl_ms)`` for every stored key. A key may appear twice."""

    async def clear(self) -> None:
        ...

    async def ping(self) -> None:
        """Raise StoreError if the store cannot serve requests."""

    async def close(self) -> None:
        ...


class MemoryStore:
    """A dict. Deadlines are kept only so that ``scan`` can report them."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._items: Dict[bytes, Tuple[bytes, Optional[float]]] = {}

    def __len__(self) -> int:
        return len(self._items)

    def _deadline(self, ttl_ms: Optional[int]) -> Optional[float]:
        return None if ttl_ms is None else self._clock() + ttl_ms / 1000

    async def get(self, key: bytes) -> Optional[bytes]:
        item = self._items.get(key)
        return None if item is None else item[0]

    async def put(
        self,
        key: bytes,
        value: bytes,
        ttl_ms: Optional[int],
        evict: Optional[bytes] = None,
    ) -> None:
        if evict is not None:
            self._items.pop(evict, None)
        self._items[key] = (value, self._deadline(ttl_ms))

    async def delete(self, *keys: bytes) -> None:
        for key in keys:
            self._items.pop(key, None)

    async def set_ttl(self, key: bytes, ttl_ms: Optional[int]) -> None:
        if key in self._items:
            self._items[key] = (self._items[key][0], self._deadline(ttl_ms))

    async def scan(self) -> AsyncIterator[Tuple[bytes, Optional[int]]]:
        now = self._clock()
        for key, (_, deadline) in list(self._items.items()):
            if deadline is None:
                yield key, None
            elif deadline > now:
                yield key, int((deadline - now) * 1000)

    async def clear(self) -> None:
        self._items.clear()

    async def ping(self) -> None:
        pass

    async def close(self) -> None:
        pass


class RedisStore:
    """Values in Redis under ``lecar:<namespace>:``, so they outlive the node.

    The namespace is the node id. Several nodes can share one Redis, and none
    of them can touch another's keys.
    """

    def __init__(self, url: str, namespace: str, timeout: float = 1.0) -> None:
        if not namespace or ":" in namespace:
            # "a" would otherwise own the keys of a node called "a:b".
            raise ValueError(f"namespace must be non-empty and contain no ':', got {namespace!r}")
        self._prefix = f"lecar:{namespace}:".encode()
        # The engine waits for the store while holding its lock, so a Redis that
        # hangs must turn into an error instead of stalling the node.
        self._redis = redis.asyncio.Redis.from_url(
            url, socket_timeout=timeout, socket_connect_timeout=timeout
        )

    async def get(self, key: bytes) -> Optional[bytes]:
        with _store_errors():
            return await self._redis.get(self._prefix + key)

    async def put(
        self,
        key: bytes,
        value: bytes,
        ttl_ms: Optional[int],
        evict: Optional[bytes] = None,
    ) -> None:
        with _store_errors():
            if evict is None:
                await self._redis.set(self._prefix + key, value, px=ttl_ms)
                return
            async with self._redis.pipeline(transaction=True) as transaction:
                transaction.set(self._prefix + key, value, px=ttl_ms)
                transaction.delete(self._prefix + evict)
                await transaction.execute()

    async def delete(self, *keys: bytes) -> None:
        with _store_errors():
            for start in range(0, len(keys), _BATCH):
                batch = keys[start : start + _BATCH]
                await self._redis.delete(*(self._prefix + key for key in batch))

    async def set_ttl(self, key: bytes, ttl_ms: Optional[int]) -> None:
        with _store_errors():
            if ttl_ms is None:
                await self._redis.persist(self._prefix + key)
            else:
                await self._redis.pexpire(self._prefix + key, ttl_ms)

    async def scan(self) -> AsyncIterator[Tuple[bytes, Optional[int]]]:
        cursor = None
        while cursor != 0:
            with _store_errors():
                cursor, names = await self._scan_batch(cursor or 0)
                async with self._redis.pipeline(transaction=False) as pipeline:
                    for name in names:
                        pipeline.pttl(name)
                    ttls = await pipeline.execute()
            for name, ttl_ms in zip(names, ttls):
                if ttl_ms != -2:  # -2: expired since the SCAN reply
                    yield name[len(self._prefix) :], None if ttl_ms == -1 else ttl_ms

    async def clear(self) -> None:
        with _store_errors():
            cursor = None
            while cursor != 0:
                cursor, names = await self._scan_batch(cursor or 0)
                if names:
                    await self._redis.delete(*names)

    async def ping(self) -> None:
        with _store_errors():
            await self._redis.ping()

    async def close(self) -> None:
        await self._redis.aclose()

    async def _scan_batch(self, cursor: int):
        return await self._redis.scan(cursor, match=_glob_escape(self._prefix) + b"*", count=_BATCH)


@contextmanager
def _store_errors() -> Iterator[None]:
    try:
        yield
    except (RedisError, OSError) as error:
        raise StoreError(f"{type(error).__name__}: {error}") from error


def _glob_escape(prefix: bytes) -> bytes:
    """A node id such as ``cache[1]`` must match itself, not act as a pattern."""
    return b"".join(b"\\" + bytes([c]) if c in b"*?[]\\" else bytes([c]) for c in prefix)
