"""Client for a cluster of cache nodes.

The nodes do not know about each other. Every client places keys with the same
hash ring, so they all agree on where a key lives without a coordinator.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Tuple, Union

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from .resp import MAX_BULK
from .ring import HashRing

Text = Union[str, bytes]

_FAILED = object()


class ClusterClient:
    """Thread-safe cache client that treats an outage as a miss.

    A node that does not answer is left alone for ``retry_after`` seconds and
    its keys go to the next node on the ring. If no node answers, ``get``
    returns None and ``set`` returns False.

    Failover can serve stale data: a node that comes back with its old values
    (warm restart from Redis) has missed every write made while it was away. Set
    a TTL to bound how long such a value can live.
    """

    def __init__(
        self,
        nodes: Mapping[str, str],
        replicas: int = 1,
        vnodes: int = 160,
        timeout: float = 0.5,
        retry_after: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if replicas < 1:
            raise ValueError("replicas must be at least 1")
        self.replicas = replicas
        self.timeout = timeout
        self.retry_after = retry_after
        self.ring = HashRing(vnodes=vnodes)
        self._clock = clock
        self._lock = threading.Lock()
        self._connections: Dict[str, redis.Redis] = {}
        self._down_until: Dict[str, float] = {}
        for node_id, address in nodes.items():
            self.add_node(node_id, address)

    def get(self, key: Text) -> Optional[bytes]:
        for node_id in self._candidates(key):
            reply = self._call(node_id, "GET", key)
            if reply is not _FAILED:
                return reply
        return None

    def set(self, key: Text, value: Any, ttl: Optional[float] = None) -> bool:
        """Store ``value`` for ``ttl`` seconds.

        False if no node took it, which includes values over 16 MiB.
        """
        command = ["SET", key, _to_bytes(value)]
        if ttl is not None:
            if ttl <= 0:
                raise ValueError("ttl must be positive")
            command += ["PX", max(1, round(ttl * 1000))]
        return bool(self._write(key, command))

    def delete(self, key: Text) -> bool:
        """True if a node held the key and dropped it."""
        return any(self._write(key, ["DEL", key]))

    def get_or_load(
        self, key: Text, loader: Callable[[], Any], ttl: Optional[float] = None
    ) -> Optional[bytes]:
        """Return the cached value, or call ``loader()`` and cache what it returns.

        The result is bytes either way. None from the loader is not cached.
        """
        cached = self.get(key)
        if cached is not None:
            return cached
        loaded = loader()
        if loaded is None:
            return None
        value = _to_bytes(loaded)
        self.set(key, value, ttl)
        return value

    def stats(self) -> Dict[str, Optional[Dict[str, Any]]]:
        """``CACHE.STATS`` of every node, or None for one that does not answer.

        This asks nodes marked down as well, so it notices one that is back.
        """
        result: Dict[str, Optional[Dict[str, Any]]] = {}
        for node_id in self.ring.nodes:
            connection = self._connections.get(node_id)
            reply = self._call(node_id, "CACHE.STATS")
            result[node_id] = stats = None if reply is _FAILED else json.loads(reply)
            if stats is not None and not stats.get("store_ok", True) and connection is not None:
                # It answers, but every read and write would fail.
                self._mark_down(node_id, connection)
        return result

    def add_node(self, node_id: str, address: str) -> None:
        host, port = _split_address(address)
        connection = redis.Redis(
            host=host,
            port=port,
            protocol=2,
            socket_timeout=self.timeout,
            socket_connect_timeout=self.timeout,
            # Another node is the retry; waiting on this one only adds latency.
            retry=Retry(NoBackoff(), 0),
        )
        with self._lock:
            self.ring.add(node_id)
            self._connections[node_id] = connection

    def remove_node(self, node_id: str) -> None:
        with self._lock:
            self.ring.remove(node_id)
            self._down_until.pop(node_id, None)
            connection = self._connections.pop(node_id, None)
        if connection is not None:
            _close_idle(connection)

    def close(self) -> None:
        """Disconnect from every node. Later calls behave as if all of them were down."""
        with self._lock:
            connections, self._connections = self._connections, {}
        for connection in connections.values():
            _close_idle(connection)

    def __enter__(self) -> "ClusterClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _write(self, key: Text, command: list) -> list:
        """Run ``command`` on the first ``replicas`` healthy nodes; return their replies."""
        replies: list = []
        for node_id in self._candidates(key):
            reply = self._call(node_id, *command)
            if reply is not _FAILED:
                replies.append(reply)
                if len(replies) == self.replicas:
                    break
        return replies

    def _candidates(self, key: Text) -> Iterator[str]:
        return (node_id for node_id in self.ring.walk(key) if self._may_try(node_id))

    def _may_try(self, node_id: str) -> bool:
        with self._lock:
            down_until = self._down_until.get(node_id)
            if down_until is None:
                return True
            now = self._clock()
            if now < down_until:
                return False
            # This caller finds out whether the node is back. Until it has, the
            # others keep skipping it, so a dead node delays one request, not all.
            self._down_until[node_id] = now + self.retry_after
            return True

    def _call(self, node_id: str, *command: Any) -> Any:
        """Send one command. Returns ``_FAILED`` if the node cannot serve it."""
        connection = self._connections.get(node_id)
        if connection is None:  # the client was closed, or the node removed since the ring lookup
            return _FAILED
        if any(len(_to_bytes(part)) > MAX_BULK for part in command):
            # A node hangs up on these, which would look like the node dying.
            return _FAILED
        try:
            reply = connection.execute_command(*command)
        except (redis.ConnectionError, redis.TimeoutError, OSError):
            return self._mark_down(node_id, connection)
        except redis.ResponseError as error:
            # redis-py strips the "ERR" prefix.
            if str(error).startswith("store unavailable"):
                return self._mark_down(node_id, connection)
            self._mark_up(node_id, connection)
            raise
        self._mark_up(node_id, connection)
        return reply

    # By the time a call ends, its node may have been replaced by another one with
    # the same name, about which the call says nothing.

    def _mark_down(self, node_id: str, connection: redis.Redis) -> object:
        with self._lock:
            if self._connections.get(node_id) is connection:
                self._down_until[node_id] = self._clock() + self.retry_after
        return _FAILED

    def _mark_up(self, node_id: str, connection: redis.Redis) -> None:
        with self._lock:
            if self._connections.get(node_id) is connection:
                self._down_until.pop(node_id, None)


def _close_idle(connection: redis.Redis) -> None:
    """Close the sockets that no thread is using.

    redis-py's own ``close()`` also pulls them out from under calls in progress,
    which then fail with an AttributeError. A socket still in use is closed with
    its pool, when the last call lets go of it.
    """
    connection.connection_pool.disconnect(inuse_connections=False)


def _split_address(address: str) -> Tuple[str, int]:
    host, separator, port = address.rpartition(":")
    if not separator or not host or not port.isdigit():
        raise ValueError(f"expected 'host:port', got {address!r}")
    return host.strip("[]"), int(port)


def _to_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, (str, int, float)):
        return str(value).encode()
    raise TypeError(f"cannot cache a {type(value).__name__}; encode it to bytes or str first")
