"""A cache node: the engine behind a TCP server that speaks the Redis protocol."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Awaitable, Callable, Dict, List, NamedTuple, Optional, Set

from . import __version__
from .engine import CacheEngine
from .resp import OK, ErrorReply, ProtocolError, RespParser, SimpleString, encode, parse_int
from .store import StoreError

log = logging.getLogger(__name__)

SWEEP_INTERVAL = 0.1
STORE_CHECK_INTERVAL = 1.0
STOP_GRACE = 2.0
_READ_SIZE = 64 * 1024
_FLUSH_SIZE = 64 * 1024
_MAX_TTL_MS = 2**62  # leaves Redis room to add the current time in 64 bits


class CommandError(Exception):
    """The command was understood well enough to refuse it."""


class CacheNode:
    """Serves one engine and owns it: starting restores it, stopping closes its store."""

    def __init__(
        self, node_id: str, engine: CacheEngine, host: str = "127.0.0.1", port: int = 0
    ) -> None:
        self.node_id = node_id
        self.engine = engine
        self.host = host
        self.port = port  # 0 until start() has picked a free one
        self._server: Optional[asyncio.AbstractServer] = None
        self._sweeper: Optional["asyncio.Task[None]"] = None
        self._connections: Dict["asyncio.Task[None]", asyncio.StreamWriter] = {}
        self._idle: Set["asyncio.Task[None]"] = set()  # connections waiting for input
        self._stopping = False
        self._store_ok = True
        self._started_at = 0.0

    @property
    def address(self) -> str:
        return f"{self.host}:{self.port}"

    async def start(self) -> None:
        try:
            restored = await self.engine.restore()
            self._server = await asyncio.start_server(self._serve, self.host, self.port)
        except BaseException:
            await self.engine.store.close()  # nobody stops a node that did not start
            raise
        self.port = self._server.sockets[0].getsockname()[1]
        self._started_at = time.monotonic()
        self._sweeper = asyncio.create_task(self._sweep_forever())
        log.info("%s listening on %s with %d restored keys", self.node_id, self.address, restored)

    async def stop(self) -> None:
        """Stop accepting, let running commands finish and reply, then disconnect."""
        if self._stopping:
            return
        self._stopping = True
        if self._server is not None and self._sweeper is not None:
            self._server.close()
            self._sweeper.cancel()
            await self._disconnect()
            await asyncio.gather(self._sweeper, return_exceptions=True)
        await self.engine.store.close()

    async def _disconnect(self) -> None:
        for task in self._idle:
            task.cancel()
        if self._connections:
            _, stuck = await asyncio.wait(list(self._connections), timeout=STOP_GRACE)
            for task in stuck:
                # close() would wait for ever on a client that does not read its replies.
                self._connections[task].transport.abort()
                task.cancel()
            if stuck:
                await asyncio.wait(stuck)

    async def _sweep_forever(self) -> None:
        next_check = 0.0
        # Not "while True": redis-py sends through asyncio.wait_for, which before
        # Python 3.12 can swallow the cancellation that stop() relies on.
        while not self._stopping:
            await asyncio.sleep(SWEEP_INTERVAL)
            try:
                await self.engine.sweep()
                # A sweep with nothing to delete never reaches the store.
                if time.monotonic() >= next_check:
                    await self.engine.store.ping()
                    next_check = time.monotonic() + STORE_CHECK_INTERVAL
                    self._store_ok = True
            except Exception as error:
                if self._store_ok:  # log once per outage, not ten times a second
                    log.warning("%s: store failed, will keep trying: %s", self.node_id, error)
                self._store_ok = False
                next_check = 0.0

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._connections[task] = writer
        try:
            await self._converse(task, reader, writer)
        except (OSError, asyncio.CancelledError):
            pass
        finally:
            self._idle.discard(task)
            writer.close()
            try:
                # The last replies may still be on their way to a slow reader, and
                # they would be lost if stop() returned and the event loop ended.
                await writer.wait_closed()
            except (OSError, asyncio.CancelledError):
                pass
            del self._connections[task]

    async def _converse(
        self,
        task: "asyncio.Task[None]",
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        parser = RespParser()
        while not self._stopping:
            self._idle.add(task)
            data = await reader.read(_READ_SIZE)
            self._idle.discard(task)
            if not data:
                return
            parser.feed(data)
            replies = bytearray()
            keep_open = True
            try:
                for command in parser:
                    replies += encode(await self._execute(command))
                    if command[0].upper() == b"QUIT":
                        keep_open = False
                        break
                    if len(replies) >= _FLUSH_SIZE:
                        # A client that pipelines without reading waits here,
                        # so its replies do not pile up in our memory.
                        writer.write(bytes(replies))
                        replies.clear()
                        await writer.drain()
            except ProtocolError as error:
                replies += encode(ErrorReply(f"ERR Protocol error: {error}"))
                keep_open = False
            writer.write(bytes(replies))
            await writer.drain()
            if not keep_open:
                return

    async def _execute(self, command: List[bytes]) -> Any:
        name, args = command[0].upper(), command[1:]
        spec = _COMMANDS.get(name)
        if spec is None:
            return ErrorReply(f"ERR unknown command '{_printable(command[0])}'")
        if len(args) < spec.min_args or (spec.max_args is not None and len(args) > spec.max_args):
            return ErrorReply(
                f"ERR wrong number of arguments for '{name.decode().lower()}' command"
            )
        try:
            return await spec.run(self, args)
        except CommandError as error:
            return ErrorReply(f"ERR {error}")
        except StoreError as error:
            return ErrorReply(f"ERR store unavailable: {error}")
        except Exception:
            log.exception("%s: %s failed", self.node_id, name.decode())
            return ErrorReply("ERR internal error")

    # Commands. Each takes the arguments after the name and returns the reply.

    async def _ping(self, args: List[bytes]) -> Any:
        return args[0] if args else SimpleString("PONG")

    async def _echo(self, args: List[bytes]) -> Any:
        return args[0]

    async def _ok(self, args: List[bytes]) -> Any:
        return OK

    async def _get(self, args: List[bytes]) -> Any:
        return await self.engine.get(args[0])

    async def _set(self, args: List[bytes]) -> Any:
        key, value, *options = args
        ttl_ms = None
        if options:
            unit = {b"EX": 1000, b"PX": 1}.get(options[0].upper())
            if unit is None or len(options) != 2:
                raise CommandError("syntax error")
            ttl_ms = _ttl_ms(options[1], unit)
            if ttl_ms <= 0:
                raise CommandError("invalid expire time in 'set' command")
        await self.engine.set(key, value, ttl_ms)
        return OK

    async def _del(self, args: List[bytes]) -> Any:
        return await self.engine.delete(*args)

    async def _exists(self, args: List[bytes]) -> Any:
        return sum([await self.engine.exists(key) for key in args])

    async def _expire(self, args: List[bytes]) -> Any:
        return int(await self.engine.expire(args[0], _ttl_ms(args[1], 1000)))

    async def _pexpire(self, args: List[bytes]) -> Any:
        return int(await self.engine.expire(args[0], _ttl_ms(args[1], 1)))

    async def _ttl(self, args: List[bytes]) -> Any:
        left = await self.engine.pttl(args[0])
        return left if left < 0 else (left + 500) // 1000  # rounds as Redis does

    async def _pttl(self, args: List[bytes]) -> Any:
        return await self.engine.pttl(args[0])

    async def _persist(self, args: List[bytes]) -> Any:
        return int(await self.engine.persist(args[0]))

    async def _dbsize(self, args: List[bytes]) -> Any:
        return self.engine.size

    async def _flush(self, args: List[bytes]) -> Any:
        if args and args[0].upper() not in (b"ASYNC", b"SYNC"):
            raise CommandError("syntax error")
        await self.engine.clear()
        return OK

    async def _select(self, args: List[bytes]) -> Any:
        index = parse_int(args[0])
        if index is None:
            raise CommandError("invalid DB index")
        if index != 0:
            raise CommandError("DB index is out of range")
        return OK

    async def _command(self, args: List[bytes]) -> Any:
        return []

    async def _info(self, args: List[bytes]) -> Any:
        stats = self.engine.stats()
        sections = {
            "Server": {
                "lecarcache_version": __version__,
                "node_id": self.node_id,
                "tcp_port": self.port,
                "uptime_in_seconds": int(self._uptime()),
            },
            "Clients": {"connected_clients": len(self._connections)},
            "Stats": {
                "keyspace_hits": stats["hits"],
                "keyspace_misses": stats["misses"],
                "evicted_keys": stats["evictions"],
                "expired_keys": stats["expirations"],
            },
            "Cache": {
                "policy": stats["policy"],
                "capacity": stats["capacity"],
                "size": stats["size"],
                "hit_ratio": f"{stats['hit_ratio']:.4f}",
            },
        }
        return "\r\n".join(
            f"# {title}\r\n" + "".join(f"{field}:{value}\r\n" for field, value in fields.items())
            for title, fields in sections.items()
        )

    async def _cache_stats(self, args: List[bytes]) -> Any:
        return json.dumps({
            **self.engine.stats(),
            "node": self.node_id,
            "store_ok": self._store_ok,
            "uptime_s": round(self._uptime(), 3),
        })

    async def _cache_reset_stats(self, args: List[bytes]) -> Any:
        self.engine.reset_stats()
        return OK

    def _uptime(self) -> float:
        return time.monotonic() - self._started_at


class _Command(NamedTuple):
    run: Callable[[CacheNode, List[bytes]], Awaitable[Any]]
    min_args: int
    max_args: Optional[int]


_COMMANDS = {
    b"PING": _Command(CacheNode._ping, 0, 1),
    b"ECHO": _Command(CacheNode._echo, 1, 1),
    b"GET": _Command(CacheNode._get, 1, 1),
    b"SET": _Command(CacheNode._set, 2, None),
    b"DEL": _Command(CacheNode._del, 1, None),
    b"EXISTS": _Command(CacheNode._exists, 1, None),
    b"EXPIRE": _Command(CacheNode._expire, 2, 2),
    b"PEXPIRE": _Command(CacheNode._pexpire, 2, 2),
    b"TTL": _Command(CacheNode._ttl, 1, 1),
    b"PTTL": _Command(CacheNode._pttl, 1, 1),
    b"PERSIST": _Command(CacheNode._persist, 1, 1),
    b"DBSIZE": _Command(CacheNode._dbsize, 0, 0),
    b"FLUSHDB": _Command(CacheNode._flush, 0, 1),
    b"FLUSHALL": _Command(CacheNode._flush, 0, 1),
    b"INFO": _Command(CacheNode._info, 0, None),
    b"SELECT": _Command(CacheNode._select, 1, 1),
    b"CLIENT": _Command(CacheNode._ok, 0, None),
    b"COMMAND": _Command(CacheNode._command, 0, None),
    b"QUIT": _Command(CacheNode._ok, 0, None),
    b"CACHE.STATS": _Command(CacheNode._cache_stats, 0, 0),
    b"CACHE.RESETSTATS": _Command(CacheNode._cache_reset_stats, 0, 0),
}


def _ttl_ms(raw: bytes, unit: int) -> int:
    amount = parse_int(raw)
    if amount is None:
        raise CommandError("value is not an integer or out of range")
    if abs(amount * unit) > _MAX_TTL_MS:
        raise CommandError("invalid expire time")
    return amount * unit


def _printable(raw: bytes) -> str:
    return raw[:64].decode("utf-8", "backslashreplace")
