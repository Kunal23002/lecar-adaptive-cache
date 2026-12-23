"""RESP2, the Redis wire protocol: an incremental command parser and a reply encoder."""

from __future__ import annotations

import re
from typing import Any, Iterator, List, Optional

MAX_LINE = 64 * 1024
MAX_ARGS = 64 * 1024
MAX_BULK = 16 * 1024 * 1024
MAX_COMMAND = 64 * 1024 * 1024

# int() alone would also accept "1_000", " 5 " and "+5".
_INTEGER = re.compile(rb"-?[0-9]{1,19}")


class ProtocolError(Exception):
    """The peer is not speaking RESP. The stream cannot be resynchronised."""


class SimpleString(str):
    """Encoded as ``+OK`` rather than as a bulk string."""


class ErrorReply(str):
    """Encoded as ``-ERR ...``."""


OK = SimpleString("OK")


def parse_int(raw: bytes) -> Optional[int]:
    """A decimal integer as Redis accepts it, or None."""
    return int(raw) if _INTEGER.fullmatch(raw) else None


class RespParser:
    """Turns a byte stream, cut anywhere, into commands.

    Feed it whatever arrived, then iterate to get each complete command as a
    list of byte strings. Progress through a half-received command is kept, so
    a large value arriving in many pieces is not parsed again from the start.
    """

    def __init__(
        self,
        max_line: int = MAX_LINE,
        max_args: int = MAX_ARGS,
        max_bulk: int = MAX_BULK,
        max_command: int = MAX_COMMAND,
    ) -> None:
        self._max_line = max_line
        self._max_args = max_args
        self._max_bulk = max_bulk
        self._max_command = max_command
        self._buffer = bytearray()
        self._args: List[bytes] = []
        self._args_left = 0
        self._bulk_length: Optional[int] = None
        self._command_size = 0

    def feed(self, data: bytes) -> None:
        self._buffer += data

    def __iter__(self) -> Iterator[List[bytes]]:
        while True:
            command = self._next()
            if command is None:
                return
            if command:  # blank lines and empty arrays are ignored, as in Redis
                yield command

    def _next(self) -> Optional[List[bytes]]:
        if self._args_left == 0:
            line = self._take_line()
            if line is None:
                return None
            if not line.startswith(b"*"):
                return line.split()
            count = parse_int(line[1:])
            if count is None or count > self._max_args:
                raise ProtocolError("invalid multibulk length")
            if count <= 0:
                return []
            self._args_left = count
            self._args = []
            self._command_size = 0
        while self._args_left:
            argument = self._take_bulk()
            if argument is None:
                return None
            self._args.append(argument)
            self._args_left -= 1
        return self._args

    def _take_line(self) -> Optional[bytes]:
        end = self._buffer.find(b"\n", 0, self._max_line)
        if end < 0:
            if len(self._buffer) >= self._max_line:
                raise ProtocolError("line too long")
            return None
        line = bytes(self._buffer[:end])
        del self._buffer[: end + 1]
        return line[:-1] if line.endswith(b"\r") else line

    def _take_bulk(self) -> Optional[bytes]:
        if self._bulk_length is None:
            header = self._take_line()
            if header is None:
                return None
            if not header.startswith(b"$"):
                raise ProtocolError(f"expected '$', got {header[:1].decode('latin-1')!r}")
            length = parse_int(header[1:])
            if length is None or not 0 <= length <= self._max_bulk:
                raise ProtocolError("invalid bulk length")
            self._command_size += length
            if self._command_size > self._max_command:
                raise ProtocolError("command too large")
            self._bulk_length = length
        end = self._bulk_length
        if len(self._buffer) < end + 2:
            return None
        if self._buffer[end : end + 2] != b"\r\n":
            raise ProtocolError("bulk string is not terminated by CRLF")
        argument = bytes(self._buffer[:end])
        del self._buffer[: end + 2]
        self._bulk_length = None
        return argument


def encode(value: Any) -> bytes:
    """Encode one reply. Lists nest; None is the null bulk string."""
    if value is None:
        return b"$-1\r\n"
    if isinstance(value, ErrorReply):
        return b"-%b\r\n" % _one_line(value)
    if isinstance(value, SimpleString):
        return b"+%b\r\n" % _one_line(value)
    if isinstance(value, int):
        return b":%d\r\n" % value
    if isinstance(value, str):
        value = value.encode()
    if isinstance(value, bytes):
        return b"$%d\r\n%b\r\n" % (len(value), value)
    if isinstance(value, (list, tuple)):
        return b"*%d\r\n%b" % (len(value), b"".join(encode(item) for item in value))
    raise TypeError(f"cannot encode {type(value).__name__} as RESP")


def _one_line(text: str) -> bytes:
    """Errors quote user input, and a CRLF in it would forge a second reply."""
    return text.replace("\r", " ").replace("\n", " ").encode()
