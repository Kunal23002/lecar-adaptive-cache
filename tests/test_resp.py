import pytest

from lecarcache.resp import (
    OK,
    ErrorReply,
    ProtocolError,
    RespParser,
    SimpleString,
    encode,
    parse_int,
)

BINARY = bytes(range(256)) + b"\r\n$5\r\n*1\r\n"


def parse(data, **limits):
    parser = RespParser(**limits)
    parser.feed(data)
    return list(parser)


def test_a_command_with_binary_arguments():
    command = [b"SET", BINARY, b""]
    assert parse(encode(command)) == [command]


def test_one_byte_at_a_time():
    commands = [[b"SET", b"k", BINARY], [b"PING"], [b"GET", b"k"]]
    stream = encode(commands[0]) + b"PING\r\n" + encode(commands[2])
    parser = RespParser()
    parsed = []
    for i in range(len(stream)):
        parser.feed(stream[i : i + 1])
        parsed += parser
    assert parsed == commands


def test_every_split_point_gives_the_same_commands():
    commands = [[b"SET", b"key", b"a\r\nb"], [b"GET", b"key"]]
    stream = b"".join(encode(command) for command in commands)
    for cut in range(len(stream) + 1):
        parser = RespParser()
        parser.feed(stream[:cut])
        parsed = list(parser)
        parser.feed(stream[cut:])
        assert parsed + list(parser) == commands


def test_a_pipeline_arrives_in_order():
    commands = [[b"GET", b"key:%d" % i] for i in range(1000)]
    assert parse(b"".join(encode(command) for command in commands)) == commands


def test_inline_commands():
    commands = [[b"PING"], [b"set", b"k", b"v"], [b"GET", b"k"]]
    assert parse(b"PING\r\nset  k   v\nGET k\r\n") == commands


def test_blank_lines_and_empty_arrays_are_skipped():
    assert parse(b"\r\n*0\r\n*-1\r\n   \r\nPING\r\n") == [[b"PING"]]


def test_an_incomplete_command_waits():
    assert parse(b"*2\r\n$3\r\nGET\r\n$5\r\nab") == []


@pytest.mark.parametrize(
    "data",
    [
        b"*x\r\n",
        b"*1_0\r\n",
        b"*+1\r\n",
        b"*\r\n",
        b"*99999999999999999999999\r\n",
        b"*1\r\n:5\r\n",
        b"*1\r\nPING\r\n",
        b"*1\r\n$-1\r\n",
        b"*1\r\n$abc\r\n",
        b"*1\r\n$ 4\r\nPING\r\n",
        b"*1\r\n$3\r\nPING\r\n",
    ],
)
def test_malformed_input(data):
    with pytest.raises(ProtocolError):
        parse(data)


def test_commands_before_a_malformed_one_are_still_delivered():
    parser = RespParser()
    parser.feed(encode([b"GET", b"k"]) + b"*1\r\n:5\r\n")
    commands = iter(parser)
    assert next(commands) == [b"GET", b"k"]
    with pytest.raises(ProtocolError):
        next(commands)


def test_size_limits():
    assert parse(encode([b"12345"]), max_bulk=5) == [[b"12345"]]
    with pytest.raises(ProtocolError, match="bulk length"):
        parse(b"*1\r\n$6\r\n", max_bulk=5)
    with pytest.raises(ProtocolError, match="multibulk length"):
        parse(b"*4\r\n", max_args=3)
    with pytest.raises(ProtocolError, match="too large"):
        parse(encode([b"1234", b"1234", b"1234"]), max_command=10)
    with pytest.raises(ProtocolError, match="too long"):
        parse(b"x" * 100, max_line=100)


def test_the_command_size_limit_applies_to_each_command_separately():
    assert len(parse(encode([b"12345678"]) * 3, max_command=10)) == 3


@pytest.mark.parametrize(
    "value, wire",
    [
        (None, b"$-1\r\n"),
        (OK, b"+OK\r\n"),
        (SimpleString("PONG"), b"+PONG\r\n"),
        (ErrorReply("ERR no"), b"-ERR no\r\n"),
        (-2, b":-2\r\n"),
        (b"a\r\nb", b"$4\r\na\r\nb\r\n"),
        (b"", b"$0\r\n\r\n"),
        ("\u00e9", b"$2\r\n\xc3\xa9\r\n"),
        ([], b"*0\r\n"),
        ([1, [b"x", None]], b"*2\r\n:1\r\n*2\r\n$1\r\nx\r\n$-1\r\n"),
    ],
)
def test_encode(value, wire):
    assert encode(value) == wire


def test_an_error_cannot_smuggle_in_a_second_reply():
    assert encode(ErrorReply("ERR bad 'x\r\n+OK'")) == b"-ERR bad 'x  +OK'\r\n"


def test_encode_rejects_types_resp_has_no_form_for():
    with pytest.raises(TypeError):
        encode(1.5)


def test_parse_int():
    assert parse_int(b"-12") == -12
    for raw in (b"", b"-", b"1.5", b"1_0", b" 1", b"1\n", b"1" * 20):
        assert parse_int(raw) is None
