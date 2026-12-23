"""The command line, and the traffic generator behind ``load`` and ``demo``."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import urllib.request
from itertools import islice
from pathlib import Path

import pytest

from lecarcache import cli
from lecarcache.client import ClusterClient
from lecarcache.loadgen import CHOICES, LoadGenerator, traffic

SRC = str(Path(__file__).resolve().parents[1] / "src")


def lecar(*args: str, **options) -> subprocess.Popen:
    env = {k: v for k, v in os.environ.items() if not k.startswith("LECAR_")}
    return subprocess.Popen(
        [sys.executable, "-u", "-m", "lecarcache", *args],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env={**env, "PYTHONPATH": SRC}, **options,
    )


def wait_for(process: subprocess.Popen, pattern: str) -> str:
    """Read output until a line matches, and return the first group."""
    seen = []
    for line in process.stdout:
        seen.append(line)
        match = re.search(pattern, line)
        if match:
            return match.group(1)
    raise AssertionError(f"exited without printing {pattern!r}:\n{''.join(seen)}")


def stop(process: subprocess.Popen, signum: int = signal.SIGTERM) -> int:
    process.send_signal(signum)
    try:
        process.communicate(timeout=10)
    finally:
        process.kill()
    return process.returncode


# Arguments


def test_parse_nodes():
    nodes = cli.parse_nodes("a=localhost:1, b=10.0.0.2:22,")
    assert nodes == {"a": "localhost:1", "b": "10.0.0.2:22"}


@pytest.mark.parametrize("text", ["", "localhost:7001", "a=localhost", "a=:7001", "a=h:port",
                                  "a=h:0", "a=h:65536", "a=h:1,a=h:2"])
def test_parse_nodes_rejects(text):
    with pytest.raises(argparse.ArgumentTypeError):
        cli.parse_nodes(text)


def test_node_options_come_from_the_environment(monkeypatch):
    for name, value in {"LECAR_NODE_ID": "n9", "LECAR_HOST": "0.0.0.0", "LECAR_PORT": "7100",
                        "LECAR_POLICY": "ARC", "LECAR_CAPACITY": "50",
                        "LECAR_REDIS_URL": "redis://cache:6379/0"}.items():
        monkeypatch.setenv(name, value)
    args = cli.build_parser().parse_args(["node"])
    assert (args.id, args.host, args.port, args.policy, args.capacity, args.redis_url) == (
        "n9", "0.0.0.0", 7100, "arc", 50, "redis://cache:6379/0")
    assert cli.build_parser().parse_args(["node", "--port", "7200"]).port == 7200


def test_node_defaults_are_local_and_in_memory(monkeypatch):
    for name in [name for name in os.environ if name.startswith("LECAR_")]:
        monkeypatch.delenv(name)
    args = cli.build_parser().parse_args(["node"])
    assert (args.host, args.policy, args.redis_url) == ("127.0.0.1", "lecar", None)


@pytest.mark.parametrize("argv", [[], ["node", "--capacity", "0"], ["node", "--policy", "fifo"],
                                  ["node", "--port", "65536"], ["dashboard", "--port", "-1"],
                                  ["demo", "--port", "99999"], ["simulate", "--seed", "-1"],
                                  ["load", "--rate", "0"], ["load", "--workload", "nope"],
                                  ["stats", "--nodes", "localhost"]])
def test_bad_arguments_are_usage_errors(argv, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(argv)
    assert error.value.code == 2
    assert "usage: lecar" in capsys.readouterr().err


def test_a_bad_number_is_explained_in_words(capsys):
    with pytest.raises(SystemExit):
        cli.main(["node", "--capacity", "lots"])
    assert "expected a whole number, 1 or more, got 'lots'" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["node", "load", "dashboard", "demo", "simulate", "stats"])
def test_help_shows_only_defaults_that_mean_something(command, capsys):
    with pytest.raises(SystemExit) as exit:
        cli.main([command, "--help"])
    assert exit.value.code == 0
    out = capsys.readouterr().out
    assert "(default:" in out and "None" not in out


def test_choices_match_the_modules_they_name():
    """They are spelled out in cli.py so that parsing arguments doesn't import NumPy."""
    from lecarcache.bench.workloads import WORKLOADS
    from lecarcache.policies import available_policies

    assert list(cli.POLICY_NAMES) == available_policies()
    assert list(cli.WORKLOAD_NAMES) == WORKLOADS
    assert list(cli.TRAFFIC_NAMES) == CHOICES


def test_running_a_node_needs_none_of_the_benchmark_libraries():
    code = (
        "import sys\n"
        "from lecarcache import cli\n"
        "cli.make_node('n', '127.0.0.1', 0, 'lecar', 10)\n"
        "import lecarcache.loadgen, lecarcache.dashboard\n"
        "print(sorted({'pandas', 'matplotlib', 'sklearn'} & set(sys.modules)))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": SRC},
                            capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


# Commands


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_node_serves_until_it_is_told_to_stop(signum):
    node = lecar("node", "--id", "solo", "--port", "0", "--capacity", "3")
    try:
        address = wait_for(node, r"solo listening on (\S+)")
        with ClusterClient({"solo": address}) as client:
            assert client.set("k", b"v") and client.get("k") == b"v"
            assert client.stats()["solo"]["capacity"] == 3
            # The client is still connected here, which must not hold up the exit.
            assert stop(node, signum) == 0
    finally:
        node.kill()


def test_node_says_why_it_cannot_start(capsys):
    with cli.LocalNodes(1, "lru", 10) as nodes:
        port = nodes.addresses["node-1"].rpartition(":")[2]
        assert cli.main(["node", "--id", "late", "--host", "127.0.0.1", "--port", port]) == 1
    assert "late could not start" in capsys.readouterr().err


def test_load_then_stats(capsys):
    with cli.LocalNodes(3, "lecar", 100) as nodes:
        flag = ",".join(f"{name}={address}" for name, address in nodes.addresses.items())
        assert cli.main(["load", "--nodes", flag, "--requests", "1500", "--rate", "100000",
                         "--origin-ms", "0", "--workload", "zipfian"]) == 0
        assert "zipfian: 1500 requests" in capsys.readouterr().out
        assert cli.main(["stats", "--nodes", flag]) == 0
        out = capsys.readouterr().out
        assert "3 of 3 nodes up, 1500 reads" in out
        assert out.count("100/100") == 3

    assert cli.main(["stats", "--nodes", flag]) == 1
    assert "0 of 3 nodes up" in capsys.readouterr().out


def test_load_names_the_nodes_that_do_not_answer(capsys):
    assert cli.main(["load", "--nodes", "gone=127.0.0.1:1", "--requests", "50",
                     "--rate", "100000", "--origin-ms", "0", "--workload", "zipfian"]) == 0
    assert "50 requests, 0.0% served from the cache, no answer from gone" in capsys.readouterr().out


def test_ctrl_c_is_not_a_traceback(monkeypatch):
    def interrupted(*args, **options):
        raise KeyboardInterrupt

    monkeypatch.setattr("lecarcache.bench.workloads.make_workload", interrupted)
    assert cli.main(["simulate", "--requests", "10"]) == 130


def test_output_can_be_cut_short_by_a_pipe():
    simulate = lecar("simulate", "--requests", "2000", "--capacity", "50")
    wait_for(simulate, r"(zipfian|phase_shift)")
    simulate.stdout.close()  # what `| head -1` does
    assert simulate.wait(timeout=20) == 1


def test_simulate_prints_every_policy(capsys):
    assert cli.main(["simulate", "--workload", "bursty", "--requests", "3000",
                     "--capacity", "50"]) == 0
    rows = {line.split()[0]: line.split() for line in capsys.readouterr().out.splitlines()
            if len(line.split()) == 4}
    assert set(cli.POLICY_NAMES) | {"belady"} <= set(rows)
    best = float(rows["belady"][1])
    assert rows["belady"][3] == "1.000"
    assert all(float(rows[name][1]) <= best for name in cli.POLICY_NAMES)


def test_demo_nodes_move_to_free_ports_when_theirs_are_taken():
    # Whether or not another process holds 7001 already, it is taken from here on.
    with cli.LocalNodes(1, "lru", 5) as first, cli.LocalNodes(1, "lru", 5) as second:
        assert first.addresses["node-1"] != second.addresses["node-1"]
        for nodes in (first, second):
            with ClusterClient(nodes.addresses) as client:
                assert client.set("k", "v") and client.get("k") == b"v"


def test_demo_runs_everything_in_one_process():
    demo = lecar("demo", "--port", "0", "--rate", "300")
    try:
        url = wait_for(demo, r"dashboard on (\S+)")
        wait_for(demo, r"(node-3)")
        with urllib.request.urlopen(url + "/api/stats", timeout=5) as reply:
            assert [node["id"] for node in json.load(reply)["nodes"]] in (
                [], ["node-1", "node-2", "node-3"])
        assert stop(demo) == 0
    finally:
        demo.kill()


@pytest.mark.parametrize("url", ["http://127.0.0.1:1", "localhost:8080", "http://[::1",
                                 "http://127.0.0.1:port"])
def test_an_unreachable_dashboard_gets_one_warning(url, capsys):
    post = cli.phase_poster(url)
    post("zipfian")
    post("zipfian")
    assert capsys.readouterr().err.count("can't reach the dashboard") == 1


# Traffic


class DictClient:
    def __init__(self):
        self.values, self.ttls = {}, set()

    def get_or_load(self, key, loader, ttl=None):
        self.ttls.add(ttl)
        if key not in self.values:
            self.values[key] = loader()
        return self.values[key]


def test_cycle_visits_the_three_workloads_in_turn():
    phases = [phase for phase, _ in islice(traffic("cycle"), 0, 100_000, 25_000)]
    assert phases == ["zipfian", "scan_heavy", "bursty", "zipfian"]
    scans = [key for phase, key in islice(traffic("cycle"), 50_000) if 10_000 <= key < 60_000]
    assert len(scans) == 7_500  # 30% of the scan-heavy phase, none before it


def test_traffic_does_not_run_out():
    more_than_one_trace = 300_010
    assert sum(1 for _ in islice(traffic("zipfian"), more_than_one_trace)) == more_than_one_trace


def test_load_generator_counts_misses_and_stops_at_its_limit():
    client = DictClient()
    load = LoadGenerator(client, "zipfian", rate=1e6, ttl=30, workers=1, limit=2_000)
    load.start()
    assert load.join(timeout=10)
    assert load.requests == 2_000
    assert load.misses == len(client.values)
    assert load.phase == "zipfian"
    assert client.ttls == {30}
    key, value = next(iter(client.values.items()))
    assert value.startswith(b"value of " + key[len("key:"):].encode())


def test_a_request_counts_once_it_is_answered():
    """Counting it when it starts would report everything still on its way as a hit."""
    asked, answer = threading.Event(), threading.Event()

    class SlowClient(DictClient):
        def get_or_load(self, key, loader, ttl=None):
            asked.set()
            answer.wait(5)
            return super().get_or_load(key, loader, ttl)

    load = LoadGenerator(SlowClient(), "zipfian", rate=1e6, workers=1, limit=1)
    load.start()
    assert asked.wait(5)
    assert (load.requests, load.misses, load.hit_ratio) == (0, 0, 0.0)
    answer.set()
    assert load.join(timeout=5)
    assert (load.requests, load.misses, load.hit_ratio) == (1, 1, 0.0)


def test_load_generator_stops_when_asked():
    load = LoadGenerator(DictClient(), rate=1.0)
    load.start()
    load.stop()
    assert load.join(timeout=0)


@pytest.mark.parametrize("options", [{"workload": "nope"}, {"rate": 0}])
def test_load_generator_rejects(options):
    with pytest.raises(ValueError):
        LoadGenerator(DictClient(), **options)
