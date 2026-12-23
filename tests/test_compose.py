"""The Compose file agrees with the command line, and the CI smoke test passes without Docker."""

from __future__ import annotations

import importlib.util
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from lecarcache import cli
from lecarcache.client import ClusterClient
from lecarcache.dashboard import DashboardServer

from conftest import free_port

ROOT = Path(__file__).resolve().parents[1]
NODES = ("node-1", "node-2", "node-3")


@pytest.fixture(scope="module")
def services():
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]


def parse(service, monkeypatch):
    """Read a service's command and environment the way the container will."""
    for name in [name for name in os.environ if name.startswith("LECAR_")]:
        monkeypatch.delenv(name)
    for name, value in service["environment"].items():
        text = str(value)
        if text.startswith("${"):
            text = text.partition(":-")[2].rstrip("}")
        monkeypatch.setenv(name, text)
    return cli.build_parser().parse_args(service["command"])


def test_each_node_has_its_own_redis(services, monkeypatch):
    urls = set()
    for name in NODES:
        args = parse(services[name], monkeypatch)
        assert args.id == name
        host = args.redis_url[len("redis://"):].partition(":")[0]
        assert services[name]["depends_on"] == {host: {"condition": "service_healthy"}}
        assert "noeviction" in services[host]["command"]
        assert "ports" not in services[host]
        urls.add(args.redis_url)
    assert len(urls) == 3


def test_clients_know_every_node_and_wait_for_it(services, monkeypatch):
    for name in ("dashboard", "load"):
        args = parse(services[name], monkeypatch)
        assert args.nodes == {node: f"{node}:7001" for node in NODES}
        for node in NODES:
            assert services[name]["depends_on"][node] == {"condition": "service_healthy"}


def test_ports_are_published_on_localhost_only(services):
    ports = [port for service in services.values() for port in service.get("ports", [])]
    assert len(ports) == 4
    assert all(port.startswith("127.0.0.1:") for port in ports)


def test_published_ports_are_the_defaults_of_the_command_line(services):
    published = {name: services[name]["ports"][0].rpartition(":")[0] for name in NODES}
    assert published == cli.parse_nodes(cli.DEFAULT_NODES)


class LocalStack:
    """Does what ``docker compose kill/start/up`` would, with processes on this machine."""

    def __init__(self, redis_server: str, workdir: Path) -> None:
        self._running = {}
        self._commands = {}
        self.addresses = {}
        for name in NODES:
            redis_port, port = free_port(), free_port()
            self.addresses[name] = f"127.0.0.1:{port}"
            self._commands[f"redis of {name}"] = [
                redis_server, "--port", str(redis_port), "--bind", "127.0.0.1",
                "--save", "", "--appendonly", "no", "--dir", str(workdir)]
            self._commands[name] = [
                sys.executable, "-m", "lecarcache", "node", "--id", name, "--port", str(port),
                "--capacity", "200", "--redis-url", f"redis://127.0.0.1:{redis_port}/0"]

    def __call__(self, *args: str) -> None:
        if args[0] == "kill":
            self._running[args[1]].kill()
            self._running[args[1]].wait()
        elif args[0] == "start":
            self._start(args[1])
        else:
            assert args == ("up", "-d", "load")
            self._start("load")

    def _start(self, name: str) -> None:
        self._running[name] = subprocess.Popen(
            self._commands[name], env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            stdout=subprocess.DEVNULL)  # stderr stays, to explain a failure

    def start_nodes(self) -> None:
        for name in NODES:
            self._start(f"redis of {name}")
        for name in NODES:
            port = int(self._commands[f"redis of {name}"][2])
            deadline = time.monotonic() + 10
            while True:
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                    break
                except OSError:
                    assert time.monotonic() < deadline, "redis did not start"
                    time.sleep(0.02)
            self._start(name)

    def add_load(self, dashboard: str) -> None:
        nodes = ",".join(f"{name}={address}" for name, address in self.addresses.items())
        self._commands["load"] = [sys.executable, "-m", "lecarcache", "load", "--nodes", nodes,
                                  "--dashboard", dashboard, "--rate", "500"]

    def stop(self) -> None:
        for process in reversed(list(self._running.values())):
            process.kill()
            process.wait()


@pytest.mark.redis
def test_the_smoke_test_passes_against_local_processes(redis_binary, tmp_path):
    spec = importlib.util.spec_from_file_location("smoke", ROOT / "scripts" / "compose_smoke.py")
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)

    stack = LocalStack(redis_binary, tmp_path)
    try:
        stack.start_nodes()
        with ClusterClient(stack.addresses) as client:
            dashboard = DashboardServer(client, port=0, interval=0.2)
            dashboard.start()
            try:
                url = f"http://127.0.0.1:{dashboard.port}"
                stack.add_load(url)
                smoke.check(stack.addresses, url, stack)
            finally:
                dashboard.stop()
    finally:
        stack.stop()
