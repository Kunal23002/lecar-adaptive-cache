"""The ``lecar`` command.

Each command imports what it needs when it runs, so a cache node starts without
loading the simulator, and nothing here ever needs pandas, matplotlib or
scikit-learn.
"""

from __future__ import annotations

import argparse
import asyncio
import http.client
import json
import logging
import os
import signal
import sys
import threading
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence

DEFAULT_NODES = "node-1=127.0.0.1:7001,node-2=127.0.0.1:7002,node-3=127.0.0.1:7003"
POLICY_NAMES = ("lru", "lfu", "arc", "lecar", "learned")
TRAFFIC_NAMES = ("zipfian", "scan_heavy", "bursty", "cycle")
WORKLOAD_NAMES = ("zipfian", "scan_heavy", "bursty", "phase_shift")


def parse_nodes(text: str) -> Dict[str, str]:
    """``"node-1=host:port,node-2=host:port"`` as a dict.

    The names matter: they decide where keys go, so every client of a cluster has
    to use the same ones.
    """
    nodes: Dict[str, str] = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        name, equals, address = item.partition("=")
        host, colon, port = address.rpartition(":")
        if not (name and equals and host and colon and port.isdigit() and 0 < int(port) < 65536):
            raise argparse.ArgumentTypeError(f"expected name=host:port, got {item!r}")
        if name in nodes:
            raise argparse.ArgumentTypeError(f"node {name!r} is listed twice")
        nodes[name] = address
    if not nodes:
        raise argparse.ArgumentTypeError("list at least one node")
    return nodes


def positive_int(text: str) -> int:
    return _number(text, int, lambda n: n >= 1, "a whole number, 1 or more")


def non_negative_int(text: str) -> int:
    return _number(text, int, lambda n: n >= 0, "a whole number, 0 or more")


def port_number(text: str) -> int:
    return _number(text, int, lambda n: 0 <= n <= 65535, "a port from 0 to 65535")


def positive_float(text: str) -> float:
    return _number(text, float, lambda n: 0 < n < float("inf"), "a number above 0")


def non_negative_float(text: str) -> float:
    return _number(text, float, lambda n: 0 <= n < float("inf"), "a number, 0 or more")


def _number(text: str, kind: Callable[[str], Any], valid: Callable[[Any], bool], wanted: str):
    try:
        value = kind(text)
        if valid(value):
            return value
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"expected {wanted}, got {text!r}")


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Shows defaults, except the ones that would read ``(default: None)``."""

    def _get_help_string(self, action: argparse.Action) -> Optional[str]:
        return action.help if action.default is None else super()._get_help_string(action)


def build_parser() -> argparse.ArgumentParser:
    env = os.environ.get
    parser = argparse.ArgumentParser(
        prog="lecar", description="An adaptive distributed cache: nodes, traffic and a dashboard."
    )
    commands = parser.add_subparsers(dest="command", metavar="command", required=True)

    def command(name: str, run: Callable[[argparse.Namespace], int], help: str):
        sub = commands.add_parser(
            name, help=help, description=help,
            formatter_class=_HelpFormatter,
        )
        sub.set_defaults(run=run)
        return sub

    def add_nodes(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--nodes", type=parse_nodes, default=env("LECAR_NODES", DEFAULT_NODES),
                         metavar="NAME=HOST:PORT,...", help="the cluster (LECAR_NODES)")

    def add_traffic(sub: argparse.ArgumentParser, rate: str) -> None:
        sub.add_argument("--workload", choices=TRAFFIC_NAMES, default="cycle",
                         help="kind of traffic; cycle moves through the other three")
        sub.add_argument("--rate", type=positive_float, default=rate, help="requests per second")
        sub.add_argument("--origin-ms", type=non_negative_float, default="2",
                         help="time the origin takes to answer a miss")
        sub.add_argument("--ttl", type=positive_int, default="30",
                         help="seconds a cached value lives")
        sub.add_argument("--seed", type=non_negative_int, default=0,
                         help="seed of the first trace")

    node = command("node", run_node, "Run one cache node.")
    node.add_argument("--id", default=env("LECAR_NODE_ID", "node-1"),
                      help="the node's name in the cluster (LECAR_NODE_ID)")
    node.add_argument("--host", default=env("LECAR_HOST", "127.0.0.1"),
                      help="address to listen on (LECAR_HOST)")
    node.add_argument("--port", type=port_number, default=env("LECAR_PORT", "7001"),
                      help="port to listen on, 0 for any free one (LECAR_PORT)")
    node.add_argument("--policy", choices=POLICY_NAMES, type=str.lower,
                      default=env("LECAR_POLICY", "lecar"), help="eviction policy (LECAR_POLICY)")
    node.add_argument("--capacity", type=positive_int, default=env("LECAR_CAPACITY", "1000"),
                      help="keys the node may hold (LECAR_CAPACITY)")
    node.add_argument("--redis-url", default=env("LECAR_REDIS_URL") or None,
                      help="where values live; in this process if unset (LECAR_REDIS_URL)")

    load = command("load", run_load, "Send cache-aside traffic to a cluster.")
    add_nodes(load)
    add_traffic(load, rate="1000")
    load.add_argument("--workers", type=positive_int, default="4", help="concurrent callers")
    load.add_argument("--requests", type=positive_int, default=None,
                      help="stop after this many; runs until interrupted if unset")
    load.add_argument("--dashboard", default=env("LECAR_DASHBOARD") or None, metavar="URL",
                      help="tell this dashboard which phase is running (LECAR_DASHBOARD)")

    dashboard = command("dashboard", run_dashboard, "Serve the live dashboard.")
    add_nodes(dashboard)
    dashboard.add_argument("--host", default=env("LECAR_DASHBOARD_HOST", "127.0.0.1"),
                           help="address to listen on (LECAR_DASHBOARD_HOST)")
    dashboard.add_argument("--port", type=port_number, default=env("LECAR_DASHBOARD_PORT", "8080"),
                           help="port to listen on, 0 for any free one (LECAR_DASHBOARD_PORT)")

    demo = command("demo", run_demo,
                   "Run three in-memory nodes, traffic and the dashboard in one process.")
    demo.add_argument("--policy", choices=POLICY_NAMES, default="lecar", help="eviction policy")
    demo.add_argument("--capacity", type=positive_int, default="200", help="keys per node")
    demo.add_argument("--port", type=port_number, default="8080",
                      help="dashboard port, 0 for any free one")
    add_traffic(demo, rate="1000")

    simulate = command("simulate", run_simulate,
                       "Replay one workload against every policy, without a cluster.")
    simulate.add_argument("--workload", choices=WORKLOAD_NAMES, default="phase_shift",
                          help="which trace to replay")
    simulate.add_argument("--capacity", type=positive_int, default="500", help="cache size in keys")
    simulate.add_argument("--requests", type=positive_int, default="200000", help="trace length")
    simulate.add_argument("--seed", type=non_negative_int, default=0, help="trace seed")

    stats = command("stats", run_stats,
                    "Print what every node reports. Exits 1 if any of them can't serve requests.")
    add_nodes(stats)
    return parser


def run_node(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from .store import StoreError

    async def serve() -> None:
        node = make_node(args.id, args.host, args.port, args.policy, args.capacity, args.redis_url)
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for signum in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(signum, stop.set)
        await node.start()
        await stop.wait()
        logging.info("%s stopping", args.id)
        await node.stop()

    try:
        asyncio.run(serve())
    except (OSError, StoreError, ValueError) as error:
        return fail(f"{args.id} could not start: {error}")
    return 0


def make_node(node_id: str, host: str, port: int, policy: str, capacity: int,
              redis_url: Optional[str] = None):
    from .engine import CacheEngine
    from .policies import make_policy
    from .server import CacheNode
    from .store import MemoryStore, RedisStore

    store = RedisStore(redis_url, node_id) if redis_url else MemoryStore()
    engine = CacheEngine(capacity, make_policy(policy, capacity), store)
    return CacheNode(node_id, engine, host, port)


def run_load(args: argparse.Namespace) -> int:
    from .client import ClusterClient
    from .loadgen import LoadGenerator

    stopped = stop_on_signals()
    with ClusterClient(args.nodes) as client:
        load = LoadGenerator(client, args.workload, args.rate, args.origin_ms, args.ttl,
                             args.workers, args.seed, args.requests)
        report = phase_poster(args.dashboard) if args.dashboard else lambda phase: None
        load.start()
        ticks = 0
        while not load.join(timeout=0) and not stopped.wait(1.0):
            report(load.phase)
            ticks += 1
            if ticks % 10 == 0:
                print_progress(load, client)
        load.stop()
        print_progress(load, client)
    return 0


def print_progress(load, client) -> None:
    # A node that is down only shows up as misses, which look like an ordinary cold cache.
    silent = [node_id for node_id, stats in client.stats().items() if stats is None]
    print(f"{load.phase}: {load.requests} requests, {load.hit_ratio:.1%} served from the cache"
          + (f", no answer from {', '.join(silent)}" if silent else ""), flush=True)


def phase_poster(url: str) -> Callable[[Optional[str]], None]:
    """Reports the phase to a dashboard. It is a nicety, so failures only get one warning."""
    warned = False

    def post(phase: Optional[str]) -> None:
        nonlocal warned
        try:
            request = urllib.request.Request(
                url.rstrip("/") + "/api/phase",
                data=json.dumps({"phase": phase}).encode(),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(request, timeout=1.0).close()
            warned = False
        except (OSError, ValueError, http.client.HTTPException) as error:
            if not warned:
                print(f"lecar: can't reach the dashboard: {error}", file=sys.stderr, flush=True)
            warned = True

    return post


def run_dashboard(args: argparse.Namespace) -> int:
    from .client import ClusterClient
    from .dashboard import DashboardServer

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stopped = stop_on_signals()
    with ClusterClient(args.nodes) as client:
        try:
            dashboard = DashboardServer(client, args.host, args.port)
        except OSError as error:
            return fail(f"could not listen on {args.host}:{args.port}: {error}")
        dashboard.start()
        print(f"dashboard on http://{args.host}:{dashboard.port}", flush=True)
        stopped.wait()
        dashboard.stop()
    return 0


class LocalNodes:
    """In-memory nodes, run by an event loop in a background thread.

    They take the ports of ``DEFAULT_NODES``, so the other commands find them, or
    any free port where one of those is taken.
    """

    def __init__(self, count: int, policy: str, capacity: int) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._nodes: List[Any] = []
        self._spec = (count, policy, capacity)
        self.addresses: Dict[str, str] = {}

    def __enter__(self) -> "LocalNodes":
        count, policy, capacity = self._spec

        async def start() -> None:
            for i in range(1, count + 1):
                node = make_node(f"node-{i}", "127.0.0.1", 7000 + i, policy, capacity)
                try:
                    await node.start()
                except OSError:
                    node = make_node(f"node-{i}", "127.0.0.1", 0, policy, capacity)
                    await node.start()
                self._nodes.append(node)
                self.addresses[node.node_id] = f"127.0.0.1:{node.port}"

        self._thread.start()
        asyncio.run_coroutine_threadsafe(start(), self._loop).result()
        return self

    def __exit__(self, *exc_info: object) -> None:
        async def stop() -> None:
            await asyncio.gather(*(node.stop() for node in self._nodes))

        asyncio.run_coroutine_threadsafe(stop(), self._loop).result()
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()
        self._loop.close()


def run_demo(args: argparse.Namespace) -> int:
    from .client import ClusterClient
    from .dashboard import DashboardServer
    from .loadgen import LoadGenerator

    stopped = stop_on_signals()
    with LocalNodes(3, args.policy, args.capacity) as nodes:
        with ClusterClient(nodes.addresses) as client:
            try:
                dashboard = DashboardServer(client, port=args.port)
            except OSError as error:
                return fail(f"could not listen on port {args.port}: {error}. Try --port 0.")
            load = LoadGenerator(client, args.workload, args.rate, args.origin_ms, args.ttl,
                                 seed=args.seed)
            dashboard.start()
            load.start()
            print(f"dashboard on http://127.0.0.1:{dashboard.port}  (Ctrl-C to stop)", flush=True)
            print("nodes: " + ", ".join(f"{k} at {v}" for k, v in nodes.addresses.items()),
                  flush=True)
            while not stopped.wait(0.5):
                dashboard.report_phase(load.phase)
            load.stop()
            dashboard.stop()
    return 0


def run_simulate(args: argparse.Namespace) -> int:
    from .bench.simulate import BeladyPolicy, simulate
    from .bench.workloads import make_workload
    from .policies import available_policies, make_policy

    trace = make_workload(args.workload, n_requests=args.requests, seed=args.seed)
    print(f"{args.workload}, {args.requests} requests, {args.capacity} keys, seed {args.seed}\n")
    print(f"{'policy':<10}{'hit ratio':>10}{'evictions':>11}{'eviction accuracy':>19}", flush=True)
    for name in [*available_policies(), "belady"]:
        policy = (BeladyPolicy(args.capacity, trace) if name == "belady"
                  else make_policy(name, args.capacity))
        result = simulate(trace, policy)
        accuracy = f"{result.eviction_accuracy:.3f}" if result.evictions else "-"
        print(f"{name:<10}{result.hit_ratio:>10.3f}{result.evictions:>11}{accuracy:>19}",
              flush=True)
    print("\nbelady sees the future: no real cache can do better by the same rules.")
    return 0


def run_stats(args: argparse.Namespace) -> int:
    from .client import ClusterClient

    with ClusterClient(args.nodes) as client:
        replies = client.stats()
        share = client.ring.ownership()
    columns = "{:<12}{:<9}{:>13}{:>8}{:>11}{:>11}{:>13}{:>8}{:>8}"
    print(columns.format("node", "policy", "keys", "ring", "hit ratio", "evictions",
                         "expirations", "w_lru", "w_lfu"))
    for node_id, stats in replies.items():
        if stats is None:
            print(f"{node_id:<12}down")
            continue
        if not stats["store_ok"]:
            print(f"{node_id:<12}up, but its Redis does not answer")
            continue
        weights = [stats["policy_stats"].get(name) for name in ("w_lru", "w_lfu")]
        print(columns.format(
            node_id, stats["policy"], f"{stats['size']}/{stats['capacity']}",
            f"{share[node_id]:.1%}", f"{stats['hit_ratio']:.3f}", stats["evictions"],
            stats["expirations"], *("-" if w is None else f"{w:.3f}" for w in weights),
        ))
    answered = [stats for stats in replies.values() if stats is not None and stats["store_ok"]]
    gets = sum(stats["gets"] for stats in answered)
    ratio = sum(stats["hits"] for stats in answered) / gets if gets else 0.0
    print(f"\n{len(answered)} of {len(replies)} nodes up, {gets} reads, hit ratio {ratio:.3f}")
    return 0 if len(answered) == len(replies) else 1


def stop_on_signals() -> threading.Event:
    """An event that SIGTERM or Ctrl-C sets, so every command can leave tidily."""
    stopped = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stopped.set())
    return stopped


def fail(message: str) -> int:
    print(f"lecar: {message}", file=sys.stderr)
    return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        # `lecar simulate | head`: the interpreter flushes stdout again on its way out.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
