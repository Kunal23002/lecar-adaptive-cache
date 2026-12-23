#!/usr/bin/env python3
"""End-to-end check of the Docker Compose stack, run from the host.

Start the nodes and the dashboard first, without traffic, so nothing evicts the
keys this script writes:

    docker compose up -d --build --wait node-1 node-2 node-3 dashboard
    python scripts/compose_smoke.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from typing import Callable, Dict, List

import redis

from lecarcache.cli import DEFAULT_NODES, parse_nodes
from lecarcache.client import ClusterClient

DASHBOARD = "http://127.0.0.1:8080"
VICTIM = "node-2"
KEYS = 300


def docker_compose(*args: str) -> None:
    subprocess.run(["docker", "compose", *args], check=True)


def expect(condition: bool, what: str) -> None:
    if not condition:
        raise AssertionError(what)
    print(f"ok: {what}", flush=True)


def eventually(condition: Callable[[], bool], what: str, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"not within {timeout:.0f} s: {what}")
        time.sleep(0.25)
    print(f"ok: {what}", flush=True)


def held(address: str, keys: List[str]) -> int:
    """How many of ``keys`` a node has, asked with plain redis-py and no hash ring."""
    host, _, port = address.rpartition(":")
    with redis.Redis(host=host, port=int(port), protocol=2, socket_timeout=2) as node:
        return node.exists(*keys)


def check(nodes: Dict[str, str], dashboard: str, compose: Callable[..., None]) -> None:
    with ClusterClient(nodes) as client:
        eventually(lambda: None not in client.stats().values(), "every node answers")

        values = {f"smoke:{i}": b"value %d" % i for i in range(KEYS)}
        expect(all(client.set(key, value) for key, value in values.items()), "SET works")
        expect(all(client.get(key) == value for key, value in values.items()), "GET returns it")

        client.set("smoke:ttl", b"soon gone", ttl=1)
        expect(client.get("smoke:ttl") == b"soon gone", "a key with a TTL is there at first")
        eventually(lambda: client.get("smoke:ttl") is None, "and gone after it", timeout=5)

        owned: Dict[str, List[str]] = defaultdict(list)
        for key in values:
            owned[client.ring.node_for(key)].append(key)
        for node_id, address in nodes.items():
            keys = owned[node_id]
            expect(0 < len(keys) == held(address, keys),
                   f"{node_id} holds the {len(keys)} keys the ring gives it")

        compose("kill", VICTIM)
        others = [key for key in values if key not in owned[VICTIM]]
        expect(all(client.get(key) == values[key] for key in others),
               f"without {VICTIM}, keys on the other nodes are still served")
        moved = [f"moved:{key}" for key in values]
        moved = [key for key in moved if client.ring.node_for(key) == VICTIM][:10]
        expect(all(client.set(key, b"x") and client.get(key) == b"x" for key in moved),
               f"keys that belong to {VICTIM} go to the next node")

        compose("start", VICTIM)
        eventually(lambda: client.stats()[VICTIM] is not None, f"{VICTIM} is back")
        expect(all(client.get(key) == values[key] for key in owned[VICTIM]),
               f"{VICTIM} restarted warm, with its {len(owned[VICTIM])} keys from Redis")

        compose("up", "-d", "load")

        def shows_traffic() -> bool:
            with urllib.request.urlopen(f"{dashboard}/api/stats", timeout=5) as reply:
                latest = json.load(reply)
            return bool(latest["phase"]) and latest["cluster"]["reads_per_s"] > 0 and all(
                node["up"] and node["w_lru"] is not None for node in latest["nodes"])

        eventually(shows_traffic, "the dashboard shows traffic, its phase and every node's weights")


if __name__ == "__main__":
    try:
        check(parse_nodes(DEFAULT_NODES), DASHBOARD, docker_compose)
    except (AssertionError, subprocess.CalledProcessError) as error:
        sys.exit(f"FAILED: {error}")
