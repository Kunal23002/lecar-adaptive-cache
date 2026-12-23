import os
import subprocess
import sys
from pathlib import Path

import pytest

from lecarcache.ring import HashRing

NODES = [f"node-{i}" for i in range(1, 6)]
KEYS = [f"user:{i}" for i in range(20_000)]


def placement(ring):
    return {key: ring.node_for(key) for key in KEYS}


def test_five_nodes_share_the_keys_evenly():
    owners = list(placement(HashRing(NODES, vnodes=160)).values())
    for node in NODES:
        assert 0.15 < owners.count(node) / len(owners) < 0.25


def test_ownership_sums_to_one_and_predicts_key_counts():
    ring = HashRing(NODES)
    ownership = ring.ownership()
    owners = list(placement(ring).values())
    assert list(ownership) == NODES
    assert sum(ownership.values()) == pytest.approx(1.0)
    for node, share in ownership.items():
        assert owners.count(node) / len(owners) == pytest.approx(share, abs=0.015)


def test_a_joining_node_takes_about_its_share_and_nothing_else_moves():
    ring = HashRing(NODES)
    before = placement(ring)
    ring.add("node-6")
    after = placement(ring)
    moved = [key for key in KEYS if before[key] != after[key]]
    assert {after[key] for key in moved} == {"node-6"}
    assert 0.6 / 6 < len(moved) / len(KEYS) < 1.4 / 6


def test_a_leaving_node_only_gives_up_its_own_keys():
    ring = HashRing(NODES)
    before = placement(ring)
    ring.remove("node-3")
    after = placement(ring)
    assert all((before[key] != after[key]) == (before[key] == "node-3") for key in KEYS)


def test_leaving_and_rejoining_restores_the_placement():
    ring = HashRing(NODES)
    before = placement(ring)
    ring.remove("node-3")
    ring.add("node-3")
    assert placement(ring) == before


def test_placement_does_not_depend_on_join_order():
    assert placement(HashRing(NODES)) == placement(HashRing(reversed(NODES)))


def test_placement_is_the_same_in_every_process():
    script = (
        "from lecarcache.ring import HashRing\n"
        f"ring = HashRing({NODES!r})\n"
        "print(','.join(ring.node_for(f'user:{i}') for i in range(200)))"
    )
    expected = ",".join(HashRing(NODES).node_for(f"user:{i}") for i in range(200))
    for hash_seed in ("0", "1", "12345"):
        env = {
            **os.environ,
            "PYTHONHASHSEED": hash_seed,
            "PYTHONPATH": str(Path(__file__).parents[1] / "src"),
        }
        output = subprocess.check_output([sys.executable, "-c", script], env=env, text=True)
        assert output.strip() == expected


def test_walk_visits_every_node_once_starting_at_the_owner():
    ring = HashRing(NODES)
    for key in KEYS[:200]:
        order = list(ring.walk(key))
        assert order[0] == ring.node_for(key)
        assert sorted(order) == NODES
        assert ring.owners(key, 2) == order[:2]


def test_the_second_node_in_the_walk_inherits_the_keys():
    ring = HashRing(NODES)
    second = {key: ring.owners(key, 2)[1] for key in KEYS if ring.node_for(key) == "node-2"}
    ring.remove("node-2")
    assert all(ring.node_for(key) == heir for key, heir in second.items())


def test_text_and_bytes_keys_land_on_the_same_node():
    ring = HashRing(NODES)
    for key in KEYS[:500] + ["caf\u00e9"]:
        assert ring.node_for(key) == ring.node_for(key.encode())


def test_owners_stops_at_the_number_of_nodes():
    assert sorted(HashRing(NODES[:2]).owners("k", 5)) == NODES[:2]


def test_empty_and_single_node_rings():
    ring = HashRing(vnodes=1)
    assert ring.owners("k", 2) == []
    assert ring.ownership() == {}
    with pytest.raises(LookupError):
        ring.node_for("k")
    ring.add("only")
    assert ring.node_for("k") == "only"
    assert ring.ownership() == {"only": 1.0}


def test_misuse_is_rejected():
    ring = HashRing(["a"])
    with pytest.raises(ValueError):
        ring.add("a")
    with pytest.raises(ValueError):
        ring.remove("b")
    with pytest.raises(ValueError):
        HashRing(vnodes=0)
