"""Consistent hashing: which node holds which key."""

from __future__ import annotations

from bisect import bisect_left
from hashlib import blake2b
from itertools import islice
from typing import Dict, Iterable, Iterator, List, Tuple, Union

_SPACE = 2**64


def _position(data: bytes) -> int:
    # Not hash(): that is salted per process, and every client has to agree.
    return int.from_bytes(blake2b(data, digest_size=8).digest(), "big")


class HashRing:
    """Each node owns the arcs that end at its virtual points.

    More virtual points per node even out the shares: the spread shrinks with
    the square root of ``vnodes``. Adding a node takes arcs from the others and
    never moves a key between two existing nodes.
    """

    def __init__(self, nodes: Iterable[str] = (), vnodes: int = 160) -> None:
        if vnodes < 1:
            raise ValueError("vnodes must be at least 1")
        self.vnodes = vnodes
        # Nodes, points and the owner of each point. Replaced whole on every
        # change, so other threads can look keys up while a node is being added.
        self._table: Tuple[List[str], List[int], List[str]] = ([], [], [])
        for node in nodes:
            self.add(node)

    @property
    def nodes(self) -> List[str]:
        return list(self._table[0])

    def add(self, node: str) -> None:
        if node in self.nodes:
            raise ValueError(f"{node!r} is already on the ring")
        self._rebuild(self.nodes + [node])

    def remove(self, node: str) -> None:
        if node not in self.nodes:
            raise ValueError(f"{node!r} is not on the ring")
        self._rebuild([other for other in self.nodes if other != node])

    def node_for(self, key: Union[str, bytes]) -> str:
        for node in self.walk(key):
            return node
        raise LookupError("the ring has no nodes")

    def owners(self, key: Union[str, bytes], n: int) -> List[str]:
        """The first ``n`` distinct nodes for ``key``, or all of them if fewer."""
        return list(islice(self.walk(key), n))

    def walk(self, key: Union[str, bytes]) -> Iterator[str]:
        """Every node once, in the order a client should try them for ``key``."""
        nodes, points, owners = self._table
        data = key.encode() if isinstance(key, str) else key
        start = bisect_left(points, _position(data))
        seen = set()
        for offset in range(len(points)):
            node = owners[(start + offset) % len(points)]
            if node not in seen:
                seen.add(node)
                yield node
                if len(seen) == len(nodes):
                    return

    def ownership(self) -> Dict[str, float]:
        """The fraction of the hash space each node is responsible for."""
        nodes, points, owners = self._table
        if len(points) == 1:
            return {owners[0]: 1.0}
        arcs = dict.fromkeys(nodes, 0)
        for index, (point, node) in enumerate(zip(points, owners)):
            arcs[node] += (point - points[index - 1]) % _SPACE
        return {node: arc / _SPACE for node, arc in arcs.items()}

    def _rebuild(self, nodes: List[str]) -> None:
        table = sorted(
            (_position(f"{node}#{replica}".encode()), node)
            for node in nodes
            for replica in range(self.vnodes)
        )
        self._table = (nodes, [point for point, _ in table], [node for _, node in table])
