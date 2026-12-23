"""Adaptive Replacement Cache (Megiddo and Modha, FAST '03)."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Optional

from .base import EvictionPolicy, Key


class ARCPolicy(EvictionPolicy):
    """Splits the cache between keys seen once and keys seen again.

    T1 holds resident keys seen once recently and T2 those seen at least twice.
    B1 and B2 remember keys lately evicted from each. A miss that lands in B1 says
    T1 was too small and a miss in B2 says T2 was, so each moves ``p``, the target
    size of T1. The names follow the paper; every list runs from least to most
    recently used.

    The paper has no deletes, so there the cache is always full once a ghost
    exists. ``remove`` breaks that assumption, so here eviction depends on whether
    a slot is free and never on how long the ghost lists are.
    """

    name = "arc"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self.p = 0.0
        self._t1: OrderedDict[Key, None] = OrderedDict()
        self._t2: OrderedDict[Key, None] = OrderedDict()
        self._b1: OrderedDict[Key, None] = OrderedDict()
        self._b2: OrderedDict[Key, None] = OrderedDict()

    def __contains__(self, key: Key) -> bool:
        return key in self._t1 or key in self._t2

    def __len__(self) -> int:
        return len(self._t1) + len(self._t2)

    def touch(self, key: Key) -> None:
        if key in self._t1:
            del self._t1[key]
            self._t2[key] = None
        else:
            self._t2.move_to_end(key)

    def admit(self, key: Key) -> Optional[Key]:
        if key in self:
            raise KeyError(f"{key!r} is already resident")
        if key in self._b1:
            self.p = min(self.p + max(1.0, len(self._b2) / len(self._b1)), float(self.capacity))
            del self._b1[key]
            victim = self._replace()
            self._t2[key] = None
        elif key in self._b2:
            self.p = max(self.p - max(1.0, len(self._b1) / len(self._b2)), 0.0)
            del self._b2[key]
            victim = self._replace(hit_in_b2=True)
            self._t2[key] = None
        else:
            victim = self._make_room_for_new_key()
            self._t1[key] = None
        return victim

    def remove(self, key: Key) -> bool:
        for resident in (self._t1, self._t2):
            if key in resident:
                del resident[key]
                return True
        return False

    def stats(self) -> Dict[str, Any]:
        return {
            "p": self.p,
            "t1": len(self._t1),
            "t2": len(self._t2),
            "b1": len(self._b1),
            "b2": len(self._b2),
        }

    def _make_room_for_new_key(self) -> Optional[Key]:
        """Case IV of the paper: the key is in none of the four lists."""
        if len(self._t1) == self.capacity:
            # T1 fills the cache and B1 is empty. The paper drops the victim
            # without a ghost, because T1 + B1 may not exceed the capacity.
            victim, _ = self._t1.popitem(last=False)
            return victim
        if len(self._t1) + len(self._b1) == self.capacity:
            self._b1.popitem(last=False)
        elif len(self) + len(self._b1) + len(self._b2) == 2 * self.capacity:
            self._b2.popitem(last=False)
        return self._replace()

    def _replace(self, hit_in_b2: bool = False) -> Optional[Key]:
        """REPLACE from the paper: evict from T1 if it is over target, else from T2."""
        if len(self) < self.capacity:
            return None
        t1 = len(self._t1)
        if t1 > self.p or (hit_in_b2 and t1 > 0 and t1 == self.p):
            victim, _ = self._t1.popitem(last=False)
            self._b1[victim] = None
        else:
            victim, _ = self._t2.popitem(last=False)
            self._b2[victim] = None
        return victim
