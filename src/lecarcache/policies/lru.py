"""Least recently used."""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional

from .base import EvictionPolicy, Key


class LRUPolicy(EvictionPolicy):
    name = "lru"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._order: "OrderedDict[Key, None]" = OrderedDict()  # oldest first

    def __contains__(self, key: Key) -> bool:
        return key in self._order

    def __len__(self) -> int:
        return len(self._order)

    def touch(self, key: Key) -> None:
        self._order.move_to_end(key)

    def admit(self, key: Key) -> Optional[Key]:
        if key in self._order:
            raise KeyError(f"{key!r} is already resident")
        victim = None
        if len(self._order) >= self.capacity:
            victim, _ = self._order.popitem(last=False)
        self._order[key] = None
        return victim

    def remove(self, key: Key) -> bool:
        if key not in self._order:
            return False
        del self._order[key]
        return True
