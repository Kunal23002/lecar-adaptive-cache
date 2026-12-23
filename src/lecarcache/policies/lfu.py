"""Least frequently used."""

from __future__ import annotations

from typing import Optional

from .base import EvictionPolicy, Key
from .frequency import FrequencyIndex


class LFUPolicy(EvictionPolicy):
    """In-cache LFU: a key's count is forgotten when it leaves the cache.

    Ties go to the least recently used key.
    """

    name = "lfu"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._index = FrequencyIndex()

    def __contains__(self, key: Key) -> bool:
        return key in self._index

    def __len__(self) -> int:
        return len(self._index)

    def touch(self, key: Key) -> None:
        self._index.touch(key)

    def admit(self, key: Key) -> Optional[Key]:
        if key in self._index:
            raise KeyError(f"{key!r} is already resident")
        victim = None
        if len(self._index) >= self.capacity:
            victim = self._index.least()
            self._index.remove(victim)
        self._index.add(key)
        return victim

    def remove(self, key: Key) -> bool:
        if key not in self._index:
            return False
        self._index.remove(key)
        return True
