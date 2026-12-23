"""The contract every eviction policy implements.

A policy tracks *which* keys are resident and picks a victim when the cache is
full. It never sees values, TTLs or the network, so the same object runs inside
the trace simulator and inside a live cache node.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Hashable, Optional, Tuple

Key = Hashable


class EvictionPolicy(ABC):
    """Bounded set of resident keys with a replacement rule."""

    name: str = "abstract"

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity

    @abstractmethod
    def __contains__(self, key: Key) -> bool:
        """True if ``key`` is resident. Ghost entries do not count."""

    @abstractmethod
    def __len__(self) -> int:
        """Number of resident keys."""

    @abstractmethod
    def touch(self, key: Key) -> None:
        """Record an access to a resident key. Raises KeyError if it is not resident."""

    @abstractmethod
    def admit(self, key: Key) -> Optional[Key]:
        """Insert a non-resident key, returning the key evicted to make room, if any.

        Raises KeyError if ``key`` is already resident.
        """

    @abstractmethod
    def remove(self, key: Key) -> bool:
        """Drop a resident key because it was deleted or expired.

        This is not an eviction decision, so it must not create a ghost entry or
        teach the policy anything. Returns False if the key was not resident.
        """

    def stats(self) -> Dict[str, Any]:
        """Policy-specific numbers for monitoring. Must be JSON-serialisable."""
        return {}

    def request(self, key: Key) -> Tuple[bool, Optional[Key]]:
        """Touch on a hit, admit on a miss. Returns ``(hit, evicted_key)``."""
        if key in self:
            self.touch(key)
            return True, None
        return False, self.admit(key)
