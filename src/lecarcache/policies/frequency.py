"""Finds the least frequently used key without scanning the cache."""

from __future__ import annotations

import heapq
from collections import OrderedDict
from typing import Dict, List

from .base import Key

# Below this size a stale heap costs less than the bookkeeping to rebuild it.
_MIN_HEAP_LIMIT = 64


class FrequencyIndex:
    """Keys grouped by access count, least recently used first within a count.

    Every access moves a key to a higher count, so the order in which keys joined
    a bucket is also the order of their last access. That gives the LRU tie-break
    for free.

    The textbook O(1) LFU only tracks the current minimum count, which works when
    new keys always start at 1. LeCaR re-inserts keys at one more than the count
    they were evicted with, so the minimum can move either way. A heap of bucket
    counts handles that: moving a key is O(1) dict work, plus a push, logarithmic in
    the number of distinct counts, when it opens a new bucket.
    """

    def __init__(self) -> None:
        self._counts: Dict[Key, int] = {}
        self._buckets: Dict[int, OrderedDict[Key, None]] = {}
        self._heap: List[int] = []  # may name buckets that have since emptied

    def __contains__(self, key: Key) -> bool:
        return key in self._counts

    def __len__(self) -> int:
        return len(self._counts)

    def add(self, key: Key, count: int = 1) -> None:
        """Insert a key as the most recently used one at ``count``."""
        if key in self._counts:
            raise KeyError(f"{key!r} is already indexed")
        self._place(key, count)

    def touch(self, key: Key) -> None:
        self._place(key, self.remove(key) + 1)

    def remove(self, key: Key) -> int:
        """Forget a key and return the count it had."""
        count = self._counts.pop(key)
        bucket = self._buckets[count]
        del bucket[key]
        if not bucket:
            del self._buckets[count]
        return count

    def least(self) -> Key:
        """The least frequent key, or the least recently used of several."""
        if not self._counts:
            raise KeyError("the index is empty")
        while self._heap[0] not in self._buckets:
            heapq.heappop(self._heap)
        return next(iter(self._buckets[self._heap[0]]))

    def _place(self, key: Key, count: int) -> None:
        self._counts[key] = count
        bucket = self._buckets.get(count)
        if bucket is None:
            bucket = self._buckets[count] = OrderedDict()
            self._open(count)
        bucket[key] = None

    def _open(self, count: int) -> None:
        heapq.heappush(self._heap, count)
        # A cache that only ever hits never calls least(), so without this the
        # heap would gain an entry per access for as long as the node runs.
        if len(self._heap) > max(_MIN_HEAP_LIMIT, 2 * len(self._buckets)):
            self._heap = sorted(self._buckets)
