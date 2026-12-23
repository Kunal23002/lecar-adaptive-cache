"""LeCaR: learning cache replacement (Vietri et al., HotStorage '18).

Two experts watch the same cache. LRU would evict the key unused for longest, LFU
the key used least often. Each eviction follows one of them, picked at random in
proportion to its weight, and the key goes into that expert's history. If the key
is asked for again while it is still there, the expert was wrong, so the other
one gains weight. The sooner the key comes back, the larger the correction.

The steps follow the paper's Algorithms 1 and 2, apart from these details:

- Weights stay within [0.01, 0.99], as in the authors' code. Learning only ever
  multiplies a weight, so one that reached zero could never grow again.
- When both experts name the same victim, no history is written, also as in the
  authors' code. Algorithm 1 would record it, but following the other expert would
  have changed nothing.
- LFU breaks ties by evicting the least recently used key. The authors' code
  breaks them by page id, which means nothing for arbitrary cache keys.
"""

from __future__ import annotations

import math
import random
from collections import OrderedDict
from typing import Any, Dict, NamedTuple, Optional

from .base import EvictionPolicy, Key
from .frequency import FrequencyIndex

MIN_WEIGHT = 0.01
MAX_WEIGHT = 0.99


class Ghost(NamedTuple):
    """What is remembered about a key after its eviction."""

    frequency: int
    evicted_at: int


class LeCaRPolicy(EvictionPolicy):
    """``history_size`` is per expert and defaults to half the capacity."""

    name = "lecar"

    def __init__(
        self,
        capacity: int,
        learning_rate: float = 0.45,
        discount_rate: Optional[float] = None,
        history_size: Optional[int] = None,
        initial_w_lru: float = 0.5,
        seed: int = 0,
    ) -> None:
        super().__init__(capacity)
        if discount_rate is None:
            discount_rate = 0.005 ** (1 / capacity)
        if history_size is None:
            history_size = max(1, capacity // 2)
        if learning_rate < 0:
            raise ValueError("learning_rate must not be negative")
        if not 0 < discount_rate <= 1:
            raise ValueError("discount_rate must be in (0, 1]")
        if history_size < 1:
            raise ValueError("history_size must be at least 1")
        if not MIN_WEIGHT <= initial_w_lru <= MAX_WEIGHT:
            raise ValueError(f"initial_w_lru must be in [{MIN_WEIGHT}, {MAX_WEIGHT}]")

        self.learning_rate = learning_rate
        self.discount_rate = discount_rate
        self.history_size = history_size
        self.w_lru = initial_w_lru
        self.w_lfu = 1.0 - initial_w_lru

        self._recency: OrderedDict[Key, None] = OrderedDict()  # least recent first
        self._frequency = FrequencyIndex()
        self._history_lru: OrderedDict[Key, Ghost] = OrderedDict()  # oldest first
        self._history_lfu: OrderedDict[Key, Ghost] = OrderedDict()
        self._clock = 0  # requests seen
        self._random = random.Random(seed)

        self._regrets_lru = 0
        self._regrets_lfu = 0
        self._evictions_lru = 0
        self._evictions_lfu = 0
        self._evictions_agreed = 0

    def __contains__(self, key: Key) -> bool:
        return key in self._recency

    def __len__(self) -> int:
        return len(self._recency)

    def touch(self, key: Key) -> None:
        self._recency.move_to_end(key)
        self._frequency.touch(key)
        self._clock += 1

    def admit(self, key: Key) -> Optional[Key]:
        if key in self._recency:
            raise KeyError(f"{key!r} is already resident")
        self._clock += 1
        # Learn first, so that this miss already counts in the choice of victim.
        frequency = self._learn_from_miss(key)
        victim = self._evict() if len(self) >= self.capacity else None
        self._recency[key] = None
        self._frequency.add(key, frequency)
        return victim

    def remove(self, key: Key) -> bool:
        if key not in self._recency:
            return False
        del self._recency[key]
        self._frequency.remove(key)
        return True

    def stats(self) -> Dict[str, Any]:
        """``regrets_lru`` counts misses LRU caused; ``evictions_lru`` leaves out agreed ones."""
        return {
            "w_lru": self.w_lru,
            "w_lfu": self.w_lfu,
            "ghost_lru": len(self._history_lru),
            "ghost_lfu": len(self._history_lfu),
            "regrets_lru": self._regrets_lru,
            "regrets_lfu": self._regrets_lfu,
            "evictions_lru": self._evictions_lru,
            "evictions_lfu": self._evictions_lfu,
            "evictions_agreed": self._evictions_agreed,
        }

    def _learn_from_miss(self, key: Key) -> int:
        """Blame the expert that evicted ``key``, if any. Returns its starting frequency."""
        if key in self._history_lru:
            ghost = self._history_lru.pop(key)
            self._regrets_lru += 1
            self._update_weights(regret_lru=self._regret(ghost))
        elif key in self._history_lfu:
            ghost = self._history_lfu.pop(key)
            self._regrets_lfu += 1
            self._update_weights(regret_lfu=self._regret(ghost))
        else:
            return 1
        return ghost.frequency + 1

    def _regret(self, ghost: Ghost) -> float:
        return self.discount_rate ** (self._clock - ghost.evicted_at)

    def _update_weights(self, regret_lru: float = 0.0, regret_lfu: float = 0.0) -> None:
        """Each expert gains from the *other* one's regret."""
        w_lru = self.w_lru * math.exp(self.learning_rate * regret_lfu)
        w_lfu = self.w_lfu * math.exp(self.learning_rate * regret_lru)
        self.w_lru = min(MAX_WEIGHT, max(MIN_WEIGHT, w_lru / (w_lru + w_lfu)))
        self.w_lfu = 1.0 - self.w_lru

    def _evict(self) -> Key:
        lru_choice = next(iter(self._recency))
        lfu_choice = self._frequency.least()
        if lru_choice == lfu_choice:
            victim, history = lru_choice, None
            self._evictions_agreed += 1
        elif self._random.random() < self.w_lru:
            victim, history = lru_choice, self._history_lru
            self._evictions_lru += 1
        else:
            victim, history = lfu_choice, self._history_lfu
            self._evictions_lfu += 1

        del self._recency[victim]
        frequency = self._frequency.remove(victim)
        if history is not None:
            history[victim] = Ghost(frequency, self._clock)
            if len(history) > self.history_size:
                history.popitem(last=False)
        return victim
