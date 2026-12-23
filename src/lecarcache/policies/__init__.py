"""Eviction policies, looked up by name."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from .arc import ARCPolicy
from .base import EvictionPolicy
from .learned import LearnedPolicy
from .lecar import LeCaRPolicy
from .lfu import LFUPolicy
from .lru import LRUPolicy

_REGISTRY: Dict[str, Callable[..., EvictionPolicy]] = {
    "lru": LRUPolicy,
    "lfu": LFUPolicy,
    "arc": ARCPolicy,
    "lecar": LeCaRPolicy,
    "learned": LearnedPolicy,
}


def available_policies() -> List[str]:
    return list(_REGISTRY)


def make_policy(name: str, capacity: int, **options: Any) -> EvictionPolicy:
    """Build a policy by name, e.g. ``make_policy("lecar", 1000, seed=7)``."""
    try:
        factory = _REGISTRY[name.lower()]
    except KeyError:
        raise ValueError(
            f"unknown policy {name!r}; choose from {', '.join(_REGISTRY)}"
        ) from None
    return factory(capacity, **options)


__all__ = [
    "ARCPolicy",
    "EvictionPolicy",
    "LFUPolicy",
    "LRUPolicy",
    "LeCaRPolicy",
    "LearnedPolicy",
    "available_policies",
    "make_policy",
]
