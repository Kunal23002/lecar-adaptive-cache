"""Eviction by a small regression model trained to imitate Belady's MIN.

Belady evicts the key whose next request is farthest away. That distance is unknown
online, so a model estimates it from how a key has been requested so far. Training
needs scikit-learn (see ``bench/train.py``); running the result needs only NumPy.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .base import EvictionPolicy, Key

MODEL_PATH = Path(__file__).with_name("model.json")

FEATURES = (
    "log_age",  # since the last request
    "log_frequency",
    "log_last_gap",  # between the last two requests
    "never_rerequested",
    "log_mean_gap",  # moving average, favouring recent gaps
    "log_time_since_first",
)
_GAP_SMOOTHING = 0.5

# Columns of the request history kept for each key.
LAST, COUNT, GAP, MEAN_GAP, FIRST = range(5)


def make_features(history: np.ndarray, now: float, capacity: int) -> np.ndarray:
    """Turn rows of request history into model inputs.

    Times are divided by the capacity. A cache of N keys turns over in some multiple
    of N requests, so "3 N ago" means much the same at any size and one model can
    serve them all.
    """
    single = history[:, COUNT] == 1
    # A key seen once has no gap. Zero is a neutral stand-in; the flag tells the
    # model to disregard it.
    gaps = np.where(single[:, None], capacity, history[:, (GAP, MEAN_GAP)])
    return np.column_stack(
        (
            np.log2((now - history[:, LAST]) / capacity),
            np.log2(history[:, COUNT]),
            np.log2(gaps[:, 0] / capacity),
            single,
            np.log2(gaps[:, 1] / capacity),
            np.log2((now - history[:, FIRST]) / capacity),
        )
    )


class DistanceModel:
    """Feed-forward network with ReLU hidden layers; a linear model is one with none."""

    def __init__(
        self,
        mean: Sequence[float],
        scale: Sequence[float],
        layers: Sequence[Tuple[Sequence[Sequence[float]], Sequence[float]]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._mean = np.asarray(mean, dtype=np.float64)
        self._scale = np.asarray(scale, dtype=np.float64)
        self._layers = [
            (np.asarray(weights, dtype=np.float64), np.asarray(bias, dtype=np.float64))
            for weights, bias in layers
        ]
        self.metadata = metadata or {}

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predicted log2(requests until next use / capacity), one per row."""
        activations = (features - self._mean) / self._scale
        for weights, bias in self._layers[:-1]:
            activations = np.maximum(activations @ weights + bias, 0.0)
        weights, bias = self._layers[-1]
        return (activations @ weights + bias)[:, 0]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metadata": self.metadata,
            "mean": self._mean.tolist(),
            "scale": self._scale.tolist(),
            "layers": [
                {"weights": weights.tolist(), "bias": bias.tolist()}
                for weights, bias in self._layers
            ],
        }

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "DistanceModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        layers = [(layer["weights"], layer["bias"]) for layer in data["layers"]]
        return cls(data["mean"], data["scale"], layers, data["metadata"])


@lru_cache(maxsize=1)
def _default_model() -> DistanceModel:
    return DistanceModel.load()


class LearnedPolicy(EvictionPolicy):
    """Sample some resident keys and evict the one predicted to be needed last.

    Scoring a sample instead of the whole cache keeps the cost of an eviction
    independent of capacity, the same trade Redis makes for its approximate LRU.
    ``model`` is anything with ``predict(features)``; the default is the trained one.
    """

    name = "learned"

    def __init__(
        self, capacity: int, model: Any = None, sample_size: int = 32, seed: int = 0
    ) -> None:
        super().__init__(capacity)
        if sample_size < 1:
            raise ValueError("sample_size must be at least 1")
        self._model = model if model is not None else _default_model()
        self._sample_size = sample_size
        # Synthetic traces are drawn from default_rng(seed). Given a trace's own seed,
        # a policy must not sample with the numbers that decide its future requests.
        self._rng = np.random.default_rng((seed, 1))
        self._clock = 0
        self._evictions = 0
        # Residents fill slots 0..len-1 with no holes, so a random slot is a random key.
        self._keys: List[Key] = []
        self._slot: Dict[Key, int] = {}
        self._history = np.empty((capacity, 5), dtype=np.float64)
        # History outlives eviction for a while: a key that keeps coming back should
        # not look new each time.
        self._evicted_history: "OrderedDict[Key, np.ndarray]" = OrderedDict()

    def __contains__(self, key: Key) -> bool:
        return key in self._slot

    def __len__(self) -> int:
        return len(self._keys)

    def touch(self, key: Key) -> None:
        slot = self._slot[key]
        self._clock += 1
        self._history[slot] = self._after_request(self._history[slot])

    def admit(self, key: Key) -> Optional[Key]:
        if key in self._slot:
            raise KeyError(f"{key!r} is already resident")
        self._clock += 1
        past = self._evicted_history.pop(key, None)
        victim = self._evict() if len(self._keys) >= self.capacity else None

        slot = len(self._keys)
        self._keys.append(key)
        self._slot[key] = slot
        if past is None:
            self._history[slot] = (self._clock, 1, 0, 0, self._clock)
        else:
            self._history[slot] = self._after_request(past)
        return victim

    def remove(self, key: Key) -> bool:
        if key not in self._slot:
            return False
        self._vacate(self._slot[key])
        return True

    def stats(self) -> Dict[str, Any]:
        return {
            "sample_size": self._sample_size,
            "evictions": self._evictions,
            "remembered": len(self._evicted_history),
        }

    def _after_request(self, row: np.ndarray) -> Tuple[float, ...]:
        last, count, _, mean_gap, first = row.tolist()
        gap = self._clock - last
        if count > 1:
            mean_gap += _GAP_SMOOTHING * (gap - mean_gap)
        else:
            mean_gap = gap
        return self._clock, count + 1, gap, mean_gap, first

    def _sample_slots(self) -> np.ndarray:
        resident = len(self._keys)
        if resident <= self._sample_size:
            return np.arange(resident)
        return self._rng.choice(resident, size=self._sample_size, replace=False, shuffle=False)

    def _predict(self, slots: np.ndarray) -> np.ndarray:
        features = make_features(self._history[slots], self._clock, self.capacity)
        return self._model.predict(features)

    def _evict(self) -> Key:
        slots = self._sample_slots()
        slot = int(slots[np.argmax(self._predict(slots))])
        victim = self._keys[slot]
        self._evicted_history[victim] = self._history[slot].copy()
        if len(self._evicted_history) > self.capacity:
            self._evicted_history.popitem(last=False)
        self._vacate(slot)
        self._evictions += 1
        return victim

    def _vacate(self, slot: int) -> None:
        """Free a slot by moving the last resident into it."""
        del self._slot[self._keys[slot]]
        last_key = self._keys.pop()
        if slot < len(self._keys):
            self._keys[slot] = last_key
            self._slot[last_key] = slot
            self._history[slot] = self._history[len(self._keys)]
