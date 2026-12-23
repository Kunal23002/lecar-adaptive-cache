"""Train the learned policy's distance model and write ``policies/model.json``.

    python -m lecarcache.bench.train

Examples come from caches replaying training traces. Whenever such a cache evicts,
the keys it sampled become rows of features, labelled with how far away their next
request really was. The first round lets simple rules do the evicting. A model
trained on that alone would go on to face resident sets those rules never left
behind, so the second round adds examples collected while the first model evicts
(the idea behind DAgger).

The exported model is the one with the best simulated hit ratio on validation seeds.
Training, validation and evaluation seeds never overlap.
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ..policies.learned import (
    FEATURES,
    LAST,
    MODEL_PATH,
    DistanceModel,
    LearnedPolicy,
    make_features,
)
from .simulate import next_use, simulate
from .workloads import WORKLOADS, make_workload

TRAIN_SEEDS = (1000, 1001)
VALIDATION_SEEDS = (2000, 2001)
# Deliberately not the evaluation sizes: the features are meant to carry over.
CACHE_SIZES = (128, 256, 512, 1024)
# log2 of the distance in cache capacities. A key needed within N/8 requests is a bad
# victim however soon it is, and past 64 N the traces are too short to tell.
LABEL_RANGE = (-3, 6)
# Evictions close together sample much the same keys, so keep only some of them.
RECORD_EVERY = 307
RESULTS = Path("docs/results")


class _Recency:
    def predict(self, features: np.ndarray) -> np.ndarray:
        return features[:, FEATURES.index("log_age")]


class _Frequency:
    def predict(self, features: np.ndarray) -> np.ndarray:
        return -features[:, FEATURES.index("log_frequency")]


class _Random:
    def __init__(self) -> None:
        self._rng = np.random.default_rng(0)

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self._rng.random(len(features))


class Examples(NamedTuple):
    features: np.ndarray
    labels: np.ndarray

    @classmethod
    def concatenate(cls, parts: Sequence["Examples"]) -> "Examples":
        return cls(*(np.concatenate(arrays) for arrays in zip(*parts)))


class _Recorder(LearnedPolicy):
    """A learned policy that keeps some of the samples it saw, with the true answers."""

    def __init__(self, capacity: int, model: Any, seed: int, trace: np.ndarray) -> None:
        super().__init__(capacity, model=model, seed=seed)
        self._upcoming = next_use(trace)
        # Later than this, "no further request" may only mean that the trace ended.
        self._last_reliable = len(trace) - capacity * 2 ** LABEL_RANGE[1]
        self.recorded: List[Examples] = []

    def _predict(self, slots: np.ndarray) -> np.ndarray:
        if self._evictions % RECORD_EVERY == 0 and self._clock <= self._last_reliable:
            rows = self._history[slots]
            # The clock ticks once per request, so request number t is at index t - 1.
            upcoming = self._upcoming[rows[:, LAST].astype(np.int64) - 1]
            distance = (upcoming - (self._clock - 1)) / self.capacity
            self.recorded.append(
                Examples(
                    make_features(rows, self._clock, self.capacity).astype(np.float32),
                    np.clip(np.log2(distance), *LABEL_RANGE).astype(np.float32),
                )
            )
        return super()._predict(slots)


class _Run(NamedTuple):
    workload: str
    seed: int
    capacity: int
    model: Any


def _collect(run: _Run) -> Examples:
    trace = make_workload(run.workload, seed=run.seed)
    policy = _Recorder(run.capacity, run.model, run.seed, trace)
    for key in trace.tolist():
        policy.request(key)
    return Examples.concatenate(policy.recorded)


def _validate(run: _Run) -> Tuple[float, float]:
    trace = make_workload(run.workload, seed=run.seed)
    result = simulate(trace, LearnedPolicy(run.capacity, model=run.model, seed=run.seed))
    return result.hit_ratio, result.eviction_accuracy


def _runs(models: Sequence[Any], seeds: Sequence[int]) -> List[_Run]:
    return [
        _Run(workload, seed, capacity, model)
        for model in models
        for workload in WORKLOADS
        for seed in seeds
        for capacity in CACHE_SIZES
    ]


def fit_ridge(examples: Examples) -> Pipeline:
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(*examples)


def fit_mlp(
    examples: Examples, hidden: Tuple[int, ...] = (32, 16), epochs: int = 20
) -> Pipeline:
    network = MLPRegressor(
        hidden_layer_sizes=hidden,
        batch_size=512,
        max_iter=epochs,
        n_iter_no_change=epochs,
        random_state=0,
    )
    with warnings.catch_warnings():
        # The epoch count is fixed, so stopping before convergence is expected.
        warnings.simplefilter("ignore", ConvergenceWarning)
        return make_pipeline(StandardScaler(), network).fit(*examples)


def fit_trees(examples: Examples) -> HistGradientBoostingRegressor:
    """What a much larger model gets out of the same features. Never exported."""
    return HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(*examples)


def to_distance_model(
    pipeline: Pipeline, metadata: Optional[Dict[str, Any]] = None
) -> DistanceModel:
    """Copy a fitted scaler and Ridge or MLP into the NumPy-only model."""
    scaler, regressor = (step for _, step in pipeline.steps)
    if isinstance(regressor, Ridge):
        layers = [(regressor.coef_[:, np.newaxis], [regressor.intercept_])]
    else:
        layers = list(zip(regressor.coefs_, regressor.intercepts_))
    return DistanceModel(scaler.mean_, scaler.scale_, layers, metadata)


FITTERS = {"ridge": fit_ridge, "mlp": fit_mlp, "gradient_boosting": fit_trees}


def _compare(pool: Any, round_number: int, train: Examples, held_out: Examples) -> pd.DataFrame:
    """Fit every candidate and score it by regression error and by what it does to a cache."""
    rows = []
    for name, fit in FITTERS.items():
        started = time.perf_counter()
        # Small matrices: BLAS threads cost far more in hand-offs than they save.
        with threadpool_limits(1, user_api="blas"):
            fitted = fit(train)
        seconds = time.perf_counter() - started
        predicted = fitted.predict(held_out.features)
        row = {
            "model": name,
            "round": round_number,
            "training_examples": len(train.labels),
            "fit_seconds": round(seconds, 1),
            "rmse": mean_squared_error(held_out.labels, predicted) ** 0.5,
            "r2": r2_score(held_out.labels, predicted),
            "fitted": fitted,
        }
        if name != "gradient_boosting":  # about a millisecond per eviction: too slow to replay
            runs = _runs([to_distance_model(fitted)], VALIDATION_SEEDS)
            hit_ratios, accuracies = zip(*pool.map(_validate, runs, chunksize=1))
            row["hit_ratio"] = np.mean(hit_ratios)
            row["eviction_accuracy"] = np.mean(accuracies)
            for workload in WORKLOADS:
                row[f"hit_ratio_{workload}"] = np.mean(
                    [ratio for run, ratio in zip(runs, hit_ratios) if run.workload == workload]
                )
        rows.append(row)
        print(
            f"round {round_number}, {name}: rmse {row['rmse']:.3f}, r2 {row['r2']:.3f}, "
            f"hit ratio {row.get('hit_ratio', float('nan')):.4f}",
            flush=True,
        )
    return pd.DataFrame(rows)


def _importance(fitted: Pipeline, held_out: Examples) -> pd.DataFrame:
    """How much R^2 is lost when one feature's column is shuffled."""
    result = permutation_importance(fitted, *held_out, n_repeats=5, random_state=0)
    table = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return table.sort_values("importance_mean", ascending=False)


def train(jobs: int, model_path: Path = MODEL_PATH, results: Path = RESULTS) -> None:
    def collect(models: Sequence[Any], seeds: Sequence[int]) -> Examples:
        return Examples.concatenate(pool.map(_collect, _runs(models, seeds), chunksize=1))

    # Spawn, because forking a process that has already started BLAS threads can hang.
    with get_context("spawn").Pool(jobs, initializer=threadpool_limits, initargs=(1,)) as pool:
        rules = [_Recency(), _Frequency(), _Random()]
        examples = collect(rules, TRAIN_SEEDS)
        held_out = collect(rules, VALIDATION_SEEDS)
        first = _compare(pool, 1, examples, held_out)

        first_mlp = first.loc[first["model"] == "mlp", "fitted"].item()
        followed = collect([to_distance_model(first_mlp)], TRAIN_SEEDS)
        second = _compare(pool, 2, Examples.concatenate([examples, followed]), held_out)

    comparison = pd.concat([first, second], ignore_index=True)
    best = comparison["hit_ratio"].idxmax()  # skips the trees, which have none
    comparison["exported"] = comparison.index == best
    chosen = comparison.loc[best]

    metadata = {
        "model": chosen["model"],
        "features": list(FEATURES),
        "target": "log2(requests until next use / capacity)",
        "target_range": list(LABEL_RANGE),
        "training_seeds": list(TRAIN_SEEDS),
        "validation_seeds": list(VALIDATION_SEEDS),
        "workloads": list(WORKLOADS),
        "cache_sizes": list(CACHE_SIZES),
        "collection_rounds": int(chosen["round"]),
        "training_examples": int(chosen["training_examples"]),
        "validation": {
            score: round(float(chosen[score]), 4)
            for score in ("rmse", "r2", "hit_ratio", "eviction_accuracy")
        },
        "sklearn_version": sklearn.__version__,
    }
    to_distance_model(chosen["fitted"], metadata).save(model_path)

    results.mkdir(parents=True, exist_ok=True)
    comparison.drop(columns="fitted").to_csv(
        results / "model_comparison.csv", index=False, float_format="%.4f"
    )
    _importance(chosen["fitted"], held_out).to_csv(
        results / "feature_importance.csv", index=False, float_format="%.4f"
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train the learned eviction policy.")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--results", type=Path, default=RESULTS)
    options = parser.parse_args(argv)
    started = time.perf_counter()
    train(options.jobs, options.model, options.results)
    print(f"done in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
