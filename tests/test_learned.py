from __future__ import annotations

import json
import random
import subprocess
import sys

import numpy as np
import pytest

from lecarcache.bench.run import SEEDS
from lecarcache.bench.simulate import NEVER, simulate
from lecarcache.bench.workloads import make_workload
from lecarcache.policies import make_policy
from lecarcache.policies.learned import (
    FEATURES,
    MODEL_PATH,
    DistanceModel,
    LearnedPolicy,
    make_features,
)
from lecarcache.policies.lru import LRUPolicy


class Rule:
    """A hand-written stand-in for a trained model."""

    def __init__(self, score):
        self.predict = score


def oldest(features):
    return features[:, FEATURES.index("log_age")]


def rarest(features):
    return -features[:, FEATURES.index("log_frequency")]


def test_features_of_known_histories():
    # Columns: last request, count, last gap, mean gap, first request.
    history = np.array([[92.0, 1, 0, 0, 92], [98.0, 4, 2, 8, 36]])
    once, often = make_features(history, now=100, capacity=4)
    assert dict(zip(FEATURES, once)) == {
        "log_age": 1,
        "log_frequency": 0,
        "log_last_gap": 0,
        "never_rerequested": 1,
        "log_mean_gap": 0,
        "log_time_since_first": 1,
    }
    assert dict(zip(FEATURES, often)) == {
        "log_age": -1,
        "log_frequency": 2,
        "log_last_gap": -1,
        "never_rerequested": 0,
        "log_mean_gap": 1,
        "log_time_since_first": 4,
    }


def test_features_do_not_depend_on_scale():
    history = np.array([[92.0, 1, 0, 0, 92], [98.0, 4, 2, 8, 36]])
    stretched = history * [16, 1, 16, 16, 16]
    assert np.allclose(make_features(history, 100, 4), make_features(stretched, 1600, 64))


@pytest.mark.parametrize("capacity", [1, 2, 9, 30])
def test_sampling_everything_by_age_is_exactly_lru(capacity):
    trace = make_workload("zipfian", n_requests=3000, universe=200)
    learned = LearnedPolicy(capacity, model=Rule(oldest), sample_size=capacity)
    lru = LRUPolicy(capacity)
    for key in trace.tolist():
        assert learned.request(key) == lru.request(key)


def test_resident_set_survives_random_operations():
    rng = random.Random(1)
    policy = LearnedPolicy(8, sample_size=4)
    resident = set()
    for _ in range(4000):
        key = b"key-%d" % rng.randrange(25)
        if rng.random() < 0.2:
            assert policy.remove(key) == (key in resident)
            resident.discard(key)
            continue
        hit, evicted = policy.request(key)
        assert hit == (key in resident)
        assert (evicted is not None) == (not hit and len(resident) == 8)
        if evicted is not None:
            assert evicted in resident and evicted != key
            resident.remove(evicted)
        resident.add(key)
        assert len(policy) == len(resident)
        assert all(member in policy for member in resident)
        assert policy.stats()["remembered"] <= 8
    json.dumps(policy.stats())


def test_misuse_raises_key_error():
    policy = LearnedPolicy(2)
    policy.admit("a")
    with pytest.raises(KeyError):
        policy.admit("a")
    with pytest.raises(KeyError):
        policy.touch("b")
    with pytest.raises(ValueError):
        LearnedPolicy(2, sample_size=0)


def test_frequency_is_remembered_across_an_eviction():
    policy = LearnedPolicy(2, model=Rule(rarest))
    for key in ["a", "a", "a", "b", "b", "b", "b"]:
        policy.request(key)
    assert policy.request("c") == (False, "a")
    assert policy.request("a") == (False, "c")
    assert policy.request("a") == (True, None)
    # "a" now counts 5 against 4 for "b"; without its past it would count 2.
    assert policy.request("c") == (False, "b")


def test_removed_keys_are_forgotten():
    policy = LearnedPolicy(2, model=Rule(rarest))
    for key in ["a", "a", "a", "b", "b"]:
        policy.request(key)
    assert policy.remove("a")
    assert policy.stats()["remembered"] == 0
    policy.admit("a")  # starts again from one request, so it is now the rarest
    assert policy.admit("c") == "a"


def test_model_only_sees_a_sample():
    seen = []

    def record(features):
        seen.append(features.shape)
        return features[:, 0]

    policy = LearnedPolicy(100, model=Rule(record), sample_size=32)
    for key in range(120):
        policy.request(key)
    assert seen == [(32, len(FEATURES))] * 20


def test_a_seed_fixes_the_choices():
    trace = make_workload("bursty", n_requests=5000, seed=1500)

    def victims(seed):
        policy = LearnedPolicy(100, seed=seed)
        return [policy.request(key)[1] for key in trace.tolist()]

    assert victims(1) == victims(1)
    assert victims(1) != victims(2)


def test_sampling_does_not_replay_the_random_numbers_behind_the_trace(monkeypatch):
    """The grid gives a trace and its policies the same seed; their draws must differ."""
    started = []
    make_generator = np.random.default_rng

    def spy(seed):
        generator = make_generator(seed)
        started.append(generator.bit_generator.state["state"])
        return generator

    monkeypatch.setattr(np.random, "default_rng", spy)
    make_workload("zipfian", n_requests=10, seed=1500)
    LearnedPolicy(100, seed=1500)
    of_trace, of_policy = started
    assert of_trace != of_policy


def test_model_survives_a_round_trip_through_json(tmp_path):
    rng = np.random.default_rng(0)
    layers = [
        (rng.normal(size=(6, 3)), rng.normal(size=3)),
        (rng.normal(size=(3, 1)), rng.normal(size=1)),
    ]
    model = DistanceModel(rng.normal(size=6), np.ones(6), layers, {"note": "test"})
    model.save(tmp_path / "model.json")
    loaded = DistanceModel.load(tmp_path / "model.json")
    features = rng.normal(size=(10, 6))
    assert np.array_equal(loaded.predict(features), model.predict(features))
    assert loaded.metadata == {"note": "test"}


def test_shipped_model_never_saw_the_evaluation_seeds():
    metadata = DistanceModel.load().metadata
    assert metadata["features"] == list(FEATURES)
    used = set(metadata["training_seeds"]) | set(metadata["validation_seeds"])
    assert min(used) >= 1000
    assert not used & set(SEEDS)
    assert not set(metadata["training_seeds"]) & set(metadata["validation_seeds"])


@pytest.mark.parametrize("workload", ["zipfian", "bursty"])
def test_shipped_model_beats_both_simple_rules(workload):
    trace = make_workload(workload, n_requests=30_000, seed=3000)
    hits = {name: simulate(trace, make_policy(name, 200)).hits for name in ("learned", "lru", "lfu")}
    assert hits["learned"] > max(hits["lru"], hits["lfu"])


def test_inference_does_not_import_scikit_learn():
    code = (
        "import sys; from lecarcache.policies import make_policy;"
        "p = make_policy('learned', 2); [p.request(k) for k in range(5)];"
        "sys.exit('sklearn' in sys.modules)"
    )
    environment = {"PYTHONPATH": str(MODEL_PATH.parents[2])}
    assert subprocess.run([sys.executable, "-c", code], env=environment).returncode == 0


@pytest.mark.parametrize("fit_name", ["fit_ridge", "fit_mlp"])
def test_numpy_inference_matches_scikit_learn(fit_name):
    pytest.importorskip("sklearn")
    from lecarcache.bench import train

    rng = np.random.default_rng(0)
    features = rng.normal(loc=2, scale=[1, 2, 3, 1, 0.1, 5], size=(600, 6))
    labels = features[:, 0] - np.abs(features[:, 1])
    options = {"hidden": (8, 4), "epochs": 3} if fit_name == "fit_mlp" else {}
    fitted = getattr(train, fit_name)(train.Examples(features, labels), **options)
    unseen = rng.normal(size=(200, 6))
    ours = train.to_distance_model(fitted).predict(unseen)
    assert np.allclose(ours, fitted.predict(unseen), rtol=0, atol=1e-10)


def test_recorded_labels_are_the_true_distances(monkeypatch):
    pytest.importorskip("sklearn")
    from lecarcache.bench import train

    monkeypatch.setattr(train, "RECORD_EVERY", 1)
    capacity = 6
    trace = make_workload("zipfian", n_requests=1500, universe=60, seed=1000)
    keys = trace.tolist()
    policy = train._Recorder(capacity, Rule(oldest), 0, trace)
    expected = []
    for position, key in enumerate(keys):
        if key not in policy and len(policy) == capacity:
            if position + 1 <= len(keys) - capacity * 64:
                for resident in policy._keys:  # a full sample is in slot order
                    ahead = keys[position:]
                    distance = ahead.index(resident) if resident in ahead else NEVER
                    expected.append(np.clip(np.log2(distance / capacity), -3, 6))
        policy.request(key)
    labels = np.concatenate([examples.labels for examples in policy.recorded])
    assert len(expected) > 100
    assert np.allclose(labels, expected)
