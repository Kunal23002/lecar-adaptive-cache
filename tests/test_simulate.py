from __future__ import annotations

import math
import random
from functools import lru_cache

import numpy as np
import pytest

from lecarcache.bench.run import CACHE_SIZES, POLICIES, SEEDS, run_grid
from lecarcache.bench.simulate import NEVER, BeladyPolicy, next_use, simulate
from lecarcache.bench.workloads import WORKLOADS, make_workload
from lecarcache.policies import available_policies, make_policy
from lecarcache.policies.lru import LRUPolicy


def random_trace(seed, length=400, universe=40):
    """Skewed on even seeds, uniform on odd ones."""
    rng = np.random.default_rng(seed)
    draws = rng.random(length)
    return (draws ** (3 if seed % 2 == 0 else 1) * universe).astype(np.int64)


def brute_force_next_use(trace):
    trace = list(trace)
    return [
        next((j for j in range(i + 1, len(trace)) if trace[j] == key), NEVER)
        for i, key in enumerate(trace)
    ]


def fewest_misses(trace, capacity):
    """Try every choice of victim at every eviction."""

    @lru_cache(maxsize=None)
    def misses_from(position, resident):
        if position == len(trace):
            return 0
        key = trace[position]
        if key in resident:
            return misses_from(position + 1, resident)
        if len(resident) < capacity:
            return 1 + misses_from(position + 1, resident | {key})
        return 1 + min(
            misses_from(position + 1, resident - {victim} | {key}) for victim in resident
        )

    return misses_from(0, frozenset())


class SoonestPolicy(BeladyPolicy):
    """Belady turned upside down: evicts the key that is needed first."""

    def _pop_farthest(self):
        key = min(self._resident, key=self._resident.get)
        del self._resident[key]
        return key


@pytest.mark.parametrize("seed", range(6))
def test_next_use_matches_brute_force(seed):
    trace = random_trace(seed)
    assert next_use(trace).tolist() == brute_force_next_use(trace)


@pytest.mark.parametrize("trace", [[], [5], [5, 5], [1, 2, 3]])
def test_next_use_on_very_short_traces(trace):
    array = np.array(trace, dtype=np.int64)
    assert next_use(array).tolist() == brute_force_next_use(trace)


def test_belady_matches_an_exhaustive_search():
    rng = random.Random(0)
    for _ in range(150):
        capacity = rng.randint(1, 4)
        trace = [rng.randrange(6) for _ in range(rng.randint(1, 14))]
        result = simulate(np.array(trace), BeladyPolicy(capacity, trace))
        assert result.misses == fewest_misses(tuple(trace), capacity), (trace, capacity)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("capacity", [1, 4, 13])
def test_no_policy_beats_belady(seed, capacity):
    trace = random_trace(seed, length=1000)
    best = simulate(trace, BeladyPolicy(capacity, trace))
    assert best.eviction_accuracy == 1.0
    for name in available_policies():
        result = simulate(trace, make_policy(name, capacity))
        assert result.hits <= best.hits, name
        assert result.eviction_accuracy <= 1.0


@pytest.mark.parametrize("workload", WORKLOADS)
def test_belady_is_perfectly_accurate_on_every_workload(workload):
    trace = make_workload(workload, n_requests=30_000)
    result = simulate(trace, BeladyPolicy(100, trace))
    assert result.evictions > 0
    assert result.eviction_accuracy == 1.0


def test_belady_only_runs_on_its_own_trace():
    policy = BeladyPolicy(2, np.array([1, 2, 3]))
    policy.request(1)
    with pytest.raises(ValueError, match="trace it was built from"):
        policy.request(3)


def test_belady_forgets_removed_keys():
    policy = BeladyPolicy(2, np.array([1, 2, 1, 3, 2]))
    policy.request(1)
    policy.request(2)
    assert policy.remove(1)
    assert not policy.remove(1)
    assert 1 not in policy and len(policy) == 1
    assert policy.request(1) == (False, None)
    assert policy.request(3) == (False, 1)


def test_evicting_the_most_urgent_key_scores_one_over_n():
    # Every request from the 5 on evicts exactly the key requested next. The last
    # eviction has only keys that are never needed again, so it is a tie.
    trace = np.array([0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0])
    result = simulate(trace, SoonestPolicy(5, trace))
    assert result.evictions == 6
    assert result.eviction_accuracy == pytest.approx((5 * (1 / 5) + 1) / 6)


def test_accuracy_of_a_hand_worked_eviction():
    # LRU evicts key 1 at the request for 4. Next requests then: 1 at 4, 2 at 6, 3 at 5.
    trace = np.array([1, 2, 3, 4, 1, 3, 2])
    first = simulate(trace[:4], LRUPolicy(3))
    assert first.evictions == 1
    assert first.eviction_accuracy == 1.0  # cut here, no key is needed again: a tie
    result = simulate(trace, LRUPolicy(3))
    # Then 1 evicts 2 (needed at 6; 3 at 5, 4 never): 2 of 3. Then 3 hits. Then 2
    # evicts 4 (never needed, nor are the others): 3 of 3.
    assert result.hits == 1
    assert result.evictions == 3
    assert result.eviction_accuracy == pytest.approx((1 / 3 + 2 / 3 + 1) / 3)


@pytest.mark.parametrize("name", ["lru", "lfu", "learned"])
def test_accuracy_matches_its_definition(name):
    trace = random_trace(4)
    upcoming = brute_force_next_use(trace)
    policy = make_policy(name, 7)
    residents, scores = {}, []
    for position, key in enumerate(trace.tolist()):
        _, evicted = policy.request(key)
        if evicted is not None:
            needed = residents.values()
            scores.append(sum(n <= residents[evicted] for n in needed) / len(residents))
            del residents[evicted]
        residents[key] = upcoming[position]
    result = simulate(trace, make_policy(name, 7))
    assert result.evictions == len(scores)
    assert result.eviction_accuracy == pytest.approx(sum(scores) / len(scores), abs=1e-12)


def test_counts_add_up():
    trace = random_trace(0)
    result = simulate(trace, LRUPolicy(7))
    assert result.hits + result.misses == len(trace)
    assert result.evictions == result.misses - 7
    assert result.hit_ratio == result.hits / len(trace)
    assert result.window_hit_ratios == [] and result.window_w_lru == []


def test_scoring_can_be_switched_off():
    trace = random_trace(0)
    result = simulate(trace, LRUPolicy(7), accuracy=False)
    assert math.isnan(result.eviction_accuracy)
    assert result.hits == simulate(trace, LRUPolicy(7)).hits


def test_accuracy_is_undefined_without_evictions():
    assert math.isnan(simulate(np.array([1, 2, 1]), LRUPolicy(5)).eviction_accuracy)
    assert simulate(np.array([], dtype=np.int64), LRUPolicy(5)).hit_ratio == 0.0


def test_windows_cover_the_trace_including_a_short_last_one():
    trace = random_trace(2, length=250)
    result = simulate(trace, LRUPolicy(7), window=100)
    assert len(result.window_hit_ratios) == 3
    hits = np.dot(result.window_hit_ratios, [100, 100, 50])
    assert hits == pytest.approx(result.hits)


def test_lecar_weights_are_sampled_once_per_window():
    trace = random_trace(2, length=1000)
    result = simulate(trace, make_policy("lecar", 7), window=250)
    assert len(result.window_w_lru) == 4
    assert all(0 < weight < 1 for weight in result.window_w_lru)


def test_grid_has_one_ordered_row_per_combination():
    options = dict(
        workloads=["zipfian", "bursty"], sizes=[100], policies=["lecar", "belady"], seeds=[0, 1]
    )
    table = run_grid(**options, jobs=2, n_requests=5000)
    assert list(table.columns) == [
        "workload", "cache_size", "policy", "seed", "hit_ratio", "eviction_accuracy", "evictions",
    ]
    assert table[["workload", "policy", "seed"]].values.tolist() == [
        [workload, policy, seed]
        for workload in options["workloads"]
        for policy in options["policies"]
        for seed in options["seeds"]
    ]
    assert (table.loc[table["policy"] == "belady", "eviction_accuracy"] == 1.0).all()
    trace = make_workload("bursty", n_requests=5000, seed=1)
    alone = simulate(trace, make_policy("lecar", 100, seed=1))
    row = table.query("workload == 'bursty' and policy == 'lecar' and seed == 1").iloc[0]
    assert (row["hit_ratio"], row["evictions"]) == (alone.hit_ratio, alone.evictions)


def test_the_default_grid_is_the_published_one():
    assert CACHE_SIZES == (100, 200, 500, 1000)
    assert SEEDS == (0, 1, 2, 3, 4)
    assert set(POLICIES) == {"lru", "lfu", "arc", "lecar", "learned", "belady"}
