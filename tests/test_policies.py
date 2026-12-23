"""LRU, LFU, ARC and LeCaR against slow references that are easy to check by eye."""

from __future__ import annotations

import json
import math
import random
from collections import OrderedDict

import pytest

from lecarcache.policies import make_policy
from lecarcache.policies.frequency import FrequencyIndex

CLASSIC = ["lru", "lfu", "arc", "lecar"]
CAPACITIES = [1, 2, 3, 5, 8, 21, 64]


# References: plain lists and full scans. Lists run from least to most recent.


class NaiveLRU:
    def __init__(self, capacity):
        self.capacity = capacity
        self.keys = []

    def resident(self):
        return set(self.keys)

    def request(self, key):
        if key in self.keys:
            self.keys.remove(key)
            self.keys.append(key)
            return True, None
        victim = self.keys.pop(0) if len(self.keys) == self.capacity else None
        self.keys.append(key)
        return False, victim

    def remove(self, key):
        if key in self.keys:
            self.keys.remove(key)

    def stats(self):
        return {}


class NaiveLFU:
    def __init__(self, capacity):
        self.capacity = capacity
        self.now = 0
        self.rows = []  # [key, count, last access]

    def resident(self):
        return {row[0] for row in self.rows}

    def request(self, key):
        self.now += 1
        for row in self.rows:
            if row[0] == key:
                row[1] += 1
                row[2] = self.now
                return True, None
        victim = None
        if len(self.rows) == self.capacity:
            coldest = min(self.rows, key=lambda row: (row[1], row[2]))
            self.rows.remove(coldest)
            victim = coldest[0]
        self.rows.append([key, 1, self.now])
        return False, victim

    def remove(self, key):
        self.rows = [row for row in self.rows if row[0] != key]

    def stats(self):
        return {}


class NaiveARC:
    """Figure 4 of the paper, case by case.

    Until something is removed, REPLACE runs exactly where the paper calls it, with
    no check for a free slot. That checks the claim in arc.py that evicting only
    when full is the same algorithm.
    """

    def __init__(self, capacity):
        self.c = capacity
        self.p = 0.0
        self.t1, self.t2, self.b1, self.b2 = [], [], [], []
        self.removed_any = False

    def resident(self):
        return set(self.t1 + self.t2)

    def replace(self, key):
        if self.removed_any and len(self.t1) + len(self.t2) < self.c:
            return None
        if self.t1 and (
            (key in self.b2 and len(self.t1) == self.p) or len(self.t1) > self.p
        ):
            victim = self.t1.pop(0)
            self.b1.append(victim)
        else:
            victim = self.t2.pop(0)
            self.b2.append(victim)
        return victim

    def request(self, key):
        for resident in (self.t1, self.t2):
            if key in resident:
                resident.remove(key)
                self.t2.append(key)
                return True, None

        if key in self.b1:
            step = 1 if len(self.b1) >= len(self.b2) else len(self.b2) / len(self.b1)
            self.p = min(self.p + step, self.c)
            victim = self.replace(key)
            self.b1.remove(key)
            self.t2.append(key)
            return False, victim

        if key in self.b2:
            step = 1 if len(self.b2) >= len(self.b1) else len(self.b1) / len(self.b2)
            self.p = max(self.p - step, 0)
            victim = self.replace(key)
            self.b2.remove(key)
            self.t2.append(key)
            return False, victim

        victim = None
        total = len(self.t1) + len(self.t2) + len(self.b1) + len(self.b2)
        if len(self.t1) + len(self.b1) == self.c:
            if len(self.t1) < self.c:
                self.b1.pop(0)
                victim = self.replace(key)
            else:
                victim = self.t1.pop(0)
        elif total >= self.c:
            if total == 2 * self.c:
                self.b2.pop(0)
            victim = self.replace(key)
        self.t1.append(key)
        return False, victim

    def remove(self, key):
        for resident in (self.t1, self.t2):
            if key in resident:
                resident.remove(key)
                self.removed_any = True

    def stats(self):
        return {
            "p": self.p,
            "t1": len(self.t1),
            "t2": len(self.t2),
            "b1": len(self.b1),
            "b2": len(self.b2),
        }


class NaiveLeCaR:
    def __init__(self, capacity, learning_rate=0.45, discount_rate=None, history_size=None, seed=0):
        self.capacity = capacity
        self.rate = learning_rate
        self.discount = discount_rate or math.exp(math.log(0.005) / capacity)
        self.history_size = history_size or max(1, capacity // 2)
        self.rng = random.Random(seed)
        self.now = 0
        self.rows = []  # [key, count, last access]
        self.weights = {"lru": 0.5, "lfu": 0.5}
        self.history = {"lru": [], "lfu": []}  # (key, count, evicted at)
        self.regrets = {"lru": 0, "lfu": 0}
        self.evictions = {"lru": 0, "lfu": 0, "agreed": 0}

    def resident(self):
        return {row[0] for row in self.rows}

    def request(self, key):
        self.now += 1
        for row in self.rows:
            if row[0] == key:
                row[1] += 1
                row[2] = self.now
                return True, None

        count = 1
        for wrong, other in (("lru", "lfu"), ("lfu", "lru")):
            for ghost in list(self.history[wrong]):
                if ghost[0] == key:
                    self.history[wrong].remove(ghost)
                    self.regrets[wrong] += 1
                    count = ghost[1] + 1
                    regret = self.discount ** (self.now - ghost[2])
                    gained = self.weights[other] * math.exp(self.rate * regret)
                    share = gained / (gained + self.weights[wrong])
                    share = sorted([0.01, share, 0.99])[1]
                    self.weights = {other: share, wrong: 1 - share}

        victim = None
        if len(self.rows) == self.capacity:
            oldest = min(self.rows, key=lambda row: row[2])
            rarest = min(self.rows, key=lambda row: (row[1], row[2]))
            if oldest is rarest:
                chosen, expert = oldest, "agreed"
            elif self.rng.random() < self.weights["lru"]:
                chosen, expert = oldest, "lru"
            else:
                chosen, expert = rarest, "lfu"
            self.evictions[expert] += 1
            self.rows.remove(chosen)
            victim = chosen[0]
            if expert != "agreed":
                kept = self.history[expert] + [(victim, chosen[1], self.now)]
                self.history[expert] = kept[-self.history_size :]
        self.rows.append([key, count, self.now])
        return False, victim

    def remove(self, key):
        self.rows = [row for row in self.rows if row[0] != key]

    def stats(self):
        return {
            "w_lru": self.weights["lru"],
            "w_lfu": self.weights["lfu"],
            "ghost_lru": len(self.history["lru"]),
            "ghost_lfu": len(self.history["lfu"]),
            "regrets_lru": self.regrets["lru"],
            "regrets_lfu": self.regrets["lfu"],
            "evictions_lru": self.evictions["lru"],
            "evictions_lfu": self.evictions["lfu"],
            "evictions_agreed": self.evictions["agreed"],
        }


REFERENCES = {"lru": NaiveLRU, "lfu": NaiveLFU, "arc": NaiveARC, "lecar": NaiveLeCaR}


def random_operations(capacity, count, removal_rate, seed):
    """Skewed requests over a universe a few times the cache, so ghosts get hit too.

    Keys are fresh bytes objects each time, as they are when read off a socket, so
    a policy that compared keys by identity would fail.
    """
    rng = random.Random(seed)
    universe = 4 * capacity + 3
    for _ in range(count):
        key = b"key:%d" % int(universe * rng.random() ** 2)
        yield ("remove" if rng.random() < removal_rate else "request"), key


def assert_matches_reference(name, capacity, removal_rate, trace_seed, **options):
    policy = make_policy(name, capacity, **options)
    reference = REFERENCES[name](capacity, **options)
    evictions = 0
    for operation, key in random_operations(capacity, 4000, removal_rate, trace_seed):
        if operation == "remove":
            assert policy.remove(key) == (key in reference.resident())
            reference.remove(key)
        else:
            hit, evicted = policy.request(key)
            assert (hit, evicted) == reference.request(key)
            evictions += evicted is not None
        resident = reference.resident()
        assert len(policy) == len(resident) <= capacity
        assert all(k in policy for k in resident)
        expected = reference.stats()
        for field, value in policy.stats().items():
            assert math.isclose(value, expected.pop(field), abs_tol=1e-9)
        assert not expected
    assert evictions > 100


@pytest.mark.parametrize("capacity", CAPACITIES)
@pytest.mark.parametrize("name", CLASSIC)
def test_matches_reference(name, capacity):
    assert_matches_reference(name, capacity, removal_rate=0.0, trace_seed=capacity)


@pytest.mark.parametrize("removal_rate", [0.05, 0.3])
@pytest.mark.parametrize("capacity", CAPACITIES)
@pytest.mark.parametrize("name", CLASSIC)
def test_matches_reference_with_removals(name, capacity, removal_rate):
    assert_matches_reference(name, capacity, removal_rate, trace_seed=100 + capacity)


@pytest.mark.parametrize(
    "options",
    [
        {"seed": 9},
        {"learning_rate": 2.0},
        {"discount_rate": 1.0},
        {"history_size": 1},
        {"history_size": 40},
    ],
    ids=str,
)
def test_lecar_options_match_reference(options):
    assert_matches_reference("lecar", 20, 0.05, trace_seed=5, **options)


# The contract every policy shares.


@pytest.mark.parametrize("name", CLASSIC)
def test_misuse_raises_and_changes_nothing(name):
    policy = make_policy(name, 2)
    for key in ("a", "b", "b", "c"):
        policy.request(key)
    evicted = next(key for key in "abc" if key not in policy)
    resident = next(key for key in "abc" if key in policy)
    before = policy.stats()

    with pytest.raises(KeyError):
        policy.touch("never seen")
    with pytest.raises(KeyError):
        policy.touch(evicted)
    with pytest.raises(KeyError):
        policy.admit(resident)
    assert policy.remove("never seen") is False
    assert policy.remove(evicted) is False

    assert policy.stats() == before
    assert len(policy) == 2


@pytest.mark.parametrize("name", CLASSIC)
def test_capacity_must_be_positive(name):
    with pytest.raises(ValueError):
        make_policy(name, 0)


@pytest.mark.parametrize("name", CLASSIC)
def test_capacity_one_holds_only_the_last_key(name):
    policy = make_policy(name, 1)
    assert policy.request("a") == (False, None)
    assert policy.request("a") == (True, None)
    assert policy.request("b") == (False, "a")
    assert policy.request("a") == (False, "b")
    assert "a" in policy and "b" not in policy and len(policy) == 1


@pytest.mark.parametrize("name", CLASSIC)
def test_removed_key_frees_its_slot(name):
    policy = make_policy(name, 3)
    for key in "abc":
        policy.admit(key)
    assert policy.remove("b") is True
    assert policy.remove("b") is False
    assert "b" not in policy and len(policy) == 2
    assert policy.admit("d") is None
    assert policy.admit("e") is not None


@pytest.mark.parametrize("name", CLASSIC)
def test_stats_are_json_serialisable(name):
    policy = make_policy(name, 4)
    for _, key in random_operations(4, 300, 0.0, seed=1):
        policy.request(key)
    json.dumps(policy.stats())


# LFU and its index.


def test_lfu_evicts_the_least_recent_of_equally_rare_keys():
    policy = make_policy("lfu", 3)
    for key in ("a", "b", "c", "b", "a", "c"):
        policy.request(key)
    assert policy.admit("d") == "b"


def test_lfu_forgets_counts_on_eviction():
    policy = make_policy("lfu", 2)
    for key in ("a", "a", "a", "b", "b", "b", "b"):
        policy.request(key)
    assert policy.admit("c") == "a"
    assert policy.admit("a") == "c"
    assert policy.admit("d") == "a"  # it had three accesses before it was evicted


def test_index_accepts_keys_below_and_above_the_current_minimum():
    index = FrequencyIndex()
    index.add("mid", 5)
    index.add("high", 9)
    assert index.least() == "mid"
    index.add("low", 2)
    assert index.least() == "low"
    assert index.remove("low") == 2
    assert index.least() == "mid"
    assert index.remove("mid") == 5
    assert index.least() == "high"


def test_index_matches_a_scan():
    rng = random.Random(3)
    index, rows = FrequencyIndex(), {}
    for now in range(20_000):
        key = rng.randrange(40)
        if key not in rows:
            count = rng.randrange(1, 30)
            index.add(key, count)
            rows[key] = (count, now)
        elif rng.random() < 0.3:
            assert index.remove(key) == rows.pop(key)[0]
        else:
            index.touch(key)
            rows[key] = (rows[key][0] + 1, now)
        assert len(index) == len(rows)
        if rows:
            assert index.least() == min(rows, key=rows.get)


def test_index_misuse_raises():
    index = FrequencyIndex()
    with pytest.raises(KeyError):
        index.least()
    with pytest.raises(KeyError):
        index.touch("a")
    with pytest.raises(KeyError):
        index.remove("a")
    index.add("a")
    with pytest.raises(KeyError):
        index.add("a")


def test_index_stays_small_when_nothing_is_ever_evicted():
    index = FrequencyIndex()
    for key in range(10):
        index.add(key)
    for step in range(50_000):
        index.touch(step % 10)
    assert len(index._heap) <= 100
    assert index.least() == 0


# ARC.


@pytest.mark.parametrize("removal_rate", [0.0, 0.05, 0.3])
@pytest.mark.parametrize("capacity", CAPACITIES)
def test_arc_invariants_hold_after_every_step(capacity, removal_rate):
    policy = make_policy("arc", capacity)
    for operation, key in random_operations(capacity, 6000, removal_rate, seed=7):
        getattr(policy, operation)(key)
        s = policy.stats()
        assert s["t1"] + s["t2"] == len(policy) <= capacity
        assert s["t1"] + s["b1"] <= capacity
        assert s["t1"] + s["t2"] + s["b1"] + s["b2"] <= 2 * capacity
        assert 0 <= s["p"] <= capacity
        lists = [set(policy._t1), set(policy._t2), set(policy._b1), set(policy._b2)]
        assert len(set().union(*lists)) == sum(map(len, lists))


def test_arc_ghost_hits_move_the_target_both_ways():
    policy = make_policy("arc", 2)
    policy.request("a")
    policy.request("a")
    policy.request("b")
    assert policy.request("c") == (False, "b")  # T1 is over its target of 0
    assert policy.request("b") == (False, "a")  # B1 hit: T1 may keep one key, so T2 pays
    assert policy.stats() == {"p": 1.0, "t1": 1, "t2": 1, "b1": 0, "b2": 1}
    assert policy.request("d") == (False, "b")
    assert policy.stats() == {"p": 1.0, "t1": 2, "t2": 0, "b1": 0, "b2": 2}
    assert policy.request("a") == (False, "c")  # B2 hit: the target drops back to 0
    assert policy.stats() == {"p": 0.0, "t1": 1, "t2": 1, "b1": 1, "b2": 1}


def test_arc_b2_hit_breaks_a_tie_against_t1():
    policy = make_policy("arc", 3)
    policy._t1, policy._t2, policy._b1, policy._b2 = (
        OrderedDict.fromkeys(keys) for keys in ("x", "yz", "", "g")
    )
    policy.p = 2.0
    assert policy.request("g") == (False, "x")  # the target falls to 1, T1's size


def test_arc_removal_leaves_no_ghost():
    policy = make_policy("arc", 4)
    for key in "aabbcd":
        policy.request(key)
    for key in "abcd":
        policy.remove(key)
    assert policy.stats() == {"p": 0.0, "t1": 0, "t2": 0, "b1": 0, "b2": 0}


def test_arc_fills_free_slots_while_ghosts_remain():
    policy = make_policy("arc", 3)
    for key in "aabbccdefg":
        policy.request(key)
    assert policy.stats()["b1"] + policy.stats()["b2"] > 0
    for key in [k for k in "abcdefg" if k in policy]:
        policy.remove(key)
    assert [policy.request(key)[1] for key in "xyz"] == [None, None, None]
    assert policy.request("w")[1] is not None


# LeCaR. The expected weights were worked out with 50-digit decimals.


class Draws:
    """Stands in for the policy's random source, to say which expert acts."""

    LRU, LFU = 0.0, 0.999

    def __init__(self, *values):
        self._values = list(values)

    def random(self):
        return self._values.pop(0)


def lecar_with_draws(*draws, capacity=2, **options):
    policy = make_policy("lecar", capacity, **options)
    policy._random = Draws(*draws)
    return policy


def disagree(policy):
    """Two keys the experts rank differently: LRU would evict "old", LFU "rare"."""
    policy.admit("old")
    policy.touch("old")
    policy.admit("rare")


def test_lru_regret_raises_the_lfu_weight():
    policy = lecar_with_draws(Draws.LRU)
    disagree(policy)
    assert policy.admit("new") == "old"
    policy.admit("old")  # one request later: r = sqrt(0.005)
    assert policy.w_lru == pytest.approx(0.49204571984271435654, abs=1e-12)
    assert policy.w_lfu == pytest.approx(0.50795428015728564346, abs=1e-12)
    assert policy.stats()["regrets_lru"] == 1
    assert policy.stats()["regrets_lfu"] == 0


def test_lfu_regret_raises_the_lru_weight_and_fades_with_time():
    policy = lecar_with_draws(Draws.LFU)
    disagree(policy)
    assert policy.admit("new") == "rare"
    policy.touch("old")
    policy.touch("old")
    policy.admit("rare")  # three requests later: r = sqrt(0.005) ** 3
    assert policy.w_lfu == pytest.approx(0.49996022524364215658, abs=1e-12)
    assert policy.w_lru == pytest.approx(0.50003977475635784342, abs=1e-12)
    assert policy.stats()["regrets_lfu"] == 1
    assert policy.stats()["regrets_lru"] == 0


def test_equal_and_opposite_regrets_cancel():
    policy = lecar_with_draws(Draws.LRU, Draws.LFU, Draws.LFU)
    disagree(policy)
    policy.admit("new")
    policy.admit("old")  # LRU was wrong; "rare" leaves by agreement
    policy.touch("new")
    assert policy.admit("other") == "new"
    policy.admit("new")  # LFU was wrong, after the same single request
    assert policy.stats()["regrets_lru"] == policy.stats()["regrets_lfu"] == 1
    assert policy.w_lru == pytest.approx(0.5, abs=1e-12)


def test_regrets_compound():
    """With rate ln 3 and no discount each regret triples the other weight."""
    policy = lecar_with_draws(
        Draws.LRU, Draws.LRU, Draws.LRU, learning_rate=math.log(3), discount_rate=1.0
    )
    disagree(policy)
    policy.admit("new")
    policy.admit("old")
    assert policy.w_lru == pytest.approx(1 / 4, abs=1e-12)
    policy.touch("new")
    assert policy.admit("other") == "old"
    policy.admit("old")
    assert policy.w_lru == pytest.approx(1 / 10, abs=1e-12)


def test_ghost_restores_frequency():
    policy = lecar_with_draws(Draws.LRU, Draws.LFU)
    disagree(policy)
    policy.admit("new")  # evicts "old", which had two accesses
    policy.admit("old")  # back with a count of three
    policy.touch("new")  # a count of two, but more recent
    assert policy.admit("other") == "new"


def test_agreement_records_no_ghost_and_draws_nothing():
    policy = lecar_with_draws()
    for key in "abcab":
        policy.request(key)
    stats = policy.stats()
    assert stats["evictions_agreed"] == 3
    assert stats["ghost_lru"] == stats["ghost_lfu"] == 0
    assert policy.w_lru == policy.w_lfu == 0.5


def test_lecar_with_one_slot_never_learns():
    policy = make_policy("lecar", 1)
    for _, key in random_operations(1, 500, 0.0, seed=2):
        policy.request(key)
    stats = policy.stats()
    assert (stats["w_lru"], stats["w_lfu"]) == (0.5, 0.5)
    assert stats["evictions_lru"] == stats["evictions_lfu"] == 0
    assert stats["evictions_agreed"] > 0


def test_lecar_removal_teaches_nothing():
    policy = lecar_with_draws()
    disagree(policy)
    policy.remove("old")
    policy.remove("rare")
    policy.admit("old")
    policy.admit("rare")
    stats = policy.stats()
    assert stats["ghost_lru"] == stats["ghost_lfu"] == 0
    assert stats["regrets_lru"] == stats["regrets_lfu"] == 0
    assert policy.w_lru == 0.5


@pytest.mark.parametrize(
    "draw, low, high", [(Draws.LRU, "w_lru", "w_lfu"), (Draws.LFU, "w_lfu", "w_lru")]
)
def test_weights_are_clamped(draw, low, high):
    policy = lecar_with_draws(draw, draw, learning_rate=500.0, discount_rate=1.0)
    disagree(policy)
    victim = policy.admit("new")
    policy.admit(victim)
    stats = policy.stats()
    assert stats[low] == pytest.approx(0.01, abs=1e-12)
    assert stats[high] == pytest.approx(0.99, abs=1e-12)


def test_same_seed_same_decisions():
    def evictions(seed):
        policy = make_policy("lecar", 20, seed=seed)
        trace = random_operations(20, 3000, 0.0, seed=4)
        return [policy.request(key)[1] for _, key in trace], policy.stats()

    assert evictions(seed=1) == evictions(seed=1)
    assert evictions(seed=1) != evictions(seed=2)


def test_lecar_leaves_the_global_random_state_alone():
    random.seed(11)
    expected = random.random()
    random.seed(11)
    policy = make_policy("lecar", 5)
    for _, key in random_operations(5, 500, 0.0, seed=6):
        policy.request(key)
    assert policy.stats()["evictions_lru"] + policy.stats()["evictions_lfu"] > 0
    assert random.random() == expected


@pytest.mark.parametrize(
    "options",
    [
        {"learning_rate": -0.1},
        {"discount_rate": 0.0},
        {"discount_rate": 1.5},
        {"history_size": 0},
    ],
    ids=str,
)
def test_lecar_rejects_bad_options(options):
    with pytest.raises(ValueError):
        make_policy("lecar", 10, **options)


def scan_polluted(rng, rounds=60):
    """A stable hot set of 40 keys, interrupted by scans of keys seen only once."""
    cold = 1000
    for _ in range(rounds):
        for _ in range(200):
            yield rng.randrange(40)
        for _ in range(100):
            cold += 1
            yield cold


def moving_hot_set(rng, rounds=60):
    """Forty hot keys, replaced by forty new ones every 300 requests."""
    for start in range(rounds):
        for _ in range(300):
            yield start * 40 + rng.randrange(40)


@pytest.mark.parametrize("seed", range(3))
def test_lecar_learns_which_expert_to_trust(seed):
    def average_w_lru(trace):
        policy = make_policy("lecar", 50, seed=seed)
        samples = []
        for key in trace:
            policy.request(key)
            samples.append(policy.w_lru)
        settled = samples[len(samples) // 2 :]
        return sum(settled) / len(settled)

    assert average_w_lru(scan_polluted(random.Random(seed))) < 0.25
    assert average_w_lru(moving_hot_set(random.Random(seed))) > 0.75
