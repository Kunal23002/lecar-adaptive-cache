"""The benchmark scripts, on inputs small enough to run with the rest of the tests."""

from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from lecarcache.bench import ablation, latency, overhead, trace
from lecarcache.policies import LeCaRPolicy


def test_trace_script_scores_every_policy(tmp_path, capsys):
    keys = [f"block-{(i * i) % 97}" for i in range(2_000)]
    source, out = tmp_path / "trace.txt", tmp_path / "trace.csv"
    source.write_text("\n".join(keys))

    trace.main([str(source), "--jobs", "2", "--out", str(out)])

    table = pd.read_csv(out)
    # One run for each deterministic policy, five for the two that draw random numbers.
    assert table.groupby("policy").seed.nunique().to_dict() == {
        "lru": 1, "lfu": 1, "arc": 1, "belady": 1, "lecar": 5, "learned": 5,
    }
    assert (table.groupby("cache_size").hit_ratio.max()
            == table[table.policy == "belady"].groupby("cache_size").hit_ratio.max()).all()
    assert "2,000 requests" in capsys.readouterr().out


def test_a_missing_trace_file_says_how_to_get_one(tmp_path, capsys):
    with pytest.raises(SystemExit):
        trace.main([str(tmp_path / "nope.txt")])
    assert "fetch_trace.sh" in capsys.readouterr().err


def test_overhead_is_measured_for_each_policy():
    table = overhead.policy_overhead(["lru", "lecar"], capacity=50, n_requests=5_000)
    assert list(table.policy) == ["lru", "lecar"]
    assert (table[["us_per_hit", "us_per_eviction"]] > 0).all(axis=None)


def test_every_fixed_split_keeps_its_weights():
    for name, options in ablation.VARIANTS.items():
        policy = LeCaRPolicy(20, **options)
        start = policy.w_lru
        for key in latency.make_workload("bursty", n_requests=3_000):
            policy.request(int(key))
        assert (policy.w_lru == start) == (name != "learning")


def test_summary_drops_the_warmup_and_splits_hits_from_misses():
    samples = pd.DataFrame({"hit": [False] * 20 + [True] * 60 + [False] * 20,
                            "ms": [99.0] * 20 + [1.0] * 60 + [6.0] * 20})
    summary = latency.summarize(samples)
    assert summary["requests"] == 80
    assert summary["hit_ratio"] == 0.75
    assert summary["mean_ms"] == pytest.approx(2.25)
    assert (summary["hit_p99_ms"], summary["miss_p50_ms"]) == (1.0, 6.0)


class FakeClient:
    """Answers every GET with a miss until ``fail_at``, then breaks."""

    def __init__(self, fail_at=None, seen=None):
        self.gets, self.fail_at, self.seen = 0, fail_at, seen

    def get(self, key):
        self.gets += 1
        if self.gets == self.fail_at:
            raise ValueError("broken")

    def set(self, key, value):
        return True

    def stats(self):
        return {"node-1": {"gets": self.gets if self.seen is None else self.seen}}


def test_replay_stops_as_soon_as_a_worker_fails():
    client = FakeClient(fail_at=5)
    with pytest.raises(ValueError, match="broken"):
        latency.replay(client, np.arange(10_000), origin_ms=0.1, threads=4)
    assert client.gets < 1_000


def test_replay_refuses_a_run_the_nodes_did_not_see_in_full():
    with pytest.raises(RuntimeError, match="saw 7 of 50 reads"):
        latency.replay(FakeClient(seen=7), np.arange(50), origin_ms=0.0, threads=2)


@pytest.mark.redis
def test_replay_through_a_cluster_matches_what_the_nodes_saw(redis_binary, monkeypatch):
    monkeypatch.setenv("REDIS_SERVER", redis_binary)
    keys = latency.make_workload("bursty", n_requests=400, seed=0)
    with latency.local_cluster("lecar", total_capacity=90) as client:
        samples = latency.replay(client, keys, origin_ms=1.0, threads=1)
        nodes = client.stats().values()
    assert len(samples) == 400
    assert samples.hit.sum() == sum(node["hits"] for node in nodes) > 0
    assert (samples.ms[~samples.hit] >= 1.0).all()
