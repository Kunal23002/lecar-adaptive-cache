"""The benchmark scripts, on inputs small enough to run with the rest of the tests."""

from __future__ import annotations

import pytest

pd = pytest.importorskip("pandas")

from lecarcache.bench import latency, trace
from lecarcache.client import ClusterClient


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


def test_overhead_is_measured_for_each_policy():
    table = latency.policy_overhead(["lru", "lecar"], capacity=50, n_requests=2_000, repeats=1)
    assert list(table.policy) == ["lru", "lecar"]
    assert (table.us_per_request > 0).all()


@pytest.mark.redis
def test_replay_through_a_cluster_matches_what_the_nodes_saw(redis_binary, monkeypatch):
    monkeypatch.setenv("REDIS_SERVER", redis_binary)
    keys = latency.make_workload("bursty", n_requests=400, seed=0)
    with latency.local_cluster("lecar", total_capacity=90) as addresses:
        with ClusterClient(addresses) as client:
            samples = latency.replay(client, keys, origin_ms=1.0, threads=1)
            nodes = client.stats().values()
    assert len(samples) == 400
    assert samples.hit.sum() == sum(node["hits"] for node in nodes) > 0
    assert (samples.ms[~samples.hit] >= 1.0).all()
