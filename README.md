# LeCaR adaptive cache

[![CI](https://github.com/Kunal23002/lecar-adaptive-cache/actions/workflows/ci.yml/badge.svg)](https://github.com/Kunal23002/lecar-adaptive-cache/actions/workflows/ci.yml)

A distributed key-value cache that learns, while it runs, whether to evict by recency or by frequency.

LRU copes with bursts and is wrecked by scans. LFU shrugs off scans and clings to yesterday's popular keys. Each node here runs both as "experts", watches which of them evicts keys that are soon asked for again, and shifts its trust to the other. The method is regret minimization with multiplicative weights, from [LeCaR (HotStorage '18)](https://www.usenix.org/conference/hotstorage18/presentation/vietri).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/dashboard-dark.png">
  <img alt="Dashboard of a three-node cluster: each node's LRU and LFU weight over time, the cluster hit ratio, and a table of nodes" src="docs/images/dashboard-light.png">
</picture>

- Three or more cache nodes that share keys by consistent hashing, with failover and optional replicas
- TTL expiry, with values kept in Redis so that a restarted node comes back warm
- Five interchangeable eviction policies: LRU, LFU, ARC, LeCaR, and one learned offline with scikit-learn
- Nodes speak the Redis protocol, so `redis-cli` and any Redis client work
- A benchmark that scores every policy against Belady's optimal one

## Try it

Python 3.9 or newer. This starts three nodes, traffic and the dashboard in one process, with no Redis or Docker needed:

```bash
pip install -e .
lecar demo
```

Then open http://127.0.0.1:8080. The full stack, with a Redis beside each node:

```bash
docker compose up --build
```

Talk to it from Python, or point `redis-cli -p 7001` at a node:

```python
from lecarcache.client import ClusterClient

cache = ClusterClient(
    {"node-1": "127.0.0.1:7001", "node-2": "127.0.0.1:7002", "node-3": "127.0.0.1:7003"}
)
profile = cache.get_or_load("user:42", loader=lambda: load_from_database(42), ttl=60)
```

`lecar node --policy arc` runs a node with another policy, and `lecar --help` lists the other commands.

## Results

Hit ratio with room for 5% of the keys, averaged over five seeds. The dashed line is Belady's algorithm, which reads the future and so can't be beaten.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hit-ratio-dark.png">
  <img alt="Bar charts of hit ratio for LRU, LFU, LeCaR, ARC and the learned policy on four workloads" src="docs/images/hit-ratio-light.png">
</picture>

- **LeCaR beat LRU in all 80 runs** (four workloads, four cache sizes, five seeds), by 2 to 13 points.
- **It beat both LRU and LFU wherever traffic is bursty or changes character.** On bursty traffic LFU falls to 30.0% and LeCaR reaches 73.5%.
- **On steady Zipfian and scan-heavy traffic, plain LFU is better**, by 1 to 6 points. LFU is the right answer there from the start, and LeCaR pays for never fully committing to it.
- **ARC beat LeCaR on all four workloads**, by 0.1 to 6 points.
- **The learned policy had the best hit ratio of the five in every run**, but it was trained on the same kinds of traffic, with different seeds. See the recorded trace below for how it does elsewhere.

Hit ratio says how a policy did overall. Eviction accuracy looks at each decision: when a key is evicted, what share of the cached keys were needed no later than the victim? Belady scores 100%.

| Eviction accuracy, 5% cache | LRU | LFU | LeCaR | ARC | Learned |
|---|---:|---:|---:|---:|---:|
| Zipfian | 56.8% | 76.4% | 71.7% | 75.5% | 81.1% |
| Scan-heavy | 66.2% | 86.1% | 71.5% | 87.1% | 89.0% |
| Bursty | 61.7% | 23.1% | 69.7% | 71.7% | 80.3% |
| Phase-shifting | 65.1% | 65.8% | 73.5% | 80.8% | 85.3% |

### Does the learning do anything?

A cache that tosses a fair coin between LRU and LFU is also "adaptive" in a sense, so LeCaR was run against a copy with its learning rate set to zero. The copy does about as well as plain LRU. Learning adds between 2.0 and 12.1 points, depending on workload and cache size ([data](docs/results/ablation.csv)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/adaptation-dark.png">
  <img alt="LeCaR's weights stay on the LFU side while traffic changes, and its hit ratio stays near the better of LRU and LFU" src="docs/images/adaptation-light.png">
</picture>

You might expect the weights to swing from one side to the other as the traffic changes. They don't. They settle near LFU and keep a small share for LRU, and that small share matters. After a bursty run, 245 of LFU's 500 slots hold keys from flash crowds that are long over, because those keys were once very popular. LeCaR holds 7, although only about a fifth of its evictions were LRU's choice.

### On a recorded trace

113,872 requests to a CloudPhysics block store, the sample trace that ships with [libCacheSim](https://github.com/1a1a11a/libCacheSim). No policy was tuned or trained on it.

| Cache size | LRU | LFU | LeCaR | ARC | Learned | Belady |
|---:|---:|---:|---:|---:|---:|---:|
| 490 (1%) | 16.2% | 15.0% | 16.4% | **17.3%** | 16.8% | 20.7% |
| 979 (2%) | 16.7% | 16.0% | 16.9% | **17.4%** | 17.1% | 23.5% |
| 2,449 (5%) | 17.5% | 18.3% | 17.5% | 18.9% | **19.2%** | 29.7% |
| 4,897 (10%) | 19.5% | 20.9% | 19.8% | 22.7% | **25.6%** | 37.1% |

The gaps are much smaller here. LeCaR is level with LRU or a fraction of a point ahead, and the learned policy loses to ARC while the cache is small.

## How it works

```mermaid
flowchart LR
    app[Application] --> client[ClusterClient<br/>consistent-hash ring]
    client --> n1[node-1]
    client --> n2[node-2]
    client --> n3[node-3]
    n1 --> r1[(Redis)]
    n2 --> r2[(Redis)]
    n3 --> r3[(Redis)]
    subgraph inside [Inside a node]
        direction TB
        resp[RESP server] --> engine[Engine: lock, TTLs, counters]
        engine --> policy[Eviction policy]
        engine --> store[Store: memory or Redis]
    end
```

**Placement.** Clients place keys on a hash ring with 160 virtual points per node, so there is no coordinator. In a check with 100,000 keys, adding a fourth node moved 23.7% of them, all to the new node. If a node stops answering, its keys go to the next one on the ring until it is back.

**A node.** The policy decides what to evict and the store only holds values, so Redis runs with its own eviction turned off. Replacing a key and deleting the victim happen in one Redis transaction. Expired keys are dropped before any live key is evicted.

**LeCaR.** On a miss with a full cache:

1. If the key is in the history of keys LRU evicted, LRU was wrong. Its regret is `r = d^t`, where `t` is the number of requests since the eviction, so quick returns count for more.
2. LFU's weight is multiplied by `e^(0.45 r)` and the two weights are normalized. A key found in LFU's history does the reverse.
3. LRU or LFU picks the victim at random, in proportion to the weights, and the victim joins that expert's history.

The code is [lecar.py](src/lecarcache/policies/lecar.py), and it's short. It makes the same evictions as the authors' published code when given the same tie-breaking and random numbers. By default it breaks LFU ties by recency where theirs uses the page id, so hit ratios won't match theirs exactly.

**The learned policy.** Belady evicts the key whose next request is farthest away. A small neural network (32 and 16 hidden units, trained with scikit-learn on 1.2 million examples) estimates that distance from a key's age, frequency and past gaps. At eviction it scores 32 random keys and drops the farthest. Its weights are exported to JSON and run with NumPy alone, so nodes don't need scikit-learn.

[docs/design.md](docs/design.md) covers the decisions behind this, and how each part fails.

## Workloads

Each trace has 200,000 requests over 10,000 background keys. The parameters were fixed before any policy was measured.

| Workload | What it does |
|---|---|
| Zipfian | Steady popularity, α = 0.9 |
| Scan-heavy | The same, but 30% of every 5,000 requests is one sequential scan of cold keys |
| Bursty | Half the requests go to a flash crowd of 50 new keys, replaced every 5,000 requests |
| Phase-shifting | Switches between the three every 25,000 requests |

## Limits

- Nodes have no authentication or TLS. Run them on a trusted network.
- A node that comes back after an outage can serve values that were overwritten or deleted while it was away. TTLs bound how long that lasts.
- Adding or removing a node moves no data. Keys that change owner miss once and are loaded again.
- A warm restart brings back values and TTLs, but not recency, frequency or LeCaR's weights.
- A node backed by Redis handles one operation at a time, because its policy and store must stay in step.

## Reproduce it

```bash
pip install -e ".[bench,dev]"
python -m pytest                                 # Redis tests are skipped if there is no redis-server
python -m lecarcache.bench.run                   # simulation grid
python -m lecarcache.bench.ablation              # LeCaR with and without learning
sh scripts/fetch_trace.sh && python -m lecarcache.bench.trace data/cloudphysics.txt
python -m lecarcache.bench.train                 # retrain the learned policy
python -m lecarcache.bench.plots                 # redraw the charts
```

CI runs the tests on Python 3.9 and 3.12, then builds the Docker stack, kills a node, checks that the cluster still answers, and checks that the node comes back warm.

## References

- G. Vietri et al., [Driving Cache Replacement with ML-based LeCaR](https://www.usenix.org/conference/hotstorage18/presentation/vietri), HotStorage 2018. [Authors' code](https://github.com/sylab/LeCaR).
- N. Megiddo and D. Modha, [ARC: A Self-Tuning, Low Overhead Replacement Cache](https://www.usenix.org/conference/fast-03/arc-self-tuning-low-overhead-replacement-cache), FAST 2003.
- Z. Song et al., [Learning Relaxed Belady for Content Distribution Network Caching](https://www.usenix.org/conference/nsdi20/presentation/song), NSDI 2020. The idea of scoring single evictions, and of sampling candidates, comes from here.
