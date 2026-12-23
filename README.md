# LeCaR adaptive cache

[![CI](https://github.com/Kunal23002/lecar-adaptive-cache/actions/workflows/ci.yml/badge.svg)](https://github.com/Kunal23002/lecar-adaptive-cache/actions/workflows/ci.yml)

A distributed key-value cache that learns, while it runs, whether to evict by recency or by frequency.

LRU copes with bursts but lets scans push out popular keys. LFU ignores scans but clings to yesterday's popular keys. Each node here runs both as "experts", watches which of them evicts keys that are soon asked for again, and shifts its trust to the other. The method is regret minimization with multiplicative weights, from [LeCaR (HotStorage '18)](https://www.usenix.org/conference/hotstorage18/presentation/vietri).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/dashboard-dark.png">
  <img alt="Dashboard of a three-node cluster: each node's LRU and LFU weight over time as the traffic changes, and the cluster hit ratio" src="docs/images/dashboard-light.png">
</picture>

- Three or more cache nodes that share keys by consistent hashing, with failover and optional replicas
- TTL expiry, with values kept in Redis so that a restarted node comes back warm
- Five interchangeable eviction policies: LRU, LFU, ARC, LeCaR, and one learned offline with scikit-learn
- Nodes speak the Redis protocol, so `redis-cli` and ordinary clients can GET, SET with a TTL, DEL, EXPIRE and so on ([full list](docs/design.md#commands))
- A benchmark that scores every policy against Belady's optimal one

## Try it

Python 3.9 or newer. This starts three nodes, traffic and the dashboard in one process, with no Redis or Docker needed:

```bash
pip install -e .
lecar demo
```

Then open http://127.0.0.1:8080. Stop the demo before starting the full stack, which uses the same ports and puts a Redis beside each node:

```bash
docker compose up --build
```

Either way the nodes listen on ports 7001 to 7003. Try `redis-cli -p 7001`, or Python:

```python
import json
from lecarcache.client import ClusterClient

cache = ClusterClient(
    {"node-1": "127.0.0.1:7001", "node-2": "127.0.0.1:7002", "node-3": "127.0.0.1:7003"}
)

def load_user():  # stands in for a slow query
    return json.dumps({"id": 42, "name": "Ada"})

user = json.loads(cache.get_or_load("user:42", load_user, ttl=60))  # values come back as bytes
```

`ClusterClient(..., replicas=2)` writes each key to two nodes. To run a single node with another policy and values in your own Redis, use `lecar node --policy arc --redis-url redis://localhost:6379/0`. `lecar --help` lists the other commands.

## Results

Hit ratio with room for 500 keys, which is 5% of the background keys, averaged over five seeds. The dashed line is Belady's algorithm, which reads the future and so can't be beaten.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hit-ratio-dark.png">
  <img alt="Bar charts of hit ratio for LRU, LFU, LeCaR, ARC and the learned policy on four workloads" src="docs/images/hit-ratio-light.png">
</picture>

There were 80 runs per policy: four workloads, four cache sizes and five seeds.

- **LeCaR beat LRU in all 80**, by 2 to 13 points.
- **It beat both LRU and LFU in all 40 bursty and phase-shifting runs.** On bursty traffic LFU falls to 30.0% and LeCaR reaches 73.5%.
- **LFU beat it in all 40 Zipfian and scan-heavy runs**, by 1 to 6 points. LFU is right there from the start, and LeCaR pays for never fully committing to it.
- **ARC beat LeCaR in all 80**, by up to 6 points. The LeCaR paper reports the opposite on storage traces when the cache is 0.1% of the workload, a size this benchmark doesn't cover. At 1% its results range from 4% behind ARC to 30.5% ahead, and above that the two are close.
- **The learned policy had the best hit ratio of the five in all 80**, but it was trained on the same kinds of traffic with different seeds. The recorded trace below is a fairer test of it.

Hit ratio says how a policy did overall. Eviction accuracy looks at each decision: when a key is evicted, what share of the cached keys were needed no later than the victim? Belady scores 100%, and evicting at random scores 51 to 64% depending on the workload.

| Eviction accuracy, 500 keys | LRU | LFU | LeCaR | ARC | Learned |
|---|---:|---:|---:|---:|---:|
| Zipfian | 56.8% | 76.4% | 71.7% | 75.5% | 81.1% |
| Scan-heavy | 66.2% | 86.1% | 71.5% | 87.1% | 89.0% |
| Bursty | 61.7% | 23.1% | 69.7% | 71.7% | 80.3% |
| Phase-shifting | 65.1% | 65.8% | 73.5% | 80.8% | 85.3% |

### Latency

Mean time per lookup on a live three-node cluster, with a Redis beside each node and a simulated origin that takes 5 ms to answer a miss. Each bar averages three seeds, which differed by less than 2.5% ([data](docs/results/latency.csv), with percentiles).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/latency-dark.png">
  <img alt="Bar charts of mean lookup time for each policy on the Zipfian, scan-heavy and bursty workloads" src="docs/images/latency-light.png">
</picture>

- **LeCaR was faster than LRU in all nine runs**, by 1.5 to 11%.
- **Against LFU it took about 45% less time on bursty traffic**, and 4 to 8% more on Zipfian and scan-heavy traffic.
- **The learned policy was slower than ARC in all nine runs**, despite its better hit ratio. Choosing a victim takes it about 41 µs of CPU, against 1 to 2 µs for LFU, ARC and LeCaR ([data](docs/results/overhead.csv)), and other requests wait meanwhile. By a rough calculation it would draw level if the origin took about 7 ms on Zipfian traffic, 13 ms on bursty and 46 ms on scan-heavy.

Each workload ran on its own GitHub Actions machine, and their processors differ, so compare bars within a chart and not between charts. The CPU costs come from a tight loop, so expect more inside a busy node.

### Does the learning do anything?

LeCaR was run against copies of itself that never learn and follow LRU for a fixed share of evictions ([data](docs/results/ablation.csv), 40 runs each):

| Fixed share for LRU | Learning wins | Average gain from learning |
|---:|---:|---:|
| 50% | 40 of 40 | +6.0 points |
| 20% | 34 of 40 | +2.2 points |
| 10% | 5 of 40 | -1.7 points |
| 5% | 10 of 40 | -2.1 points |

The best fixed split was always 5% or 10%. Learning ends up between 9 and 23% on average without being told, which beats guessing 20% or 50%. If you already know the right split for your traffic, fixing it usually does better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/adaptation-dark.png">
  <img alt="LeCaR's weights stay mostly on the LFU side while traffic changes. Its hit ratio is close to LFU's in Zipfian phases, above both in bursty phases, and slightly above LRU's in scan-heavy phases." src="docs/images/adaptation-light.png">
</picture>

You might expect the weights to swing from one side to the other as the traffic changes. They don't. They jump around but average about 80% LFU in all three kinds of traffic, and the small share left for LRU matters. After a bursty run, 236 to 251 of LFU's 500 slots hold keys from flash crowds that are long over, because those keys were once very popular. LeCaR holds 7 at most, although only about a fifth of its evictions were LRU's choice.

### On a recorded trace

113,872 requests to a CloudPhysics block store, the sample trace that ships with [libCacheSim](https://github.com/1a1a11a/libCacheSim). No policy was tuned or trained on it.

| Cache size (share of distinct keys) | LRU | LFU | LeCaR | ARC | Learned | Belady |
|---:|---:|---:|---:|---:|---:|---:|
| 490 (1%) | 16.2% | 15.0% | 16.4% | **17.3%** | 16.8% | 20.7% |
| 979 (2%) | 16.7% | 16.0% | 16.9% | **17.4%** | 17.1% | 23.5% |
| 2,449 (5%) | 17.5% | 18.3% | 17.5% | 18.9% | **19.2%** | 29.7% |
| 4,897 (10%) | 19.5% | 20.9% | 19.8% | 22.7% | **25.6%** | 37.1% |

The gaps are much smaller here. LeCaR is level with LRU or a fraction of a point ahead, and plain LFU beats it at the two larger sizes. The learned policy loses to ARC while the cache is small and wins once it is larger.

### Which one to use

ARC is the safest default: it beat LeCaR in every test here, needs no training and has nothing to tune. LFU is enough if popularity really is steady. LeCaR's strength is that you can see what it is doing, because two numbers say which rule it trusts at any moment and its history says why. The learned policy pays off only when a miss is slow or costly.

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
    subgraph inside [Inside each node]
        direction TB
        resp[RESP server] --> engine[Engine: lock, TTLs, counters]
        engine --> policy[Eviction policy]
        engine --> store[Store: memory or Redis]
    end
    n1 -.- inside
```

**Placement.** Clients place keys on a hash ring with 160 virtual points per node, so there is no coordinator. In a check with 100,000 keys, adding a fourth node moved 23.7% of them, all to the new node. If a node stops answering, its keys go to the next one on the ring until it is back.

**A node.** The policy decides what to evict and the store only holds values, so Redis runs with its own eviction turned off. Replacing a key and deleting the victim happen in one Redis transaction. Expired keys are dropped before any live key is evicted.

**LeCaR.** On a miss with a full cache:

1. If the key is in the history of keys LRU evicted, LRU was wrong. Its regret is `r = d^t`, where `t` is the number of requests since the eviction and `d` is `0.005^(1/capacity)`, so quick returns count for more.
2. LFU's weight is multiplied by `e^(0.45 r)`, and the two weights are normalized and kept between 0.01 and 0.99. A key found in LFU's history does the reverse.
3. One of the two is picked at random, in proportion to the weights. Its choice is evicted and joins its history. If both name the same key, neither can be blamed, so nothing is recorded.

The code is [lecar.py](src/lecarcache/policies/lecar.py), and it's short. Given the same tie-breaking and random numbers, it made the same evictions as the authors' published code in a side-by-side run (that check isn't in this repo). By default it breaks LFU ties by recency where theirs uses the page id, which on these workloads gave hit ratios up to 4 points higher than theirs.

**The learned policy.** Belady evicts the key whose next request is farthest away. A small neural network (32 and 16 hidden units, trained with scikit-learn on 1.2 million examples) estimates that distance, mostly from how often a key was requested, how long ago it was first seen and how long ago it was last requested. At eviction it scores 32 random keys and drops the farthest. Its weights are exported to JSON and run with NumPy alone, so nodes don't need scikit-learn.

[docs/design.md](docs/design.md) covers the decisions behind this, and how each part fails.

## Workloads

Each trace has 200,000 requests over 10,000 background keys. The parameters were fixed before any policy was measured.

| Workload | What it does |
|---|---|
| Zipfian | Steady popularity, α = 0.9 |
| Scan-heavy | The same, but 30% of every 5,000 requests is one sequential scan of cold keys, which no policy can hit |
| Bursty | Half the requests go to a flash crowd of 50 new keys, replaced every 5,000 requests |
| Phase-shifting | Switches between the three every 25,000 requests |

## Limits

- Nodes have no authentication or TLS. Run them on a trusted network.
- After an outage, the node that was away and the node that stood in for it can both later serve values that have since been overwritten or deleted. The same goes for a node that is removed and added back. TTLs bound how long that lasts.
- Each client decides for itself which nodes are up. Two clients that disagree read and write different copies.
- Adding or removing a node moves no data. Keys that change owner usually miss once and are loaded again.
- `get_or_load` doesn't combine concurrent loads. If a popular key expires, every caller that misses goes to the origin.
- A warm restart brings back values and TTLs, but not recency, frequency or LeCaR's weights.
- A node backed by Redis handles one operation at a time, because its policy and store must stay in step.

## Reproduce it

```bash
pip install -e ".[bench,dev]"
python -m pytest                                 # Redis tests are skipped if there is no redis-server
python -m lecarcache.bench.run                   # simulation grid
python -m lecarcache.bench.ablation              # LeCaR against fixed LRU/LFU splits
python -m lecarcache.bench.claims                # quoted numbers that are in no CSV file
sh scripts/fetch_trace.sh && python -m lecarcache.bench.trace data/cloudphysics.txt
python -m lecarcache.bench.train                 # retrain the learned policy (about 10 minutes)
python -m lecarcache.bench.overhead              # CPU cost of each policy
python -m lecarcache.bench.latency               # needs redis-server and an idle machine
python -m lecarcache.bench.plots                 # redraw the charts
```

CI runs the tests on Python 3.9 and 3.12, then builds the Docker stack, kills a node, checks that the cluster still answers, and checks that the node comes back warm.

## References

- G. Vietri et al., [Driving Cache Replacement with ML-based LeCaR](https://www.usenix.org/conference/hotstorage18/presentation/vietri), HotStorage 2018. [Authors' code](https://github.com/sylab/LeCaR).
- N. Megiddo and D. Modha, [ARC: A Self-Tuning, Low Overhead Replacement Cache](https://www.usenix.org/conference/fast-03/arc-self-tuning-low-overhead-replacement-cache), FAST 2003.
- Z. Song et al., [Learning Relaxed Belady for Content Distribution Network Caching](https://www.usenix.org/conference/nsdi20/presentation/song), NSDI 2020. The idea of scoring single evictions, and of sampling candidates, comes from here.
