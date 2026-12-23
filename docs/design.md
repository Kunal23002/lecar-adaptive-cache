# Design notes

## Why the policy never sees values or the network

`EvictionPolicy` has four operations: `touch`, `admit`, `remove` and `in`. It tracks keys and nothing else, so the simulator and a live node run the same object. A GET miss changes only the hit counters, and the SET that follows admits the key. One cache-aside lookup is therefore one simulated request, and the benchmark measures the code that ships.

`remove` is for keys that expired or were deleted. Those aren't eviction decisions, so they leave no ghost entry and teach LeCaR nothing.

## Why Redis is there at all

A node could keep values in its own memory, and `lecar demo` does. With Redis the values outlive the process: a restarted node scans its namespace, adopts what it finds up to its capacity, and starts warm. Each node has its own Redis, so losing one costs one shard.

Redis runs with `noeviction`. If it evicted by itself, the policy would be making decisions about keys that are already gone.

## Keeping policy and store in step

One lock per engine covers each operation, including the call to the store. That limits a Redis-backed node to one operation at a time. The alternative, a lock per key, would let an eviction race with a write to the victim.

If the store fails during a write, nobody knows whether the write landed. The engine then forgets both the key and the victim and marks their stored copies as garbage. Garbage is never served, and the next write deletes it before doing anything else. The cost is an extra miss. The alternative would be serving an old value after a SET that reported an error.

## Expiry

Deadlines live in a heap in the engine. They are checked on every access and by a sweep every 100 ms. Rewriting a key's TTL leaves a stale heap entry behind, which is skipped when it surfaces. The heap is rebuilt when it grows past twice the number of resident keys (plus 64). Redis gets the same TTL as a backstop for the time when no node is running.

Expired keys go before live ones. Otherwise a full cache would evict a useful key while a dead one held a slot.

## The ring

Each node has 160 points on a 64-bit ring, placed by BLAKE2b. Python's `hash()` is salted per process, so two clients would disagree about where a key lives. With three nodes the shares come out at 33.5%, 33.4% and 33.1%.

The ring's tables are replaced as a whole when a node joins or leaves, so threads can keep looking keys up during the change.

## Failover

The client marks a node down after a connection error or a timeout and sends its keys to the next node on the ring. After two seconds one request tries the node again, while the others keep skipping it, so a dead node delays one request per interval instead of all of them. If every node is down, `get` returns None and the application goes to its origin.

An error reply is different from an outage. A node that answers "wrong number of arguments" is healthy, and treating that as a failure would let one bad call take the cluster out of service. The exception is `store unavailable`, which a node sends when its Redis has failed. The client treats that as an outage. Each node also checks its Redis once a second and reports the result in `CACHE.STATS`, which is what the Docker health check looks at.

Failover can serve stale data in both directions. The node that was away missed some writes, and the node that stood in for it keeps the copies it took and may be asked for them in the next outage. Fixing that needs versioned values or a write log, which seemed too much for a cache whose entries expire anyway.

## Eviction accuracy

For each eviction, take the keys resident at that moment and count how many are needed no later than the victim. That share is the score. Belady gets 1 on every eviction, and evicting the key that is needed next gets 1/N. Keys that are never requested again tie for last, so evicting any of them scores 1.

The LRB paper scores single evictions too, against a fixed distance called the Belady boundary. That assumes the boundary barely moves over time, which isn't true of traffic that changes character, so this version compares against the keys that were there.

## Training the learned policy

Training traces use seeds 1000 and 1001 and model selection uses 2000 and 2001. The benchmark uses 0 to 4. Training cache sizes (128 to 1,024) differ from the benchmark's too.

| Model | Validation R² | Mean hit ratio |
|---|---:|---:|
| Ridge regression | 0.43 | 52.4% |
| Neural network, 32 and 16 units | 0.54 | 53.8% |
| Gradient boosting | 0.55 | not run |

scikit-learn's gradient boosting predicts slightly better but took about 1 ms per eviction, too slow here. (The LRB authors report 30 µs for 64 candidates with their own setup, so that is a limit of this implementation.) The network is close to it and needs three small matrix products. Frequency, time since the first request and age carry nearly all of the signal, going by permutation importance.

An early version had a leak. The policy's sampler and the trace generator were seeded with the same number, so the policy's "random" sample replayed the draws that decided which keys would be requested. They now use separate streams, and a test covers it.

## Commands

Nodes speak RESP2 and know these commands. Anything else gets a Redis-style error.

| Group | Commands |
|---|---|
| Keys | `GET`, `SET` (with `EX` or `PX`), `DEL`, `EXISTS`, `DBSIZE`, `FLUSHDB`, `FLUSHALL` |
| Expiry | `EXPIRE`, `PEXPIRE`, `TTL`, `PTTL`, `PERSIST` |
| Connection | `PING`, `ECHO`, `SELECT 0`, `CLIENT`, `COMMAND`, `QUIT` |
| Monitoring | `INFO`, `CACHE.STATS` (JSON), `CACHE.RESETSTATS` |

There are no transactions, so redis-py's `pipeline()` needs `transaction=False`. Clients that insist on RESP3 won't connect.
