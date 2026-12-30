# GPU aggregation: benchmarks

All of them run `SELECT key, count(*), sum(value) GROUP BY key` with a `bigint` key and value, and check
the result. Times are in ns per input row unless noted. Results of one PC are in `results/`.

| Run | Measures | Results | Time |
|---|---|---|---|
| `../target/bench/groupby_bench 100 1` | GPU algorithms, data already in GPU memory (100M rows, skew 1 = uniform) | `results_bench.txt` | 1 min |
| `./run_incremental.sh` | the same with pages arriving from CPU memory, unknown number of keys, and libcudf | `results_incremental.csv` (ms) | 12 min |
| `./run_jmh.sh` | Trino's `BigintGroupByHash` and `FlatGroupByHash` with accumulators, and `BenchmarkGroupByHash` | `results_jmh.csv` | 8 min |
| `./run_parallel.sh` | the query on Trino's operators with 8 threads, including splitting rows between threads | `results_parallel.csv` | 11 min |
| `./run_sql.sh` | whole SQL queries on a Trino server, GPU on and off | `results_sql.csv` | 7 min |
| `NODES=2 MODES=cpu,cpu-raw,gpu-exchange,gpu CSV=results_sql_2nodes.csv ./run_sql.sh` | the same with two nodes in one process | `results_sql_2nodes.csv` | 3 min |

`SqlExplain` prints the plan and the GPU operators of a query.

## Build

After the steps in [../README.md](../README.md):

```
GPU_ARCH=sm_120 ./build.sh
cudf/setup.sh && GPU_ARCH=sm_120 cudf/build.sh   # optional: libcudf, installed into ~/micromamba
```

Without `cudf/`, the scripts report the libcudf cases as failed and run the rest. New results go to
`../target/bench/results`, or to `$RESULTS`. Keep the computer idle; `run_sql.sh` needs 20 GB of memory.

## What the names mean

- In `results_jmh.csv` the source `jmh`, and in `results_parallel.csv` the source `java`, run Trino's classes
  (except mode `gpu`). **No Trino code runs in the sources `gpu` and `c++`**, or in `results_incremental.csv`:
  `group-ids` is the design of `BigintGroupByHash` rewritten for the GPU, `cpu` the same in C++ on one core
- `stream16` and `stream128` are the algorithm that the GPU operator uses, with a buffer of 16M or 128M rows
- In `results_jmh.csv`, `ns_per_row` of source `gpu` includes loading the data and copying the result back, and
  the column `error` has the time of the aggregation alone. With 8 threads, the source `jmh` does not include
  splitting the rows between threads
- SQL modes: `cpu` is Trino's default, `cpu-raw` has no partial aggregation, `gpu` is the GPU aggregation.
  With one node, `gpu` skips the exchange between stages; `gpu-exchange` and `gpu-partial` keep it, without and
  with aggregation before it. With two nodes, `gpu` aggregates before and after the exchange, `gpu-exchange`
  only after it

## Results

Ryzen 7 7800X3D (8 cores), GeForce RTX 5070 Ti (16 GB, PCIe 4 x16), WSL2, Trino 484, December 2026.
100M rows, uniform keys, ns per row.

SQL, one node:

| Keys | 1K | 100K | 1M | 10M | 50M | all unique |
|---|---|---|---|---|---|---|
| Trino default | 2.8 | 4.7 | 37 | 45 | 56 | 57 |
| Trino without partial aggregation | 18 | 18 | 19 | 31 | 47 | - |
| GPU | 1.3 | 1.3 | 1.4 | 4.0 | 5.0 | 9.9 |

SQL, two nodes in one process, which share the CPU and the GPU:

| Keys | 1K | 100K | 1M | 10M | 50M | all unique |
|---|---|---|---|---|---|---|
| Trino default | 1.8 | 3.8 | 27 | 33 | 40 | 44 |
| Trino without partial aggregation | 12 | 12 | 13 | 23 | 35 | 48 |
| GPU after the exchange only | 10 | 9.9 | 9.7 | 11 | 17 | 28 |
| GPU before and after the exchange | 1.8 | 1.6 | 1.7 | 5.4 | 13 | 21 |

Operators without SQL, 8 threads:

| Keys | 1K | 100K | 1M | 10M | 50M |
|---|---|---|---|---|---|
| Trino, partial and final (default) | 0.90 | 1.9 | 22 | 22 | 31 |
| Trino, all rows exchanged between threads | 2.8 | 3.0 | 3.6 | 15 | 22 |
| GPU, called from Java | 0.79 | 0.78 | 0.89 | 1.5 | 2.7 |

- 1M keys is a bad case for Trino's default: 79% of the rows leave the partial step, just below the 80% at which
  Trino turns it off
- With few keys most of the GPU's time is loading: about 0.9 ns per row, against 0.04 for aggregating 1K keys

## Limits of these numbers

- One PC, no real network between nodes, synthetic data
- `results_bench.txt` was measured while the desktop used some of the GPU, so it is somewhat pessimistic
- `results_incremental.csv`, `results_jmh.csv` and the source `c++` in `results_parallel.csv` were measured before
  the hash tables got a random seed; `groupby_bench` showed no difference in speed from that change
- `results_jmh.csv` was measured with the released Trino 484, these scripts use the classes of this branch
- Some JMH errors are large, because there are few iterations: see the column `error`
