# GPU aggregation: benchmarks

All of them run `SELECT key, count(*), sum(value) GROUP BY key` with a `bigint` key and value, and check
the result. Times are in ns per input row unless noted. Results of one PC are in `results/`.

| Run | Measures | Results | Time |
|---|---|---|---|
| `../target/bench/groupby_bench 100 1` | GPU algorithms, data already in GPU memory (100M rows, skew 1 = uniform) | `results_bench.txt` | 1 min |
| `./run_incremental.sh` | the same with pages arriving from CPU memory, unknown number of keys, and libcudf | `results_incremental.csv` (ms) | 12 min |
| `./run_jmh.sh` | Trino's `BigintGroupByHash` and `FlatGroupByHash` with accumulators, and `BenchmarkGroupByHash` | `results_jmh.csv` | 8 min |
| `./run_parallel.sh` | the query on Trino's operators with 8 threads, including splitting rows between threads | `results_parallel.csv` | 11 min |
| `./run_sql.sh` | whole SQL queries on a Trino server, GPU on and off | `results_sql.csv` | 9 min |
| `MODES=gpu CSV=results_sql_gpu_only.csv ./run_sql.sh` | only the GPU, without CPU queries in between | `results_sql_gpu_only.csv` | 1 min |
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

Ryzen 7 7800X3D (8 cores), GeForce RTX 5070 Ti (16 GB, PCIe 4 x16), WSL2, Trino 484, all measured on 30 December 2026,
before this branch was rebased onto a newer Trino. Trino has changed its aggregation since then, for example
`BigintGroupByHash` became `LongGroupByHash`, so its times may differ now.
100M rows, uniform keys, ns per row.

SQL, one node:

| Keys | 1K | 100K | 1M | 10M | 50M | all unique |
|---|---|---|---|---|---|---|
| Trino default | 2.7 | 4.7 | 39 | 47 | 56 | 57 |
| Trino without partial aggregation | 18 | 18 | 20 | 32 | 49 | 67 |
| GPU | 1.4 | 1.3 | 2.8 | 3.2 | 4.6 | 9.3 |
| GPU, no CPU queries in between | 1.7 | 1.5 | 1.5 | 1.9 | 3.1 | 7.7 |

SQL, two nodes in one process, which share the CPU and the GPU:

| Keys | 1K | 100K | 1M | 10M | 50M | all unique |
|---|---|---|---|---|---|---|
| Trino default | 1.9 | 3.4 | 27 | 34 | 42 | 45 |
| Trino without partial aggregation | 11 | 11 | 13 | 25 | 35 | 47 |
| GPU after the exchange only | 9.6 | 9.5 | 9.4 | 11 | 17 | 26 |
| GPU before and after the exchange | 2.0 | 1.6 | 1.7 | 5.1 | 13 | 20 |

Operators without SQL, 8 threads:

| Keys | 1K | 100K | 1M | 10M | 50M |
|---|---|---|---|---|---|
| Trino, partial and final (default) | 0.99 | 2.0 | 21 | 22 | 31 |
| Trino, all rows exchanged between threads | 2.8 | 2.9 | 3.5 | 15 | 23 |
| GPU, called from Java | 0.83 | 0.78 | 0.92 | 1.5 | 2.5 |

- 1M keys is a bad case for Trino's default: 79% of the rows leave the partial step, just below the 80% at which
  Trino turns it off
- With few keys most of the GPU's time is loading: about 0.9 ns per row, against 0.04 for aggregating 1K keys

## Limits of these numbers

- One PC, no real network between nodes, synthetic data
- On one node, the row "GPU" includes waking up the GPU. During the CPU queries before it, the GPU has no work, and
  after more than about 5 s its memory clock drops from 14001 to 405-810 MHz. The next query then takes 130-200 ms
  longer, whatever its size. This happens from 1M keys on, where the CPU queries take long enough. Waiting 12 s without
  any CPU query has the same effect, and a second GPU query right after the first is fast again
- `results_jmh.csv` and `results_parallel.csv` were measured with the released Trino 484, these scripts use the classes of this branch
- Some JMH errors are large, because there are few iterations: see the column `error`
