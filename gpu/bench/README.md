# GPU aggregation: benchmarks

All of them run `SELECT key, count(*), sum(value) GROUP BY key` with a `bigint` key and value, and check
the result. Times are in ns per input row unless noted. Results of one PC are in `results/`.

| Run | Measures | Results | Time |
|---|---|---|---|
| `../target/bench/groupby_bench 100 1` | GPU algorithms, data already in GPU memory (100M rows, skew 1 = uniform) | `results_bench.txt` | 1 min |
| `./run_incremental.sh` | the same with pages arriving from CPU memory, unknown number of keys, and libcudf | `results_incremental.csv` (ms) | 12 min |
| `./run_jmh.sh` | Trino's `LongGroupByHash` and `FlatGroupByHash` with accumulators, and `BenchmarkGroupByHash` | `results_jmh.csv` | 8 min |
| `./run_parallel.sh` | the query on Trino's operators with 8 threads, including splitting rows between threads | `results_parallel.csv` | 10 min |
| `./run_sql.sh` | whole SQL queries on a Trino server, GPU on and off | `results_sql.csv` | 8 min |
| `MODES=gpu CSV=results_sql_gpu_only.csv ./run_sql.sh` | only the GPU, without CPU queries in between | `results_sql_gpu_only.csv` | 1 min |
| `NODES=2 MODES=cpu,cpu-raw,gpu-exchange,gpu CSV=results_sql_2nodes.csv ./run_sql.sh` | the same with two nodes in one process | `results_sql_2nodes.csv` | 6 min |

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
  `group-ids` is the design of `LongGroupByHash` rewritten for the GPU, `cpu` the same in C++ on one core
- `stream16` and `stream128` are the algorithm that the GPU operator uses, with a buffer of 16M or 128M rows
- In `results_jmh.csv`, `ns_per_row` of source `gpu` includes loading the data and copying the result back, and
  the column `error` has the time of the aggregation alone. With 8 threads, the source `jmh` does not include
  splitting the rows between threads
- SQL modes: `cpu` is Trino's default, `cpu-raw` has no partial aggregation, `gpu` is the GPU aggregation.
  With one node, `gpu` skips the exchange between stages; `gpu-exchange` and `gpu-partial` keep it, without and
  with aggregation before it. With two nodes, `gpu` aggregates before and after the exchange, `gpu-exchange`
  only after it

## Results

Ryzen 7 7800X3D (8 cores), GeForce RTX 5070 Ti (16 GB, PCIe 4 x16), WSL2. Measured on 31 December 2026 with this branch,
which is based on Trino 485-SNAPSHOT (a31a4603); SQL on 2 January 2027. `results_bench.txt` and `results_incremental.csv` are from 30 December;
they run no Trino code. The same tables for Trino 484 are in the history of this file.
100M rows, uniform keys, ns per row.

SQL, one node:

| Keys | 1K | 100K | 1M | 10M | 50M | all unique |
|---|---|---|---|---|---|---|
| Trino default | 1.1 | 2.7 | 22 | 23 | 28 | 34 |
| Trino without partial aggregation | 5.7 | 5.6 | 8.2 | 16 | 22 | 31 |
| GPU | 1.3 | 1.2 | 1.3 | 1.9 | 3.3 | 9.7 |
| GPU, no CPU queries in between | 1.4 | 1.3 | 1.4 | 1.8 | 2.9 | 7.7 |

SQL, two nodes in one process, which share the CPU and the GPU:

| Keys | 1K | 100K | 1M | 10M | 50M | all unique |
|---|---|---|---|---|---|---|
| Trino default | 0.89 | 3.2 | 27 | 28 | 34 | 39 |
| Trino without partial aggregation | 10 | 10 | 11 | 19 | 28 | 41 |
| GPU after the exchange only | 9.4 | 9.4 | 9.7 | 11 | 16 | 25 |
| GPU before and after the exchange | 1.4 | 1.5 | 1.9 | 4.7 | 11 | 17 |

Until 2 January 2027 these tables were wrong in Trino's disfavor: Trino's test server, which runs the queries, is limited to
4 worker threads per node and small exchange buffers. `SqlBench` now sets Trino's defaults, 32 threads here, and
gives each of two nodes half of them, because they share the CPU. On one node this made Trino up to 1.5 times as fast.

Operators without SQL, 8 threads:

| Keys | 1K | 100K | 1M | 10M | 50M |
|---|---|---|---|---|---|
| Trino, partial and final (default) | 0.95 | 2.0 | 19 | 17 | 21 |
| Trino, all rows exchanged between threads | 2.6 | 2.7 | 3.5 | 14 | 18 |
| GPU, called from Java | 0.78 | 0.80 | 0.91 | 1.4 | 2.5 |

- 1M keys is a bad case for Trino's default: 79% of the rows leave the partial step, just below the 80% at which
  Trino turns it off
- With 1K keys Trino's default is faster than the GPU, on one and on two nodes: copying the rows
  into the buffers for the GPU takes about as much CPU time as Trino takes to aggregate them, as its hash table is tiny
- With few keys most of the GPU's time is loading: about 0.9 ns per row, against 0.04 for aggregating 1K keys

## Limits of these numbers

- One PC, no real network between nodes, synthetic data
- On one node, the row "GPU" can include waking up the GPU. During the CPU queries before it, the GPU has no work, and
  after more than about 5 s its memory clock drops from 14001 to 405-810 MHz, which slows down the next query. The CPU
  queries in between take about 3 s with 1M keys, 4 s with 10M and 5-7 s above. Waiting 12 s without any CPU query has
  the same effect, and a second GPU query right after the first is fast again
- SQL queries get faster over the first 10-20 runs, while the JVM compiles the code. `SqlBench` therefore warms up with 20
  rounds before the first measurement. After that, each case has one more warm-up round, so single runs can still be slow
- `SqlBench` collects garbage after creating the table. Otherwise the first collection moves about 2 GB of the new table
  while a query is measured, which stops all queries for 100-200 ms
- Some JMH errors are large, because there are few iterations: see the column `error`
