# GPU aggregation: native library and tests

Experimental. With the session property `gpu_aggregation_enabled`, Trino runs `GROUP BY` one `bigint`
with `count(*)`, `count(x)` and `sum(x)` of one `bigint` column on an NVIDIA GPU. The Java side is in
`core/trino-main`, package `io.trino.operator.gpu`; the planner's rules are in `GpuAggregationSupport`.

- `native/`: the CUDA library. `gpu_groupby.cu` is the C interface that Java calls, `groupby_common.cuh`
  has the kernels, including some that only the benchmarks use
- `test/`: tests, as programs with a `main` method. They are not part of Trino's Maven build
- `bench/`: benchmarks against Trino's own operators and libcudf, and their results. See [bench/README.md](bench/README.md)

## Build and test

Needs Linux or WSL2, an NVIDIA GPU with 16 GB, the CUDA toolkit, JDK 25, Maven, and about 24 GB of free memory.

```
# in the root directory
./mvnw install -pl core/trino-main,plugin/trino-memory,plugin/trino-tpch,testing/trino-testing -am -DskipTests -Dair.check.skip-all=true
GPU_ARCH=sm_120 gpu/build.sh   # library and tests, into gpu/target. sm_120 is Blackwell, the default
gpu/test.sh                    # about 3 minutes
```

To use the library in a Trino server, add to `etc/jvm.config`:

```
-Dgpu.library=/path/to/libgpu_groupby.so
--enable-native-access=ALL-UNNAMED
```

## GPU memory

Queries wait until there is enough GPU memory for them. Before a query starts, the coordinator reserves the memory
that it is expected to need on every node, first come, first served, until all its tasks have ended
(`GpuMemoryAdmission`). Waiting queries are in the state `STARTING`. The setting, in `etc/config.properties`:

```
gpu-aggregation.max-memory-per-node=12GB   # the default, for a GPU with 16 GB. Leave about 2 GB free
```

The estimate (`GpuMemoryEstimator`) comes from table statistics: about 0.4 GB up to 1M groups, above that 1 GB + 75 bytes per
group, twice as much if the values can be null. Without statistics about the key, every row counts as a group. If the number
of rows is unknown too, the query reserves everything, so such queries run one after another.

Estimates can be too low, and other programs use the GPU too. So each node also checks the memory that is really free
before every step of an aggregation, i.e. a chunk of 1M rows or the final merge (`GpuMemoryGate`):

- If the step might not fit, the aggregation pauses, and so do the drivers that feed it. It goes on when others have ended.
- Older queries come first, in the same order on all nodes, so that nodes do not block each other.
- If all others are paused as well, the oldest query goes on anyway, because steps usually need less than they might. Only
  if memory really runs out, the youngest queries fail. They also fail if an older one has waited 30 seconds for them.
- Aggregating before the exchange does not pause. It passes its remaining rows on unaggregated instead.

## Limits

- Only tested on one GeForce RTX 5070 Ti, with several nodes only inside one process
- Trino's experimental V2 engine declines plan fragments with a GPU aggregation, they run on the default engine
- GPU memory is not part of Trino's memory accounting. A query that needs more than there is fails; there is
  no spilling. If queries need much more than estimated, the youngest of them can fail
- A query keeps its GPU memory until it has ended, also while the client reads the result slowly. Coordinators and clusters
  that share a GPU do not know about each other
- An overflow is an error if the sum, or the partial sum of a node, does not fit into a `bigint`
