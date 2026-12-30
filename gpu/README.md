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

## Limits

- Only tested on one GeForce RTX 5070 Ti, with several nodes only inside one process
- Trino's experimental V2 engine declines plan fragments with a GPU aggregation, they run on the default engine
- GPU memory is not part of Trino's memory accounting. A query that does not fit fails; there is no spilling
- An overflow is an error if the sum, or the partial sum of a node, does not fit into a `bigint`
