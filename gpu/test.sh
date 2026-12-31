#!/usr/bin/env bash
# Correctness of the GPU aggregation: the shared aggregation alone, and SQL on Trino servers (1 node,
# 3 nodes) at the same time, then SQL with Trino's V2 engine enabled and with very little
# GPU memory, then running out of GPU memory.
# Build first, see README.md
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"; O="$PWD/target"; JAVA="${JAVA_HOME:?}/bin/java"
FORK="$(ls ../core/trino-main/target/trino-main-*.jar | grep -v "tests\|sources\|javadoc")"
FLAGS=(-Dgpu.library="$O/libgpu_groupby.so" --enable-native-access=ALL-UNNAMED --add-modules=jdk.incubator.vector --sun-misc-unsafe-memory-access=allow -Dgpu.check-memory=true)
SMALL=(-Dgpu.chunk-rows=100000 -Dgpu.buffer-rows="${BUFFER:-300000}")   # reaches more paths with little data
run() {   # name, heap, class and arguments
    local log="$O/test-$1.log" start=$SECONDS status=0
    timeout 240 "$JAVA" "${FLAGS[@]}" "-Xmx$2" -cp "$O/classes:$FORK:$O/lib/*" "${@:3}" > "$log" 2>&1 || status=$?
    { echo "== $1: exit code $status, $((SECONDS - start)) s, log $log"
      grep "^PASS\|^FAIL\|^ALL\|FAILED\|^Exception\|^Caused\|^	at bench" "$log" | cut -c1-230; } > "$log.short"
    return $status
}
run aggregation 8g "${SMALL[@]}" bench.GpuGroupByTest & a=$!
run sql-1-node 7g "${SMALL[@]}" bench.SqlTest 0 & b=$!
run sql-3-nodes 8g "${SMALL[@]}" bench.SqlTest 2 & c=$!
failed=0
for p in $a $b $c; do wait $p || failed=1; done
run sql-3-nodes-v2 8g "${SMALL[@]}" -Dv2=true bench.SqlTest 2 & a=$!
# so little GPU memory that aggregations have to wait for each other, and the coordinator does not prevent it
run sql-3-nodes-little-memory 8g "${SMALL[@]}" -Dgpu.max-memory=1500000000 -Dgpu-memory=1TB bench.SqlTest 2 & b=$!
for p in $a $b; do wait $p || failed=1; done
run gpu-memory 18g bench.GpuMemoryTest || failed=1   # alone, because it fills the GPU
cat "$O"/test-{aggregation,sql-1-node,sql-3-nodes,sql-3-nodes-v2,sql-3-nodes-little-memory,gpu-memory}.log.short
exit $failed
