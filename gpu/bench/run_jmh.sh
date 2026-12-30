#!/usr/bin/env bash
# Trino's real group-by classes (JMH) against groupby_incremental on the same data (about 8 minutes;
# keep the computer idle). Results: results_jmh.csv, in ns per row of the whole input.
# Build first, see README.md
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.sh
T="$(mktemp -d)"; failed=0
echo "source,op,algorithm,threads,rows,keys,batch,ns_per_row,error" > "$T/all.csv"

jmh() {   # name threads rows keys hash benchmarks [jmh options]
    local name=$1 threads=$2 rows=$3 keys=$4 hash=$5 what=$6; shift 6
    if ! timeout 400 "$JAVA" -cp "$CP" org.openjdk.jmh.Main "bench.GroupByBench.($what)\$" -foe true -t "$threads" \
        -p rows="$rows" -p groups="$keys" -p hash="$hash" -rf csv -rff "$T/j.csv" "$@" > "$T/log" 2>&1; then
        failed=1; echo "FAILED: $name $*"; tail -5 "$T/log"; return
    fi
    grep -ho 'CHECK .*' "$T/log" | sort -u
    python3 -I - "$T/j.csv" "$name" "$threads" "$rows" "$keys" >> "$T/all.csv" <<'P'
import csv, sys
f, name, threads, rows, keys = sys.argv[1:]
for r in csv.DictReader(open(f)):
    op = 'ids' if r['Benchmark'].endswith('addPages') else 'agg'
    s, e = float(r['Score']) / int(rows), float(r['Score Error (99.9%)']) / int(rows)
    print(f"jmh,{op},{name},{threads},{rows},{keys},8192,{s:.3f},{e:.3f}")
P
}
gpu() {   # op rows keys batch algorithms
    if ! timeout 170 "$GPU" --op "$1" --rows "$2" --keys "$3" --batches "$4" --algos "$5" --reps 2 --csv "$T/g.csv" > "$T/log" 2>&1; then
        failed=1; echo "FAILED: gpu $*"; tail -3 "$T/log"; fi
    grep -o '^K = .*)' "$T/log"
    # for the GPU: ns_per_row = pipelined (loading + aggregation + result back), error column = GPU aggregation alone
    awk -F, -v op="$1" -v rows="$2" '{ if ($3 == "cpu") printf "c++,%s,cpu,1,%d,%s,8192,%.3f,\n", op, rows, $2, $8*1e6/rows;
        else printf "gpu,%s,%s,,%d,%s,%s,%.3f,%.3f\n", op, $3, rows, $2, $4, $12*1e6/rows, ($8+$9)*1e6/rows }' "$T/g.csv" >> "$T/all.csv"
    rm -f "$T/g.csv"
}

# 1. Trino's own benchmark, unmodified: 10M rows, 3M groups, FlatGroupByHash
"$JAVA" -cp "$UPSTREAM" org.openjdk.jmh.Main 'BenchmarkGroupByHash.addPages' -p dataType=BIGINT -p channelCount=1 \
    -p cacheHashValue=false,true -jvmArgs "-Xmx10g --add-modules=jdk.incubator.vector" 2>/dev/null | grep '^Benchmark' | tee "$T/upstream"
# 2. The same size with my benchmark and on the GPU
for h in BIGINT FLAT; do jmh "$h" 1 10000000 3000000 $h 'addPages|aggregate'; jmh "$h" 8 10000000 3000000 $h 'addPages|aggregate'; done
gpu ids 10000000 3000000 1048576 group-ids,cpu
gpu agg 10000000 3000000 1048576 group-ids,basic,aos,smem,part,sort,stream16,cpu
gpu agg 10000000 3000000 1048576 "cudf merge,cudf stream"
echo "part 2 done after $SECONDS s"
# 3. The sizes of results_incremental.csv
for k in 1000 100000 1000000 10000000 50000000; do
    jmh BIGINT 1 100000000 $k BIGINT 'aggregate' -wi 2 -i 3
    jmh BIGINT 8 100000000 $k BIGINT 'aggregate' -wi 2 -i 4
    gpu agg 100000000 $k 1048576 group-ids,smem,stream16,cpu
    echo "$k keys done after $SECONDS s"
done
jmh "BIGINT huge pages" 1 100000000 10000000 BIGINT 'aggregate' -wi 2 -i 3 -jvmArgsAppend -XX:+UseTransparentHugePages
cp "$T/all.csv" "$RESULTS/results_jmh.csv" && rm -r "$T"
echo "finished after $SECONDS s"
exit $failed
