#!/usr/bin/env bash
# The whole query on 8 CPU cores with Trino's operators, including the cost of splitting rows between
# threads (ParallelGroupByBench), against the GPU: called from Java with Trino pages (mode gpu), and the
# C++ program groupby_incremental (source c++). About 11 minutes; keep the computer idle.
# Results: results_parallel.csv, in ns per input row. cpu_ns_per_row: CPU time of all threads.
# Build first, see README.md
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.sh
T="$(mktemp -d)"; failed=0; ROWS=100000000
echo "source,mode,threads,rows,keys,ns_per_row,error,cpu_ns_per_row,rows_exchanged" > "$T/all.csv"
java() {   # keys mode threadPerDriver threads drivers
    if ! timeout 300 "$JAVA" -cp "$CP" org.openjdk.jmh.Main ParallelGroupByBench -foe true -rf csv -rff "$T/j.csv" \
        -p rows=$ROWS -p groups="$1" -p mode="$2" -p threadPerDriver="$3" -p drivers="$5" > "$T/log" 2>&1; then
        failed=1; echo "FAILED: $*"; tail -5 "$T/log"; return
    fi
    local check; check="$(grep -ho 'CHECK .*' "$T/log" | head -1)"; echo "$check"
    local cpu; cpu="$(grep -ho 'CPUTIME [0-9.]*' "$T/log" | tail -5 | sort -k2 -n | sed -n '3s/CPUTIME //p')"   # median
    python3 -I - "$T/j.csv" "$2" "$4" $ROWS "$1" "$check" "$cpu" >> "$T/all.csv" <<'P'
import csv, re, sys
f, mode, threads, rows, keys, check, cpu = sys.argv[1:]
r = next(csv.DictReader(open(f)))
print(f"java,{mode},{threads},{rows},{keys},{float(r['Score'])/int(rows):.3f},{float(r['Score Error (99.9%)'])/int(rows):.3f},{cpu},{re.search(r'.(\d+) rows exch', check)[1]}")
P
}
for k in 1000 100000 1000000 10000000 50000000; do
    java $k presplit false 8 8
    for m in raw partial; do java $k $m false 8 8; java $k $m true 16 8; done
    for d in 2 8; do java $k gpu false $d $d; done
    timeout 170 "$GPU" --rows $ROWS --keys $k --batches 1048576 --algos group-ids,stream16 --reps 3 --csv "$T/g.csv" > "$T/log" 2>&1 || { failed=1; echo "FAILED: gpu $k"; tail -3 "$T/log"; }
    grep -o '^K = .*)' "$T/log"
    awk -F, -v rows=$ROWS '{ printf "c++,%s,,%d,%s,%.3f,,,\n", $3, rows, $2, $12*1e6/rows }' "$T/g.csv" >> "$T/all.csv"; rm -f "$T/g.csv"
    echo "$k keys done after $SECONDS s"
done
cp "$T/all.csv" "$RESULTS/results_parallel.csv" && rm -r "$T"
exit $failed
