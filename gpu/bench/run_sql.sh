#!/usr/bin/env bash
# Whole SQL queries on the Trino fork, CPU and GPU: ./run_sql.sh [rows_in_millions=100] [rounds=7]
#   MODES=gpu,gpu-exchange ./run_sql.sh   only some of the modes
#   NODES=2 MODES=cpu,cpu-raw,gpu-exchange,gpu CSV=results_sql_2nodes.csv ./run_sql.sh   two nodes in one
#       process; gpu aggregates before and after the exchange then, gpu-exchange only after it
#   -> gpu/target/bench/results/results_sql.csv (100M rows: ~8 minutes, 20 GB of memory). Needs an idle PC.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.sh
"$JAVA" --enable-native-access=ALL-UNNAMED --add-modules=jdk.incubator.vector --sun-misc-unsafe-memory-access=allow \
    -Dmodes="${MODES:-cpu,cpu-raw,gpu,gpu-exchange,gpu-partial}" -Dnodes="${NODES:-1}" -Dkeys="${KEYS:-1000,100000,1000000,10000000,50000000,0}" -Dtable-memory=8GB -Dquery-memory=11GB -Xms20g -Xmx20g \
    -cp "$CP" bench.SqlBench "${1:-100}" "${2:-7}" 2> "$O/sql-bench.log" >/dev/null || { grep -a "rror\|xception" "$O/sql-bench.log" | head; exit 1; }
grep -a "^settings\|^table of" "$O/sql-bench.log"
grep -a "^mode,\|^cpu\|^gpu\|^scan" "$O/sql-bench.log" | tee "$RESULTS/${CSV:-results_sql.csv}"
