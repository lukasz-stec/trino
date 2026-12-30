#!/usr/bin/env bash
# Runs the whole incremental benchmark inside WSL (about 12 minutes; keep the GPU idle).
#   ./run_incremental.sh [output.csv]
# One process per key count and batch size, and libcudf separate from the other algorithms: a
# "cudf stream" run keeps its GPU memory until the process ends. The main part runs twice, so
# that disturbed measurements show up as disagreement (the CSV then has two rows).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.sh
OUT="$(realpath -m "${1:-${RESULTS:-.}/results_incremental.csv}")"
CSV="$(mktemp)"; LOG="$(mktemp)"
OWN="group-ids,basic,aos,smem,part,sort,stream16,stream128"
echo "skew,keys,algo,batch,cores,gather,copy,agg,finish,back,total,pipelined,busy,core_ms,kernels,ok,peak_gb" > "$CSV"
failed=0
run() {
    if ! timeout 170 "$BIN" "$@" --reps 1 --csv "$CSV" > "$LOG" 2>&1; then failed=1; echo "FAILED: $*"; tail -2 "$LOG"; fi
}
both() { run "$@" --algos "$OWN"; run "$@" --algos "cudf merge,cudf stream"; }
for pass in 1 2; do
    for k in 16 1e3 1e5 1e6 1e7 5e7; do both --keys $k; both --keys $k --batches 1048576; done
    for k in 1e3 1e5 1e6 1e7 5e7; do both --keys $k --skew 4; done
    echo "pass $pass done after $SECONDS s"
done
for k in 1e3 1e6 1e7; do
    both --keys $k --batches 131072
    both --keys $k --batches 8192 --rows 20e6
    run --keys $k --sms 8,16,32,48,70 --algos "$OWN,cudf merge"
    for c in 8 16 32 48 70; do run --keys $k --sms $c --algos "cudf stream"; done
done
run --keys 16,1e3,1e5,1e6,1e7,5e7 --algos cpu
cp "$CSV" "$OUT" && rm "$CSV" "$LOG"
echo "finished after $SECONDS s, results in $OUT"
exit $failed
