# Paths for the run_*.sh scripts, which load this file from their own folder. Build first, see README.md
O="$(realpath ../target)/bench"
JAVA="${JAVA_HOME:?}/bin/java"
MAIN="$(realpath ../../core/trino-main/target)"
FORK="$(ls "$MAIN"/trino-main-*.jar | grep -v 'tests\|sources\|javadoc')"
CP="$O/classes:$O/../classes:$FORK:$O/../lib/*:$O/lib/*"
UPSTREAM="$O/upstream/classes:$(ls "$MAIN"/trino-main-*-tests.jar):$CP"
# with libcudf if cudf/build.sh was run; without it, the "cudf" algorithms are reported as failed
[ -n "${GPU:-}" ] || { GPU="$O/cudf/groupby_incremental"; [ -x "$GPU" ] || GPU="$O/groupby_incremental"; }
BIN="${BIN:-$GPU}"
RESULTS="${RESULTS:-$O/results}"   # not results/, which has the published numbers
mkdir -p "$RESULTS"
export JAVA_TOOL_OPTIONS="-Dgpu.library=$O/../libgpu_groupby.so"
