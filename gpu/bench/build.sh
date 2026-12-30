#!/usr/bin/env bash
# Builds the benchmarks into gpu/target/bench. Run ../build.sh first; cudf/ is separate. See README.md
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
O="$(realpath ../target)/bench"; CUDA="${CUDA_HOME:-/usr/local/cuda}"
mkdir -p "$O/classes" "$O/upstream"
# the C++ programs. CUPTI measures the time per kernel; /usr/lib/wsl/lib has the driver in WSL
NVCC=("$CUDA/bin/nvcc" -O3 -arch="${GPU_ARCH:-sm_120}" -std=c++17 -I../native)
"${NVCC[@]}" -o "$O/groupby_bench" native/groupby_bench.cu & a=$!
"${NVCC[@]}" -o "$O/groupby_incremental" native/groupby_incremental.cu -L"$CUDA/targets/x86_64-linux/lib" -L/usr/lib/wsl/lib \
    -lcupti -lcuda -Xlinker -rpath="$CUDA/targets/x86_64-linux/lib" & b=$!
# the Java benchmarks
"${MVN:-mvn}" -q -B dependency:copy-dependencies -DoutputDirectory="$O/lib" -DincludeScope=runtime
MAIN="$(realpath ../../core/trino-main/target)"
TESTS="$(ls "$MAIN"/trino-main-*-tests.jar)"
CP="$O/../classes:$(ls "$MAIN"/trino-main-*.jar | grep -v 'tests\|sources\|javadoc'):$O/../lib/*:$O/lib/*"
"${JAVA_HOME:?}/bin/javac" -proc:full -nowarn -d "$O/classes" -cp "$CP" java/bench/*.java
# Trino's own BenchmarkGroupByHash, unmodified: generate the code JMH needs to run it
rm -rf "$O/upstream"
mkdir -p "$O/upstream/in" "$O/upstream/src" "$O/upstream/classes"
(cd "$O/upstream/in" && "$JAVA_HOME/bin/jar" xf "$TESTS" io/trino/operator)
find "$O/upstream/in" -name '*.class' ! -name 'BenchmarkGroupByHash.class' ! -name 'BenchmarkGroupByHash$*' -delete
"$JAVA_HOME/bin/java" -cp "$TESTS:$CP" org.openjdk.jmh.generators.bytecode.JmhBytecodeGenerator \
    "$O/upstream/in" "$O/upstream/src" "$O/upstream/classes" > "$O/upstream/log" 2>&1 || { cat "$O/upstream/log"; exit 1; }
find "$O/upstream/src" -name '*.java' > "$O/upstream/files"
"$JAVA_HOME/bin/javac" -proc:none -nowarn -cp "$TESTS:$CP" -d "$O/upstream/classes" "@$O/upstream/files"
wait $a; wait $b
echo "built in $O"
