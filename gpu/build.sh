#!/usr/bin/env bash
# Builds the native library and the tests into gpu/target. See README.md
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p target
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -O3 -arch="${GPU_ARCH:-sm_120}" -std=c++17 -shared -Xcompiler -fPIC,-fvisibility=hidden \
    -o target/libgpu_groupby.so native/gpu_groupby.cu
MAIN="$(ls ../core/trino-main/target/trino-main-*.jar | grep -v 'tests\|sources\|javadoc')"
(cd test && "${MVN:-mvn}" -q -B dependency:copy-dependencies -DoutputDirectory="$PWD/../target/lib" -DincludeScope=runtime)
"${JAVA_HOME:?}/bin/javac" -proc:none -nowarn -d target/classes -cp "$MAIN:target/lib/*" test/bench/*.java
echo "built in $PWD/target"
