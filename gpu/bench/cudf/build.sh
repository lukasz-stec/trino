#!/usr/bin/env bash
# Optional: groupby_cudf, and groupby_incremental with the libcudf algorithms, into gpu/target/bench/cudf.
# Run ./setup.sh once before
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ENV="$HOME/micromamba/envs/cudf-cpp"; CUDA="${CUDA_HOME:-/usr/local/cuda}"; ARCH="${GPU_ARCH:-sm_120}"
[ -x "$ENV/bin/cmake" ] || { echo "libcudf environment not found; run ./setup.sh first" >&2; exit 1; }
mkdir -p ../../target/bench
BUILD="$(realpath ../../target/bench)/cudf"
export PATH="$ENV/bin:$PATH"
cmake -S . -B "$BUILD" -G Ninja -DCMAKE_PREFIX_PATH="$ENV" -DCMAKE_CUDA_ARCHITECTURES="${ARCH#sm_}" \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++ -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc"
cmake --build "$BUILD"
echo "built in $BUILD"
