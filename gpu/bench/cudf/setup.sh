#!/usr/bin/env bash
# One-time setup, run inside WSL. No sudo: everything goes to ~/micromamba.
# Remove it again with: rm -rf ~/micromamba
set -euo pipefail

export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$MAMBA_ROOT_PREFIX/bin/micromamba"

if [ ! -x "$MM" ]; then
    mkdir -p "$MAMBA_ROOT_PREFIX/bin"
    curl -fL -o "$MM.tmp" https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64
    chmod +x "$MM.tmp"
    mv "$MM.tmp" "$MM"
fi

# libcudf only (C++ headers, libraries, CMake config); the cudf Python package is not installed.
# nvcc and g++ come from the system.
"$MM" create -y -n cudf-cpp -c rapidsai -c conda-forge \
    "libcudf=26.10=cuda13*" "cuda-version>=13.0,<14" "cmake>=3.30" ninja
