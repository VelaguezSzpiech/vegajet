#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Invoke via the workstation heavy CPU wrapper from a new private bulk directory.
set -euo pipefail
umask 077
Q=$(dirname "$(realpath -s "$0")")
N=${1:?native source}
CORPUS=${2:?English corpus.json}
VJ=$(command -v vj)
PY=${SPEC_PY:?TorchSpec interpreter}
export PYTHONPATH=${CPU_SITE:?CPU-only torch site} PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$PWD XDG_CACHE_HOME=$PWD/cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PATH=/usr/bin:/bin
export TORCHINDUCTOR_CACHE_DIR=$PWD/cache/inductor TRITON_CACHE_DIR=$PWD/cache/triton
[[ -f $CPU_SITE/torch/lib/libtorch_cpu.so && ! -e $CPU_SITE/torch/lib/libtorch_hip.so && ! -e $CPU_SITE/torch/lib/libtorch_cuda.so ]]
set -x
g++ -std=c++20 -Wall -Wextra -Werror -I"$N" "$Q/test_capture.cpp" -o test_capture
run() {
    strace -f -qq -e trace=%file -o "$1.files" "${@:2}"
    if grep -E '/dev/(kfd|dri|nvidia)|/sys/(class/(drm|kfd)|devices/virtual/kfd)|execve\("[^"]*/(gpuq|rocm-smi|rocminfo|nvidia-smi)"' "$1.files"; then exit 1; fi
}
run generate "$PY" "$Q/test_export.py" generate "$CORPUS"
run capture "$VJ" spec capture --engine hy41 --npz q07-train-synthetic/npz/*.npz q07-eval-synthetic/npz/*.npz --eval-fraction 0.5 --out dense --json
run preflight "$VJ" spec preflight --engine hy41 --device cpu --data dense --json
run kv "$VJ" spec preflight --engine hy41 --device cpu --data replay --hidden-size 576 --json
run verify "$PY" "$Q/test_export.py" verify
run trainer "$PY" "$Q/test_train.py"
