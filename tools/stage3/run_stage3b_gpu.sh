#!/usr/bin/env bash
# One stage per invocation. GPU paths are exclusively for an admitted coordinator.
set -euo pipefail
umask 077
HERE=$(dirname -- "$(realpath -- "$0")")
# Freeze the host paths before HOME changes inside the sandbox.
export VJ_SWARM_ROOT=${VJ_SWARM_ROOT:-$HOME/.local/state/vegajet-ds41}
export VJ_STAGE3_WORK=${VJ_STAGE3_WORK:-$VJ_SWARM_ROOT/stage3}
W=$VJ_STAGE3_WORK
PY=${VJ_STAGE3_PYTHON:-$(type -P python3)}
usage(){
  echo 'Usage: ./run_stage3b_gpu.sh [--format q3|fitq_t3] {--self-test|prepare|repack|verify}'
  echo '       ./run_stage3b_gpu.sh [--format q3|fitq_t3] {cap1|native|cap2|draft|cap3|scales} --device {cpu|cuda:0}'
  echo '       ./run_stage3b_gpu.sh --format fitq_t3 repack --fitq-gpu'
}
bad(){ usage >&2; exit 2; }
fmt=q3
if [[ ${1:-} == --format ]]; then
  [[ ${2:-} == q3 || ${2:-} == fitq_t3 ]] || bad
  fmt=$2; shift 2
fi
device=cpu
case ${1:-} in
  --help|-h) usage; exit 0;;
  --self-test|prepare|verify) [[ $# == 1 ]] || bad;;
  repack)
    if [[ $# != 1 ]]; then
      [[ $fmt == fitq_t3 && $# == 2 && $2 == --fitq-gpu ]] || bad
      device=packer
    fi;;
  cap1|native|cap2|draft|cap3|scales)
    [[ $# == 3 && $2 == --device && ( $3 == cuda:0 || $3 == cpu ) ]] || bad
    device=$3;;
  *) bad;;
esac
[[ $PY == /* && -x $PY && $W == /* && $W != / && $(realpath -m -- "$W") == "$W" ]] || {
  echo 'STOP: require an absolute Python executable and canonical private work directory' >&2; exit 2;
}
mkdir -p -- "$W"
cd -- "$W"
unset PYTHONPATH PYTHONOPTIMIZE PYTHONHOME PYTHONSAFEPATH
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
host(){
  unset VJ_ALLOW_GPU
  export HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
  export HOME=$W TMPDIR=$W XDG_CACHE_HOME=$W/.cache
  exec bwrap --ro-bind / / --dev /dev --unshare-net --bind "$W" "$W" --chdir "$W" "$PY" -B -u "$@"
}
if [[ $1 == --self-test ]]; then
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  host "$HERE/selftest.py"
fi
if [[ $device == cpu ]]; then host "$HERE/stage3b.py" --format "$fmt" "$@"; fi
# Never request a lease for an already committed conversion or host-only checks.
if [[ $device == packer && ( -e preKD || -s .repack/converted.json ) ]]; then
  host "$HERE/stage3b.py" --format "$fmt" repack --finish
fi
[[ ${VJ_ALLOW_GPU:-0} == 1 && -s inputs.json ]] || { echo 'STOP: require prepare and VJ_ALLOW_GPU=1' >&2; exit 2; }
[[ ${GUARD:-} == /* && -x ${GUARD:-} ]] || { echo 'STOP: set GUARD to the approved absolute guard executable' >&2; exit 2; }
cards=1
if [[ $device == packer ]]; then cards=0,1,2; fi
gpuq run --cards "$cards" --max-sec 1800 --wait 30 --purpose "Stage3B $fmt $1" -- \
  timeout -k 30 1620 bash -euc '
    cards=$1; py=$2; shift 2
    [[ ${VJ_ALLOW_GPU:-} == 1 && ${ROCR_VISIBLE_DEVICES:-} == "$cards" ]] || exit 2
    "$GUARD"
    if [[ $cards == 1 ]]; then
      case ${HIP_VISIBLE_DEVICES:-} in ""|0|1) ;; *) exit 2;; esac
      case ${CUDA_VISIBLE_DEVICES:-} in ""|0|1) ;; *) exit 2;; esac
      export HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
    else
      case ${HIP_VISIBLE_DEVICES:-} in ""|0,1,2) ;; *) exit 2;; esac
      case ${CUDA_VISIBLE_DEVICES:-} in ""|0,1,2) ;; *) exit 2;; esac
    fi
    export HOME=$PWD TMPDIR=$PWD XDG_CACHE_HOME=$PWD/.cache
    mkdir -p "$XDG_CACHE_HOME/torch/kernels"
    exec "$py" -B -u "$@"
  ' stage3b "$cards" "$PY" "$HERE/stage3b.py" --format "$fmt" "$@"
if [[ $device == packer ]]; then host "$HERE/stage3b.py" --format "$fmt" repack --finish; fi
