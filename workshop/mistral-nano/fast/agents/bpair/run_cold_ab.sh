#!/usr/bin/env bash
set -euo pipefail

if [[ "${VJ_ALLOW_GPU:-0}" != "1" ]]; then
    echo "REFUSED: VJ_ALLOW_GPU must be 1 (and run inside gpuq) for cold-L2 A/B GPU checks" >&2
    exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P="${P:-/srv/dev/projects/m5n-fast}"
R="${R:-/srv/dev-bulk/builds/m5n/release}"
ROCM="${VEGAJET_ROCM_PATH:-/srv/dev/opt/therock-7.12}"

export TMPDIR="$HERE/tmp"
export PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

CTRL_HIP="$P/ops/kernels/m5n/vj_m5n_solo.hip"
CAND_HIP=""
TAG=""
NO_BUILD=0
WITH_ROUTE=0
PIPE_CTRL=2
PIPE_CAND=2

POS=()
while (($#)); do
    case "$1" in
        --ctrl) CTRL_HIP="$2"; shift 2 ;;
        --cand) CAND_HIP="$2"; shift 2 ;;
        --pipe-ctrl) PIPE_CTRL="$2"; shift 2 ;;
        --pipe-cand) PIPE_CAND="$2"; shift 2 ;;
        --tag) TAG="$2"; shift 2 ;;
        --no-build) NO_BUILD=1; shift ;;
        --with-route) WITH_ROUTE=1; shift ;;
        -h|--help)
            echo "usage: VJ_ALLOW_GPU=1 $0 [CAND_HIP | CTRL_HIP CAND_HIP] [--ctrl PATH] [--cand PATH] [--tag TAG] [--with-route] [--no-build]"
            exit 0 ;;
        *) POS+=("$1"); shift ;;
    esac
done

if ((${#POS[@]} == 1)); then
    CAND_HIP="${POS[0]}"
elif ((${#POS[@]} == 2)); then
    CTRL_HIP="${POS[0]}"
    CAND_HIP="${POS[1]}"
elif ((${#POS[@]} > 2)); then
    echo "too many positional args" >&2
    exit 2
fi

if [[ -z "$CAND_HIP" ]]; then
    CAND_HIP="$CTRL_HIP"
fi

if [[ -z "$TAG" ]]; then
    if [[ "$(readlink -f "$CTRL_HIP")" == "$(readlink -f "$CAND_HIP")" && "$PIPE_CTRL" == "$PIPE_CAND" ]]; then
        TAG="stock_vs_stock"
    else
        TAG="ab_$(basename "${CAND_HIP%.hip}")"
    fi
fi

if (( !NO_BUILD )); then
    "$HERE/build_solo_tests.sh" --ctrl "$CTRL_HIP" --cand "$CAND_HIP" \
        --pipe-ctrl "$PIPE_CTRL" --pipe-cand "$PIPE_CAND" --tag "$TAG"
fi

OUT="$HERE/out/$TAG"
LOGDIR="$HERE/logs/$TAG"
mkdir -p "$LOGDIR"
CTRL_CO="$OUT/ctrl.co"
CAND_CO="$OUT/cand.co"

inputs=(real)
if (( WITH_ROUTE )); then
    inputs=(real route)
fi

for s in 4 8; do
    for inp in "${inputs[@]}"; do
        for gate in 0 1; do
            name="cold-up-s${s}-${inp}-g${gate}"
            "$HERE/cold-up" "$R/work" "$CTRL_CO" "$CAND_CO" "$s" "$inp" "$gate" \
                | tee "$LOGDIR/${name}.log"
            grep -m1 'CPU/ctrl/cand+guards exact' "$LOGDIR/${name}.log" >/dev/null
        done
    done
done

for k in 512 1280 1536 1600 1632 4096; do
    name="cold-down-k${k}"
    "$HERE/cold-down" "$R/work" "$CTRL_CO" "$CAND_CO" "$k" real \
        | tee "$LOGDIR/${name}.log"
    grep -m1 'CPU/ctrl/cand+guards exact' "$LOGDIR/${name}.log" >/dev/null
done
