#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P="${P:-/srv/dev/projects/m5n-fast}"
R="${R:-/srv/dev-bulk/builds/m5n/release}"
ROCM="${VEGAJET_ROCM_PATH:-/srv/dev/opt/therock-7.12}"
FORECAST="/srv/dev/projects/irongate/sim/forecast"

export VJ_ALLOW_GPU=0
export TMPDIR="$HERE/tmp"
export PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

CTRL_HIP="$P/ops/kernels/m5n/vj_m5n_solo.hip"
CAND_HIP=""
TAG=""
NO_BUILD=0
UP_N=0
DOWN_N=0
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
        --small) UP_N=64; DOWN_N=256; shift ;;
        --full-up) UP_N=0; shift ;;
        --full-down) DOWN_N=0; shift ;;
        --up-n) UP_N="$2"; shift 2 ;;
        --down-n) DOWN_N="$2"; shift 2 ;;
        -h|--help)
            echo "usage: $0 [CAND_HIP | CTRL_HIP CAND_HIP] [--ctrl PATH] [--cand PATH] [--tag TAG] [--small] [--up-n N] [--down-n N] [--no-build]"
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

ulimit -c 0

for s in 4 8; do
    for inp in real route; do
        for gate in 0 1; do
            name="sim-up-s${s}-${inp}-g${gate}"
            SUMMARY="$LOGDIR/${name}.json" nice -n 16 "$FORECAST" \
                "$HERE/sim-up" "$R/work" "$CTRL_CO" "$CAND_CO" "$s" "$inp" "$gate" "$UP_N" \
                > "$LOGDIR/${name}.log" 2>&1 || { tail -20 "$LOGDIR/${name}.log" >&2; exit 1; }
            grep -m1 'CPU/ctrl/cand+guards exact' "$LOGDIR/${name}.log"
        done
    done
done

for k in 512 1280 1536 1600 1632 4096; do
    name="sim-down-k${k}"
    SUMMARY="$LOGDIR/${name}.json" nice -n 16 "$FORECAST" \
        "$HERE/sim-down" "$R/work" "$CTRL_CO" "$CAND_CO" "$k" real "$DOWN_N" \
        > "$LOGDIR/${name}.log" 2>&1 || { tail -20 "$LOGDIR/${name}.log" >&2; exit 1; }
    grep -m1 'CPU/ctrl/cand+guards exact' "$LOGDIR/${name}.log"
done

python3 -B - "$LOGDIR" <<'PY' | tee "$LOGDIR/sim_summary.txt"
import glob, json, os, sys
logdir = sys.argv[1]
print(f"{'case':24} {'kernel':14} {'ctrl_us':>10} {'cand_us':>10} {'delta_us':>10}")
for p in sorted(glob.glob(os.path.join(logdir, "sim-*.json"))):
    d = json.load(open(p))
    assert d["rc"] == 0 and not d["failed"], (p, d)
    ks = d["kernels"]
    by_base = {}
    for k, v in ks.items():
        base = k.split()[0].split("@")[0]
        mod = "[2]" if "[2]" in k else "[1]"
        by_base.setdefault(base, {})[mod] = v["us"]
    cname = os.path.basename(p)[:-5]
    for base, m in by_base.items():
        c1, c2 = m.get("[1]", 0.0), m.get("[2]", 0.0)
        print(f"{cname:24} {base:14} {c1:10.3f} {c2:10.3f} {c1-c2:10.3f}")
PY
