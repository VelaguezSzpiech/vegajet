#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P="${P:-/srv/dev/projects/m5n-fast}"
B="${B:-/srv/dev-bulk/builds/m5n/fast}"
R="${R:-/srv/dev-bulk/builds/m5n/release}"
ROCM="${VEGAJET_ROCM_PATH:-/srv/dev/opt/therock-7.12}"

export VJ_ALLOW_GPU=0
export TMPDIR="$HERE/tmp"
export PYTHONDONTWRITEBYTECODE=1
export PATH="$ROCM/lib/llvm/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

CTRL_HIP="$P/ops/kernels/m5n/vj_m5n_solo.hip"
CAND_HIP=""
PIPE_CTRL=2
PIPE_CAND=2
TAG=""
PROBES_ONLY=0
KERNELS_ONLY=0

POS=()
while (($#)); do
    case "$1" in
        --ctrl) CTRL_HIP="$2"; shift 2 ;;
        --cand) CAND_HIP="$2"; shift 2 ;;
        --pipe-ctrl) PIPE_CTRL="$2"; shift 2 ;;
        --pipe-cand) PIPE_CAND="$2"; shift 2 ;;
        --tag) TAG="$2"; shift 2 ;;
        --probes-only) PROBES_ONLY=1; shift ;;
        --kernels-only) KERNELS_ONLY=1; shift ;;
        -h|--help)
            echo "usage: $0 [CAND_HIP | CTRL_HIP CAND_HIP] [--ctrl PATH] [--cand PATH] [--pipe-ctrl N] [--pipe-cand N] [--tag TAG] [--probes-only] [--kernels-only]"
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

mkdir -p "$HERE/tmp" "$HERE/out/$TAG"
OUT="$HERE/out/$TAG"
LOG="$OUT/build.log"
: > "$LOG"

if (( !KERNELS_ONLY )); then
    echo "[build] cpu_oracle" | tee -a "$LOG"
    bash "$B/verified-build" "bpair-cpu-oracle" \
        g++ -std=c++20 -O3 -fno-strict-aliasing -ffp-contract=off \
        -I"$HERE" -I"$P" "$HERE/cpu_oracle.cpp" -o "$HERE/cpu_oracle" >>"$LOG" 2>&1

    for mode in sim cold; do
        extra=()
        if [[ "$mode" == "sim" ]]; then
            extra=(-DPROBE_ONLY)
        fi
        for kind in up down; do
            echo "[build] $mode-$kind" | tee -a "$LOG"
            bash "$B/verified-build" "bpair-$mode-$kind" \
                "$ROCM/bin/hipcc" --offload-arch=gfx906 -fuse-cuid=none -O3 -std=c++17 \
                -I"$HERE" -I"$P" -I"$P/ops/kernels/m5n" "${extra[@]}" \
                -DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 \
                -Wl,-rpath,"$ROCM/lib" \
                "$HERE/probe_$kind.hip" -o "$HERE/$mode-$kind" >>"$LOG" 2>&1
        done
    done
fi

if (( !PROBES_ONLY )); then
    compile_kernel() {
        local role="$1" src="$2" pipe="$3"
        local hsaco="$HERE/tmp/${TAG}_${role}.hsaco"
        local co="$OUT/${role}.co"
        local isa="$OUT/${role}.isa"
        local gate="$OUT/${role}.gate"
        local src_dir
        src_dir="$(cd "$(dirname "$src")" && pwd)"

        echo "[build] $role.co from $src (PIPE=$pipe)" | tee -a "$LOG"
        bash "$B/verified-build" "bpair-$TAG-$role-co" \
            "$ROCM/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 \
            -I"$P" -I"$P/ops/kernels/m5n" -I"$src_dir" \
            -DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 -DPIPE="$pipe" \
            -x hip "$src" -o "$hsaco" >>"$LOG" 2>&1

        bash "$B/verified-build" "bpair-$TAG-$role-unbundle" \
            "$ROCM/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle \
            --input="$hsaco" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$co" >>"$LOG" 2>&1

        "$ROCM/lib/llvm/bin/llvm-objdump" -d --mcpu=gfx906 "$co" > "$isa"
        python3 -B "$P/tools/vj_strict_gate.py" --max-vgpr 40 --src "$src" \
            --kernarg-map "$HERE/abi" --require-abi-set "$co" | tee "$gate" >>"$LOG"
    }

    compile_kernel ctrl "$CTRL_HIP" "$PIPE_CTRL"
    compile_kernel cand "$CAND_HIP" "$PIPE_CAND"
    sha256sum "$CTRL_HIP" "$CAND_HIP" "$OUT/ctrl.co" "$OUT/cand.co" \
        "$HERE/cpu_oracle" "$HERE/sim-up" "$HERE/sim-down" "$HERE/cold-up" "$HERE/cold-down" \
        > "$OUT/build.sha256"
fi

echo "BUILD PASS tag=$TAG out=$OUT" | tee -a "$LOG"
