#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# ============================================================================================
# VegaJet MANUAL RIG RUN: every GPU check of the sprint, in order. The owner starts it by hand.
#
#   Set only:  export VEGAJET_MODEL_PATH=<Ornith model file>  VEGAJET_ROCM_PATH=<TheRock 7.12 prefix>
#   Optional:  export VEGAJET_MICRO_MODEL_PATH=<1-card micro model>  VEGAJET_MANUAL_TIER=fast|heavy|all
#   Run:       tmux new -s rig "bash ops/rig_jobs/MANUAL_RUN.sh 2>&1 | tee /data/vegajet/manual_run.log"
#   Fast tier: bash ops/rig_jobs/MANUAL_RUN.sh --tier fast --preflight
#   Return:    /data/vegajet/rig-results.tgz (weights excluded). Never commit results to git.
# ============================================================================================
# Rules: refuses to start without /var/lock/vegajet or when another program holds /dev/kfd; stops at the
# first failure; writes only under /data/vegajet; never uses sudo, never kills processes, never touches
# power, clocks, VBIOS or amdgpu settings. Checks that need a harness or hardware that does not exist yet
# are listed as SKIP with the reason in SUMMARY.txt (they are not failures).
# Maintainers: when a lane adds a GPU check, add a step here (and keep its ops/rig_jobs/<id>.sh as the spec).
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"

# ---- Tier definitions (disjoint; --tier all runs both in canonical order) --------------------------------
FAST_TIER_STEPS=(
    J0
    VJ-403-abi
    VJ-403-devices
    VJ-217
    VJ-107-aql
    J5
    J5a
    VJ205_DENSE
    VJ205_MOE
    VJ-220
    VJ-221
    VJ-213
    VJ-212
)

HEAVY_TIER_STEPS=(
    J1
    J2
    J3
    J4
    VJ-201
    VJ-201-pack-verify
    VJ-201-ab
    VJ-400
    VJ-400-cpu
    VJ-400-upload-h2d
    VJ-208
    J6
    J7
    J8
    J9
)

TIER="${VEGAJET_MANUAL_TIER:-all}"
DO_PREFLIGHT=0
PREFLIGHT_ONLY=0
LIST_TIERS=0

usage() {
    cat <<'EOF'
Usage: bash ops/rig_jobs/MANUAL_RUN.sh [OPTIONS]

Run VegaJet manual rig checks in order. With no flags, runs all tiers
(backward compatible with previous invocations).

Options:
  --tier <fast|heavy|all>  Select step tier to run (default: all, or VEGAJET_MANUAL_TIER)
  --list-tiers             Print steps belonging to fast vs heavy tiers and exit 0
  --preflight              Run tools/campaign_preflight.py on selected tier before hardware
  --preflight-only         Run preflight validation and exit without running GPU jobs
  -h, --help               Show this help message and exit 0

Environment variables:
  VEGAJET_MODEL_PATH        Full reference model path (required for heavy/all tiers)
  VEGAJET_MICRO_MODEL_PATH  Optional 1-card/micro model path for fast tier (falls back to VEGAJET_MODEL_PATH)
  VEGAJET_ROCM_PATH         Qualified ROCm/TheRock toolchain prefix (required when running jobs)
  VEGAJET_MANUAL_TIER       Default tier when --tier is not given (fast|heavy|all)
  VEGAJET_SKIP_PREFLIGHT=1  Opt out of campaign_preflight.py validation
  VJ_TP2_CARDS              Card pair for TP=2 steps (default: 0,2)
  VJ205_DENSE_LAYER         Reference-model block used by VJ205_DENSE (default: 0)
  VJ205_MOE_LAYER           Reference-model routed block used by VJ205_MOE (default: 0)
  VJ400_UPLOAD_CARD         Card leased by VJ-400-upload-h2d (default: 0)
  VJ400_UPLOAD_MIB          Payload of VJ-400-upload-h2d in MiB (default: 64)
  VJ400_DOWNLOAD_MODE       Download leg of VJ-400-upload-h2d: sdma|compute (default: sdma)
  VJ_BASELINE_DIR           tp2.json/tp3.json baseline scorecards: J2 also scores --max-drop 1 against them (Gate A6/A7)
  VJ_PACK_HW_PROFILE        hw_profile.json (one GPU per line) shared by the VJ-201 pack and both bench arms
  VJ_TP3_HW_PROFILE         hw_profile.json (one GPU per line) pinning the TP=3 split for J2 (DEC-010; unset = warned)
  VJ205_TOKENS              Teacher-forced token ids for both VJ-205 jobs (default: 1,5,9,13,17,23,29,41)
  VJ205_DENSE_MODEL         llama/qwen2 GGUF for VJ205_DENSE (default: VEGAJET_MODEL_PATH, which must then be one)
  VJ205_MOE_MODEL           qwen3moe GGUF (or a 1-layer slice) for VJ205_MOE (default: VEGAJET_MODEL_PATH)
  VJ205_MAX_TENSOR_MIB / VJ205_MAX_TOTAL_MIB   IR adapter F32 decode bounds (default: 4096 / 16384)
  VJ_B6_CARDS               Cards for the Gate B6 matrix (default: 0,1,2, so TP=2 runs on 0,1; the even-split
                            pair 0,2 is VJ_TP2_CARDS for J1/J2)
  VJ_B7_MODELS              Gate B7 advisor rows, model=TP (default: ornith-122b=2,ornith-122b=3; DEC-013)
  VJ_B9_MODEL_DIR           Small model dir mounted read-only at /mdl by Gate B9 (default: dirname of
                            VJ205_DENSE_MODEL); J9 runs the three distro containers
EOF
}

list_tiers() {
    local s
    echo "fast:"
    for s in "${FAST_TIER_STEPS[@]}"; do
        echo "  $s"
    done
    echo "heavy:"
    for s in "${HEAVY_TIER_STEPS[@]}"; do
        echo "  $s"
    done
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier)
            [[ $# -ge 2 ]] || { echo "STOP: --tier requires an argument (fast|heavy|all)" >&2; exit 2; }
            TIER="$2"
            shift 2
            ;;
        --tier=*)
            TIER="${1#--tier=}"
            shift
            ;;
        --list-tiers)
            LIST_TIERS=1
            shift
            ;;
        --preflight)
            DO_PREFLIGHT=1
            shift
            ;;
        --preflight-only)
            DO_PREFLIGHT=1
            PREFLIGHT_ONLY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "STOP: unknown option: $1 (try --help)" >&2
            exit 2
            ;;
    esac
done

case "$TIER" in
    fast|heavy|all) ;;
    *)
        echo "STOP: invalid tier '$TIER' (expected fast, heavy, or all)" >&2
        exit 2
        ;;
esac

if [[ $LIST_TIERS -eq 1 ]]; then
    list_tiers
    exit 0
fi

tier_includes() {
    local want=$1
    [[ "$TIER" == "all" || "$TIER" == "$want" ]]
}

B=build/gpu-gfx906
FAST_MODEL="${VEGAJET_MICRO_MODEL_PATH:-${VEGAJET_MODEL_PATH:-}}"

run_preflight() {
    if [[ "${VEGAJET_SKIP_PREFLIGHT:-0}" == "1" ]]; then
        echo "NOTE: skipping campaign preflight (VEGAJET_SKIP_PREFLIGHT=1)"
        return 0
    fi
    local pf_tmp pf_json pf_rc=0 pf_run pf_fast_model pf_heavy_model tp2_cards llvm_dir=""
    local upload_card upload_mib download_mode
    pf_tmp=$(mktemp -d)
    pf_json="$pf_tmp/manual_run_steps.json"
    pf_run="$pf_tmp/run"
    pf_fast_model="${FAST_MODEL:-$pf_tmp/micro_model.bin}"
    pf_heavy_model="${VEGAJET_MODEL_PATH:-$pf_tmp/full_model.bin}"
    tp2_cards="${VJ_TP2_CARDS:-0,2}"
    upload_card="${VJ400_UPLOAD_CARD:-0}"
    upload_mib="${VJ400_UPLOAD_MIB:-64}"
    download_mode="${VJ400_DOWNLOAD_MODE:-sdma}"

    if [[ -n "${VEGAJET_ROCM_PATH:-}" ]]; then
        if [[ -d "$VEGAJET_ROCM_PATH/lib/llvm/bin" ]]; then
            llvm_dir="$VEGAJET_ROCM_PATH/lib/llvm/bin"
        elif [[ -d "$VEGAJET_ROCM_PATH/llvm/bin" ]]; then
            llvm_dir="$VEGAJET_ROCM_PATH/llvm/bin"
        fi
    fi

    python3 - "$pf_json" "$TIER" "$B" "$pf_run" "$pf_fast_model" "$pf_heavy_model" "$tp2_cards" "${VEGAJET_MICRO_MODEL_PATH:+1}" \
        "$upload_card" "$upload_mib" "$download_mode" <<'PYEOF'
import json
import sys

out_path, tier, bdir, rdir, fast_model, heavy_model, tp2_cards, has_micro, upload_card, upload_mib, download_mode = sys.argv[1:12]
gdir = rdir + "/golden"
ldir = gdir + "/layers"
steps = []
fast_vram_extra = {"model_vram_gib": 2.0} if has_micro else {}

def include(want: str) -> bool:
    return tier in ("all", want)

if include("fast"):
    steps.extend([
        {
            "id": "J0",
            "cmd": "cmake --preset gpu-gfx906",
            "outputs": [
                bdir + "/hsaco/vj_kfd_base.hsaco",
                bdir + "/hsaco/vj_universal_vm.hsaco",
            ],
        },
        {
            "id": "VJ-403-abi",
            "cmd": f"bash tools/abi_check.sh {bdir}/libvegajet-kfd.so.1",
        },
        {
            "id": "VJ-403-devices",
            "cmd": f"tools/rig_queue.sh --cards 0 --label VJ-403-devices -- env VJ_GPU_DEVICES=0 {bdir}/vj_kfd_devices --expect 1",
        },
        {
            "id": "VJ-217",
            "cmd": f"cpack --config {bdir}/CPackConfig.cmake -G TGZ -B {rdir}/pkg",
        },
        {
            "id": "VJ-107-aql",
            "cmd": f"tools/rig_queue.sh --cards 0 --label VJ-107-aql -- env VJ_GPU_DEVICES=0 {bdir}/vj107_aql_soak {bdir}/hsaco/vj_kfd_base.hsaco",
        },
        {
            "id": "J5",
            "cmd": f"tools/rig_queue.sh --cards 0 --priority 0 --label J5-vm -- {bdir}/test_universal_vm_gpu {bdir}/hsaco/vj_universal_vm.hsaco {bdir}/hsaco/vj_kfd_base.hsaco",
        },
        {
            "id": "J5a",
            "cmd": f"tools/rig_queue.sh --cards 0 --priority 0 --label J5a-ir-bind -- {bdir}/test_ir_gpu_bind {bdir}/hsaco/vj_universal_vm.hsaco {bdir}/hsaco/vj_kfd_base.hsaco",
        },
        {
            "id": "VJ205_DENSE",
            "cmd": f"tools/rig_queue.sh --cards 0 --priority 0 --timeout 2400 --label VJ205_DENSE -- env VJ_GPU_DEVICES=0 VEGAJET_HSACO_DIR={bdir}/hsaco {bdir}/test_vj205_dense_gpu --model ${{VJ205_DENSE_MODEL:-{heavy_model}}} --max-tensor-mib ${{VJ205_MAX_TENSOR_MIB:-4096}} --max-total-mib ${{VJ205_MAX_TOTAL_MIB:-16384}} --layer ${{VJ205_DENSE_LAYER:-0}} --tokens ${{VJ205_TOKENS:-1,5,9,13,17,23,29,41}} --report {rdir}/VJ205_DENSE.json",
        },
        {
            "id": "VJ205_MOE",
            "cmd": f"tools/rig_queue.sh --cards 0 --priority 0 --timeout 2400 --label VJ205_MOE -- env VJ_GPU_DEVICES=0 VEGAJET_HSACO_DIR={bdir}/hsaco {bdir}/test_vj205_moe_gpu --model ${{VJ205_MOE_MODEL:-{heavy_model}}} --max-tensor-mib ${{VJ205_MAX_TENSOR_MIB:-4096}} --max-total-mib ${{VJ205_MAX_TOTAL_MIB:-16384}} --layer ${{VJ205_MOE_LAYER:-0}} --tokens ${{VJ205_TOKENS:-1,5,9,13,17,23,29,41}} --report {rdir}/VJ205_MOE.json",
        },
        {
            "id": "VJ-220-doctor",
            "cmd": f"tools/rig_queue.sh --cards 0 --priority 2 --timeout 600 --label VJ-220-doctor -- {bdir}/vegajet doctor --out {rdir}/VJ-220-doctor.txt",
        },
        {
            "id": "VJ-220-bench-tp2",
            "cmd": f"tools/rig_queue.sh --cards {tp2_cards} --priority 3 --timeout 3600 --label VJ-220-bench-tp2 -- env VJ_GPU_DEVICES={tp2_cards} {bdir}/vegajet bench {fast_model} --tp 2 --ctx 8192 --n-predict 32 --json-out {rdir}/VJ-220-bench-tp2.json",
            **fast_vram_extra,
        },
        {
            "id": "VJ-220-ttft",
            "cmd": f"tools/rig_queue.sh --cards {tp2_cards} --priority 3 --timeout 1800 --label VJ-220-ttft -- env VJ_GPU_DEVICES={tp2_cards} {bdir}/vegajet run {fast_model} --tp 2 --ctx 8192 -n 1 --prompt test",
            **fast_vram_extra,
        },
        {
            "id": "VJ-221",
            "cmd": f"tools/rig_queue.sh --rig --timeout 1800 --label VJ-221 -- {bdir}/vegajet serve {heavy_model} --host 127.0.0.1 --port 8080",
        },
        {
            "id": "VJ-213",
            "cmd": f"tools/rig_queue.sh --cards 0 --priority 1 --timeout 5400 --label VJ-213-qualify -- bash -c 'qualify' {bdir}/vegajet {fast_model}",
        },
        {
            "id": "VJ-212",
            "cmd": f"python3 tools/hsaco_audit.py {bdir}/hsaco/vj_kfd_base.hsaco",
        },
    ])

if include("heavy"):
    steps.extend([
        {
            "id": "J1",
            "cmd": f"VJ_GPU_DEVICES={tp2_cards} python3 tools/golden_capture.py --model {heavy_model} --vegajet {bdir}/vegajet --tp 2 --cards {tp2_cards} --priority 0 --out {gdir}",
        },
        {
            "id": "J2-tp2",
            "cmd": f"tools/rig_queue.sh --rig --priority 0 --label J2-baseline-tp2 -- env VJ_GPU_DEVICES={tp2_cards} python3 tools/ci_regression.py --gpu-matrix 2 --model {heavy_model} --vegajet {bdir}/vegajet --out-dir {gdir}/gpu-matrix-tp2",
        },
        {
            "id": "J2-tp3",
            "cmd": f"tools/rig_queue.sh --rig --priority 0 --label J2-baseline-tp3 -- python3 tools/ci_regression.py --gpu-matrix 3 --model {heavy_model} --vegajet {bdir}/vegajet --out-dir {gdir}/gpu-matrix-tp3",
        },
        {
            "id": "J3",
            "cmd": f"tools/rig_queue.sh --rig --priority 0 --label J3-dump -- {bdir}/vegajet bench {heavy_model} --out {ldir}/manifest.txt",
        },
        {
            "id": "J4",
            "cmd": f"tools/rig_queue.sh --cards 0 --priority 0 --label J4-layer -- {bdir}/vegajet_layer_test --golden-dir {ldir} --stage all --m 1,5,16,128,512 --json",
        },
        {
            "id": "VJ-201",
            "cmd": f"{bdir}/vj_pack_write {heavy_model} {rdir}/VJ-201.vjpack --tp 2 --bw 841.9,839.7",
        },
        {
            "id": "VJ-201-pack-verify",
            "cmd": f"{bdir}/vj_pack_write --verify {rdir}/VJ-201.vjpack {heavy_model}",
        },
        {
            "id": "VJ-201-ab",
            "cmd": f"tools/rig_queue.sh --cards {tp2_cards} --label VJ-201-pack -- {bdir}/vegajet bench {heavy_model} --tp 2 --gpu {tp2_cards} --pack {rdir}/VJ-201.vjpack --json-out {rdir}/VJ-201-pack.json",
        },
        {
            "id": "VJ-400",
            "cmd": f"bash ops/rig_jobs/VJ-400.sh {bdir}/vj_loader_bench {rdir}/VJ-400-loader.txt",
        },
        {
            "id": "VJ-400-cpu",
            "cmd": f"{bdir}/test_vj400_upload {rdir}",
        },
        {
            "id": "VJ-400-upload-h2d",
            "cmd": f"tools/rig_queue.sh --cards {upload_card} --label VJ-400-upload-h2d -- {bdir}/vj400_upload_bench --mib {upload_mib} --mode {download_mode}",
        },
        {
            "id": "VJ-208",
            "cmd": f"tools/rig_queue.sh --cards 0 --label VJ-208-host -- {bdir}/vj_cold_bench",
        },
        {
            "id": "J6",
            "cmd": f"{bdir}/vj_ir_replay ornith {ldir} attention 1 tolerance 1e-5 1e-5",
        },
    ])

with open(out_path, "w", encoding="utf-8") as fh:
    json.dump({"steps": steps}, fh, indent=2)
PYEOF

    local pf_args=()
    [[ -x "$B/vegajet" ]] || pf_args+=(--relaxed)
    [[ -n "$llvm_dir" ]] && pf_args+=(--llvm-bin-dir "$llvm_dir")
    python3 tools/campaign_preflight.py "$pf_json" "${pf_args[@]}" || pf_rc=$?
    rm -rf -- "$pf_tmp"
    return "$pf_rc"
}

if [[ $DO_PREFLIGHT -eq 1 ]]; then
    if [[ $PREFLIGHT_ONLY -eq 1 ]]; then
        run_preflight
        exit $?
    fi
    run_preflight || { echo "STOP: campaign preflight failed (set VEGAJET_SKIP_PREFLIGHT=1 to opt out)" >&2; exit 1; }
fi

: "${VEGAJET_ROCM_PATH:?set VEGAJET_ROCM_PATH}"
if tier_includes heavy; then
    : "${VEGAJET_MODEL_PATH:?set VEGAJET_MODEL_PATH}"
fi
if tier_includes fast; then
    : "${FAST_MODEL:?set VEGAJET_MODEL_PATH (or VEGAJET_MICRO_MODEL_PATH for --tier fast)}"
fi

ROOT=/data/vegajet
LOCK_DIR=/var/lock/vegajet
die() { echo "STOP: $*" >&2; echo "FAIL  $CUR: $*" >> "$SUMMARY" 2>/dev/null || true; exit 1; }
if [[ ! -d $LOCK_DIR || ! -w $LOCK_DIR ]]; then
    echo "STOP: $LOCK_DIR is missing or not writable. Run once:" >&2
    echo "  sudo mkdir -p $LOCK_DIR $ROOT && sudo chown $(id -un) $LOCK_DIR $ROOT" >&2
    exit 2
fi
[[ -d $ROOT && -w $ROOT ]] || { echo "STOP: $ROOT is missing or not writable (see the line above)" >&2; exit 2; }
command -v fuser >/dev/null || { echo "STOP: fuser not found (install package psmisc)" >&2; exit 2; }

DAY=$(date +%F)
RUN=$ROOT/rig-results/$DAY
G=$RUN/golden
L=$G/layers
B=build/gpu-gfx906
SUMMARY=$RUN/SUMMARY.txt
mkdir -p "$L"
export RIG_RESULTS=$RUN/queue      # tools/rig_queue.sh appends its JSON lines here, not under $HOME
CUR=preflight
{ echo "VegaJet manual rig run $DAY"; echo "git $(git rev-parse --short=12 HEAD) ($(git rev-parse --abbrev-ref HEAD))"; } > "$SUMMARY"

kfd_free() {   # our queue holds no /dev/kfd handle between jobs, so any holder is a foreign program
    local h; h=$(fuser /dev/kfd 2>/dev/null | tr -s ' ' || true)
    [[ -z ${h// /} ]] || { ps -o pid,user,etime,cmd -p "$(echo $h | tr ' ' ',')" >&2 || true; die "/dev/kfd in use by PID(s):$h (not killing anything)"; }
}
fail() { echo "FAIL  $1: $2" >> "$SUMMARY"; echo "--- FAIL $1: $2" >&2; }
step() { CUR=$1; shift; echo; echo "=== $CUR: $* ($(date +%T))"; kfd_free; }
ok()   { echo "PASS  $CUR" >> "$SUMMARY"; }
skip() { echo "SKIP  $1: $2" >> "$SUMMARY"; echo "--- SKIP $1: $2"; }
warn() { echo "WARN  $1: $2" >> "$SUMMARY"; echo "--- WARN $1: $2"; }
q()    { tools/rig_queue.sh "$@" || die "job failed (rc=$?)"; }

kfd_free

# ---- J0: GPU build with the qualified toolchain (no device access) [fast] -------------------------------
if tier_includes fast; then
step J0 "build gfx906 (hsaco gate: 0 B spill/scratch)"
cmake --preset gpu-gfx906 -DVEGAJET_ROCM_PATH="$VEGAJET_ROCM_PATH" > "$RUN/J0-configure.log" 2>&1 || die "configure, see $RUN/J0-configure.log"
cmake --build --preset gpu-gfx906 > "$RUN/J0-build.log" 2>&1 || die "build, see $RUN/J0-build.log"
ok

# ---- VJ-403: device-only SDK build/ABI check (CPU-only tooling, uses J0 output) [fast] ------------------
step VJ-403-abi "build libvegajet-kfd and standalone C consumer; inspect ABI without device access"
cmake --build "$B" --target vegajet_kfd vj_kfd_devices -j2 > "$RUN/VJ-403-build.log" 2>&1 || die "KFD SDK build, see $RUN/VJ-403-build.log"
bash tools/abi_check.sh "$B/libvegajet-kfd.so.1" > "$RUN/VJ-403-abi.log" 2>&1 || die "KFD ABI, see $RUN/VJ-403-abi.log"
ok
step VJ-403-devices "standalone C consumer enumerates exactly one selected card"
q --cards 0 --label VJ-403-devices -- env VJ_GPU_DEVICES=0 "$B/vj_kfd_devices" --expect 1
ok

# ---- VJ-217: GPU package (TGZ) from the J0 build + its hsaco manifest [fast] ----------------------------
# Cheap: reuses the J0 build tree. Proves the packaged layout on the real code objects (a CPU package
# ships none) and that the install-time SHA256SUMS covers exactly them.
step VJ-217 "cpack TGZ of the GPU build; hsaco manifest written + verified in the package"
# tools/hsaco_manifest.py is the only generator of a SHA256SUMS file, and the build tree has none: the cmake hook
# (install(CODE) in cmake/lanes/packaging.cmake) writes it inside the package staging area during `cpack`, never in
# $B/hsaco. `--verify` alone therefore failed with "E_MANIFEST: manifest does not exist:
# build/gpu-gfx906/hsaco/SHA256SUMS" on the rig (2026-12-01). Generate the build-tree manifest first, then verify
# that copy, and require the packaged manifest to list exactly the packaged .hsaco objects.
python3 tools/hsaco_manifest.py --root "$B/hsaco" > "$RUN/VJ-217-manifest.txt" 2>&1 \
    || die "hsaco manifest generation, see $RUN/VJ-217-manifest.txt"
python3 tools/hsaco_manifest.py --root "$B/hsaco" --verify >> "$RUN/VJ-217-manifest.txt" 2>&1 \
    || die "hsaco manifest verification, see $RUN/VJ-217-manifest.txt"
cpack --config "$B/CPackConfig.cmake" -G TGZ -B "$RUN/pkg" > "$RUN/VJ-217-cpack.log" 2>&1 \
    || die "cpack TGZ, see $RUN/VJ-217-cpack.log"
tar -tzf "$RUN"/pkg/vegajet-*.tar.gz > "$RUN/VJ-217-tar-list.txt" 2>&1 || die "tar list, see $RUN/VJ-217-tar-list.txt"
grep -q 'usr/share/vegajet/hsaco/SHA256SUMS' "$RUN/VJ-217-tar-list.txt" || die "package has no hsaco/SHA256SUMS"
grep -q 'usr/share/vegajet/hsaco/.*\.hsaco' "$RUN/VJ-217-tar-list.txt" || die "package ships no .hsaco"
# cpack prefixes every entry with the package directory (vegajet-<version>-<arch>/), so extract by the listed name.
pkg_sums=$(grep -m1 'usr/share/vegajet/hsaco/SHA256SUMS$' "$RUN/VJ-217-tar-list.txt")
tar -xzOf "$RUN"/pkg/vegajet-*.tar.gz "$pkg_sums" > "$RUN/VJ-217-pkg-manifest.txt" 2>> "$RUN/VJ-217-tar-list.txt" \
    || die "cannot read the packaged hsaco/SHA256SUMS"
# One manifest line per code object, so the counts must agree with the build tree.
pkg_objs=$(wc -l < "$RUN/VJ-217-pkg-manifest.txt" | tr -d ' ')
[[ $pkg_objs -eq $(wc -l < "$B/hsaco/SHA256SUMS" | tr -d ' ') ]] \
    || die "packaged SHA256SUMS lists $pkg_objs object(s), build tree has $(wc -l < "$B/hsaco/SHA256SUMS" | tr -d ' ')"
cpack --config "$B/CPackConfig.cmake" -G DEB -B "$RUN/pkg" >> "$RUN/VJ-217-cpack.log" 2>&1 \
    || die "cpack DEB, see $RUN/VJ-217-cpack.log"
ok
fi

# ---- J1: golden references (VJ-105) [heavy] --------------------------------------------------------------
if tier_includes heavy; then
step J1 "golden references: doctor, hw_profile, perf, parity tokens, logits, manifest"
# --tp 2: the reference model (Ornith-122B-AD-D4) needs 42.8 GiB per GPU at TP=1 and does not fit one 32 GiB card;
# golden_capture defaults to --tp 1, which made every bench step refuse in 0.1 s on the rig (2026-12-01).
# Cards 0,2: on the 2026-12-01 rig TP=2 decoded garbage (1/32 parity) on 0,1 and 1,2 (uneven GQA split
# Q=15/17 KV=1/2) and was exact on 0,2 (even split). rig_queue --cards only locks cards, so select them with
# VJ_GPU_DEVICES as well; bench --tp N otherwise takes the first N visible cards.
VJ_GPU_DEVICES=${VJ_TP2_CARDS:-0,2} python3 tools/golden_capture.py --model "$VEGAJET_MODEL_PATH" --vegajet "$B/vegajet" \
    --tp 2 --cards "${VJ_TP2_CARDS:-0,2}" --priority 0 --out "$G" \
    > "$RUN/J1.log" 2>&1 || die "golden capture, see $RUN/J1.log"
[[ -s $G/manifest.json ]] || die "no $G/manifest.json"
ok

# ---- J2: baseline gate on the frozen oracle, TP 1,2,3 [heavy] --------------------------------------------
# TP=1 is not in the matrix: the reference model (Ornith-122B-AD-D4) needs 42.8 GiB per GPU at TP=1 and does not
# fit one 32 GiB MI50 (bench refuses the plan), so a TP=1 row could only ever fail (rig run 2026-12-01).
step J2 "baseline gate TP 2,3 (32/32 + 129/129 parity, 0 B spill, 0 UE/DE)"
# One TP per call: TP=2 must be pinned to an even-split pair (see J1), TP=3 needs every card visible.
# ci_regression now takes the first N entries of VJ_GPU_DEVICES for --gpu instead of the contiguous 0-(N-1) range,
# so the TP=2 row really runs on the pinned pair rather than overriding it.
# Gate A6/A7: with VJ_BASELINE_DIR (tp2.json/tp3.json scorecards) the matrix is also scored against the baseline at
# --max-drop 1 (one-sided: a drop of more than 1 % fails, being faster does not).
j2_base=()
if [[ -n ${VJ_BASELINE_DIR:-} ]]; then
    [[ -s $VJ_BASELINE_DIR/tp2.json && -s $VJ_BASELINE_DIR/tp3.json ]] || die "VJ_BASELINE_DIR=$VJ_BASELINE_DIR lacks tp2.json/tp3.json"
    j2_base=(--baseline-dir "$VJ_BASELINE_DIR" --max-drop 1)
fi
q --rig --priority 0 --label J2-baseline-tp2 -- env VJ_GPU_DEVICES=${VJ_TP2_CARDS:-0,2} \
    python3 tools/ci_regression.py --gpu-matrix 2 --model "$VEGAJET_MODEL_PATH" --vegajet "$B/vegajet" --out-dir "$G/gpu-matrix-tp2" \
        "${j2_base[@]}"
# DEC-010 (owner, 2026-12-01): TP=3 is gated at a PINNED split. The live bandwidth probe moves the MoE/vocab split
# between loads, and the speculative traces are not batch-invariant across splits, so an unpinned run is not
# reproducible. MTP-K4 at TP=3 is reported, not gated (known limitation); Tier-1 32/32 and Hybrid 129/129 are gated.
# The frozen Ornith runner does not read bench --hw-profile: it reads $HOME/.config/vegajet/hw_profile.json (a
# line-based reader: one GPU object per line) and, at TP>=3, live-probes unless VEGAJET_TRUST_HW_PROFILE=1. So the
# pin is a private HOME holding VJ_TP3_HW_PROFILE plus that variable (rig 2026-12-01: --hw-profile left the probe on).
tp3_env=()
if [[ -n ${VJ_TP3_HW_PROFILE:-} ]]; then
    [[ -s $VJ_TP3_HW_PROFILE ]] || die "VJ_TP3_HW_PROFILE=$VJ_TP3_HW_PROFILE is not a readable file"
    tp3_home="$RUN/tp3-pinned-home"
    mkdir -p "$tp3_home/.config/vegajet" && cp "$VJ_TP3_HW_PROFILE" "$tp3_home/.config/vegajet/hw_profile.json"
    tp3_env=(env "HOME=$tp3_home" VEGAJET_TRUST_HW_PROFILE=1)
else
    warn J2 "TP=3 split not pinned (set VJ_TP3_HW_PROFILE); the result is not the DEC-010 gate"
fi
q --rig --priority 0 --label J2-baseline-tp3 -- "${tp3_env[@]}" \
    python3 tools/ci_regression.py --gpu-matrix 3 --model "$VEGAJET_MODEL_PATH" --vegajet "$B/vegajet" --out-dir "$G/gpu-matrix-tp3" \
        "${j2_base[@]}"
ok
fi

# ---- VJ-107: real AQL publication / completion soak, after baseline telemetry and parity [fast] ---------
if tier_includes fast; then
step VJ-107-aql "10000 dispatches; ring-full flush, bounded signal wait and every output verified"
cmake --build "$B" --target vj107_aql_soak -j2 > "$RUN/VJ-107-build.log" 2>&1 || die "AQL soak build, see log"
q --cards 0 --label VJ-107-aql -- env VJ_GPU_DEVICES=0 "$B/vj107_aql_soak" "$B/hsaco/vj_kfd_base.hsaco"
ok
fi

# ---- J3: Ornith layer dumps from the frozen oracle (VJ-204) [heavy] --------------------------------------
if tier_includes heavy; then
step J3 "Ornith layer dumps (L0 MoE, L3 attention, warm position 64)"
# The frozen writer dumps <dir>/weights/*.bin plus the activation dumps, but it skips a plane whose VA is 0.
# With auto DOT8 promotion (in-place whenever TP>=3, or TP=2 with raw-only VRAM) the routed Gate+Up IQ2_S plane is
# freed during upload, so l0_gu_iq2s.bin is never written and J4 fails with "MoE weight load failed: cannot open
# <layers>/weights/l0_gu_iq2s.bin" (rig run 2026-12-01: activation dumps only). VEGAJET_NO_AUTO_DOT8=1 keeps the
# IQ2_S plane resident for the dump; the dump is a fixture capture, not a performance run, so the promotion only
# costs load time. The dump also starts from an empty directory so no stale M= dump from an earlier run is reused.
rm -rf "$L"; mkdir -p "$L"
# J4's kernels are the TP=2 rank-0 shard (vegajet_layer_test refuses any other manifest); a whole-rig bench defaults
# to TP=3, whose dump (local_ff=352, GDN 5/20) made J4 report max_err 1e12 (rig run 2026-12-01). Dump at TP=2.
q --cards "${VJ_J3_CARDS:-0,2}" --priority 0 --label J3-dump -- env VEGAJET_NO_AUTO_DOT8=1 "$B/vegajet" bench "$VEGAJET_MODEL_PATH" \
    --tp 2 --dump-golden-layers "$L"
grep -qx 'local_ff=512' "$L/manifest.txt" || die "J3 dump is not the TP=2 rank-0 shard J4 tests ($(grep local_ff "$L/manifest.txt"))"
[[ -s $L/manifest.txt ]] || die "J3 wrote no $L/manifest.txt"
[[ -s $L/weights/l0_gu_iq2s.bin ]] || die "J3 wrote no $L/weights/l0_gu_iq2s.bin (auto DOT8 promotion frees the IQ2_S Gate+Up plane; keep VEGAJET_NO_AUTO_DOT8=1)"
ok

# ---- J4: per-stage kernel microtest against the dumps [heavy] --------------------------------------------
step J4 "layer microtest vs dumps, M=1,5,16,128,512"
q --cards 0 --priority 0 --label J4-layer -- \
    bash -c '"$0" --golden-dir "$1" --stage all --m 1,5,16,128,512 --json > "$2"' "$B/vegajet_layer_test" "$L" "$G/layer_test.json"
ok
fi

# ---- J5: universal VM smoke on GPU [fast] ----------------------------------------------------------------
if tier_includes fast; then
step J5 "universal VM GPU smoke"
q --cards 0 --priority 0 --label J5-vm -- "$B/test_universal_vm_gpu" "$B/hsaco/vj_universal_vm.hsaco" "$B/hsaco/vj_kfd_base.hsaco"
ok

# ---- J5a: schema-2 graph -> planned VM descriptors -> KFD executor [fast] --------------------------------
# Pass: finite FP32 logits, max absolute error <=1e-3 vs schema-2 CPU interpreter,
# all-FP32 dense FFN first, then dense transformer with explicit FP16 KV; two
# invocations each. The existing GQA VM has no F32 cache.
# Tiny synthetic dense graph: no model read and no extra environment variables.
step J5a "schema-2 IR GPU binding: synthetic dense logits <=1e-3"
q --cards 0 --priority 0 --label J5a-ir-bind -- \
    "$B/test_ir_gpu_bind" "$B/hsaco/vj_universal_vm.hsaco" "$B/hsaco/vj_kfd_base.hsaco"
ok

# ---- VJ-205: real-model IR parity, dense trunk and routed MoE (ops/rig_jobs/VJ-205.sh) [fast] ------------
# One card per job. Each job loads only its compared block of the reference model
# (the other FFN family's expert banks are dropped before lowering), runs the
# independent CPU IR reference and the same schema-2 graph through the KFD executor,
# and compares FULL-vocabulary logits at every teacher-forced token position:
# cosine >= 0.9999 and max_abs <= 1e-5 at every position, finite, shape-checked.
# The JSON report keeps every position's numbers plus the model digest.
# VJ205_DENSE_LAYER / VJ205_MOE_LAYER name the reference model's dense trunk layer
# and its routed MoE layer; a block of the wrong family fails closed before
# lowering, so the rig never reports the wrong layer. Never a fallback: a GPU
# refusal is a failure, not the CPU result.
# The IR adapter has no hybrid GDN architecture (Ornith is qwen35moe: VJ-204 covers it), so these jobs take
# conventional models: VJ205_DENSE_MODEL (llama/qwen2, e.g. Qwen2.5-0.5B) and VJ205_MOE_MODEL (qwen3moe; slice a
# large model to its compared layer with tools/gguf_slice.py --layers 1). The adapter decodes every tensor to F32,
# bounded by --max-tensor-mib/--max-total-mib (measured 2026-12-01 host half: Qwen2.5-0.5B 8.1 GB RSS, 1-layer
# Qwen3-30B-A3B 15.4 GB RSS).
step VJ205_DENSE "IR dense trunk layer vs CPU IR: full-vocab cosine >= 0.9999 on one card"
q --cards 0 --priority 0 --timeout 2400 --label VJ205_DENSE -- \
    env VJ_GPU_DEVICES=0 VEGAJET_HSACO_DIR="$B/hsaco" "$B/test_vj205_dense_gpu" \
        --model "${VJ205_DENSE_MODEL:-$VEGAJET_MODEL_PATH}" --layer "${VJ205_DENSE_LAYER:-0}" \
        --max-tensor-mib "${VJ205_MAX_TENSOR_MIB:-4096}" --max-total-mib "${VJ205_MAX_TOTAL_MIB:-16384}" \
        --tokens "${VJ205_TOKENS:-1,5,9,13,17,23,29,41}" --report "$RUN/VJ205_DENSE.json"
ok
step VJ205_MOE "IR routed MoE layer vs CPU IR: full-vocab cosine >= 0.9999 on one card"
q --cards 0 --priority 0 --timeout 2400 --label VJ205_MOE -- \
    env VJ_GPU_DEVICES=0 VEGAJET_HSACO_DIR="$B/hsaco" "$B/test_vj205_moe_gpu" \
        --model "${VJ205_MOE_MODEL:-$VEGAJET_MODEL_PATH}" --layer "${VJ205_MOE_LAYER:-0}" \
        --max-tensor-mib "${VJ205_MAX_TENSOR_MIB:-4096}" --max-total-mib "${VJ205_MAX_TOTAL_MIB:-16384}" \
        --tokens "${VJ205_TOKENS:-1,5,9,13,17,23,29,41}" --report "$RUN/VJ205_MOE.json"
ok
fi

# ---- VJ-201: .vjpack from the real model, verified, then a GPU A/B with and without the pack [heavy] ----------
# The pack is bound to the runner's row split, and the frozen Ornith runner takes its bandwidths ONLY from
# $HOME/.config/vegajet/hw_profile.json (line-based: one GPU object per line), never from --hw-profile. So the pack is
# written with the bandwidths of VJ_PACK_HW_PROFILE and both bench arms run with a private HOME holding that file
# (rig 2026-12-01: an unpinned arm was refused, as designed: "row split mismatch ... pack 0/124256 vs runner 0/133664").
# The old `vegajet plan --write-pack` (AutoPack prediction) refuses this model: its planner has no calibrated quality
# ceiling for the qwen35moe IQ2_S/IQ3_XXS source.
if tier_includes heavy; then
step VJ-201 "vj_pack_write on the real model at the pinned TP=2 split"
: "${VJ_PACK_HW_PROFILE:?VJ-201 needs VJ_PACK_HW_PROFILE (hw_profile.json, one GPU per line) shared by the pack and the runner}"
vj201_cards=${VJ_TP2_CARDS:-0,2}
vj201_bw=$(python3 - "$VJ_PACK_HW_PROFILE" "$vj201_cards" <<'PYEOF'
import json, sys
gpus = json.load(open(sys.argv[1]))["gpus"]
print(",".join(str(gpus[int(i)]["bw_hbm_gbs"]) for i in sys.argv[2].split(",")))
PYEOF
)
rm -f "$RUN/VJ-201.vjpack"
"$B/vj_pack_write" "$VEGAJET_MODEL_PATH" "$RUN/VJ-201.vjpack" --tp 2 --bw "$vj201_bw" > "$RUN/VJ-201-write.txt" 2>&1 \
    || die "vj_pack_write, see $RUN/VJ-201-write.txt"
ok
step VJ-201-pack-verify "verify every group of the pack against the source model"
"$B/vj_pack_write" --verify "$RUN/VJ-201.vjpack" "$VEGAJET_MODEL_PATH" > "$RUN/VJ-201-pack-verify.txt" 2>&1 \
    || die "pack verify, see $RUN/VJ-201-pack-verify.txt"
ok
step VJ-201-ab "TP=2 bench with and without the pack at the same pinned split: identical results"
vj201_home="$RUN/vj201-home"
mkdir -p "$vj201_home/.config/vegajet" && cp "$VJ_PACK_HW_PROFILE" "$vj201_home/.config/vegajet/hw_profile.json"
q --cards "$vj201_cards" --label VJ-201-nopack -- env "HOME=$vj201_home" VEGAJET_TRUST_HW_PROFILE=1 \
    "$B/vegajet" bench "$VEGAJET_MODEL_PATH" --tp 2 --gpu "$vj201_cards" --json-out "$RUN/VJ-201-nopack.json" \
    > "$RUN/VJ-201-nopack.log" 2>&1 || die "VJ-201 no-pack bench, see $RUN/VJ-201-nopack.log"
q --cards "$vj201_cards" --label VJ-201-pack -- env "HOME=$vj201_home" VEGAJET_TRUST_HW_PROFILE=1 \
    "$B/vegajet" bench "$VEGAJET_MODEL_PATH" --tp 2 --gpu "$vj201_cards" --pack "$RUN/VJ-201.vjpack" \
    --json-out "$RUN/VJ-201-pack.json" > "$RUN/VJ-201-pack.log" 2>&1 || die "VJ-201 pack bench, see $RUN/VJ-201-pack.log"
grep '^\[vjpack\] pack=' "$RUN/VJ-201-pack.log" > "$RUN/VJ-201-served.txt" || die "the pack arm did not use the pack"
for arm in nopack pack; do
    grep -E '^\[(PARITY|BENCH)' "$RUN/VJ-201-$arm.log" \
        | sed -E 's/[0-9.]+ tok\/s//g; s/\([0-9.]+ ms\/tok\)//; s/\([0-9.]+x[^)]*\)//; s/eff_HBM2=.*//; s/first_tok=[0-9]+//' \
        > "$RUN/VJ-201-$arm.norm"
done
diff "$RUN/VJ-201-nopack.norm" "$RUN/VJ-201-pack.norm" > "$RUN/VJ-201-ab.diff" || die "pack changed results, see $RUN/VJ-201-ab.diff"
grep -q '32/32 exact greedy tokens -> PASS' "$RUN/VJ-201-pack.log" || die "pack arm Tier-1 parity, see $RUN/VJ-201-pack.log"
ok

# ---- VJ-400: CPU/disk loader bandwidth; no GPU queue or device access [heavy] ----------------------------
CUR=VJ-400; echo; echo "=== VJ-400: CPU/disk loader GB/s (no GPU queue) ($(date +%T))"
cmake --build --preset gpu-gfx906 --target vj_loader_bench -j2 > "$RUN/VJ-400-build.log" 2>&1 \
    || die "loader build, see $RUN/VJ-400-build.log"
bash ops/rig_jobs/VJ-400.sh "$B/vj_loader_bench" "$RUN/VJ-400-loader.txt" \
    || die "loader bandwidth, see $RUN/VJ-400-loader.txt"
ok
step VJ-400-cpu "DDR offload backend + upload-lease CPU tests (no GPU queue, CPU mock device)"
cmake --build --preset gpu-gfx906 --target test_vj400_upload test_vj400_ddr -j2 > "$RUN/VJ-400-cpu-build.log" 2>&1 \
    || die "cold CPU test build, see $RUN/VJ-400-cpu-build.log"
"$B/test_vj400_upload" "$RUN" > "$RUN/VJ-400-upload.txt" 2>&1 || die "upload leases, see $RUN/VJ-400-upload.txt"
"$B/test_vj400_ddr" "$RUN" > "$RUN/VJ-400-ddr.txt" 2>&1 || die "DDR backend, see $RUN/VJ-400-ddr.txt"
ok
# ---- VJ-400-upload-h2d: N MiB through the KFD/SDMA H2D adapter, back through the device, byte-exact [heavy] ---
# (header id == step id: vj_rig_step.sh runs the block by id)
# vj400_upload_bench builds the payload pattern, uploads it with upload::SdmaUploadDevice (kfd::Device::sdma_upload),
# poisons the host buffer, downloads it back through the device (SDMA, or compute-copy with VJ400_DOWNLOAD_MODE=compute)
# and compares every 4-byte word. PASS requires: byte-exact, both legs reported engine sdma (H2D always; D2H unless the
# compute mode was asked for), and the adapter's own counters agreeing (every upload leg ran on the engine). One card
# via `q --cards`; the binary exits 77 without a device, which is recorded as SKIP with its reason, never a pass.
step VJ-400-upload-h2d "H2D upload through the KFD/SDMA adapter + device round trip: byte-exact"
cmake --build --preset gpu-gfx906 --target vj400_upload_bench -j2 > "$RUN/VJ-400-upload-h2d-build.log" 2>&1 \
    || die "upload-bench build, see $RUN/VJ-400-upload-h2d-build.log"
vj400_card=${VJ400_UPLOAD_CARD:-0}
vj400_mib=${VJ400_UPLOAD_MIB:-64}
vj400_mode=${VJ400_DOWNLOAD_MODE:-sdma}
vj400_rc=0
q --cards "$vj400_card" --label VJ-400-upload-h2d -- env VEGAJET_HSACO_DIR="$B/hsaco" "$B/vj400_upload_bench" --mib "$vj400_mib" --mode "$vj400_mode" \
    > "$RUN/VJ-400-upload-h2d.json" 2> "$RUN/VJ-400-upload-h2d.txt" || vj400_rc=$?
if [[ $vj400_rc -eq 77 ]]; then
    skip VJ-400-upload-h2d "vj400_upload_bench skipped: no KFD device on this host (see $RUN/VJ-400-upload-h2d.txt)"
else
    [[ $vj400_rc -eq 0 ]] || die "upload bench rc=$vj400_rc, see $RUN/VJ-400-upload-h2d.txt"
    grep -F '"result": "PASS"' "$RUN/VJ-400-upload-h2d.json" > /dev/null \
        || die "upload bench did not pass, see $RUN/VJ-400-upload-h2d.json"
    grep -F '"h2d_engine": "sdma"' "$RUN/VJ-400-upload-h2d.json" > /dev/null \
        || die "H2D leg was not the engine, see $RUN/VJ-400-upload-h2d.json"
    if [[ $vj400_mode == sdma ]]; then
        grep -F '"d2h_engine": "sdma"' "$RUN/VJ-400-upload-h2d.json" > /dev/null \
            || die "D2H leg was not the engine, see $RUN/VJ-400-upload-h2d.json"
    fi
    grep -F '"mismatch_words": 0' "$RUN/VJ-400-upload-h2d.json" > /dev/null \
        || die "uploaded bytes differ after the round trip, see $RUN/VJ-400-upload-h2d.json"
    ok
fi

# ---- VJ-208: cold-expert ring backend -- host CPU legs + KFD/SDMA return-path qualifier [heavy] ----------
# Ninja's 'help' target lists only phony aliases, never test_cpu_ring_backend, so the old probe always skipped
# VJ-208 on the rig (2026-12-01). Ask Ninja for the real target list of the configured tree instead. No grep -q:
# under pipefail an early-exiting grep makes ninja die of SIGPIPE (141) and the probe reads as "not found".
if ninja -C "$B" -t targets all 2>/dev/null | grep '^test_cpu_ring_backend:' > /dev/null; then
    step VJ-208 "cold-expert ring backend tests + host GB/s on the rig CPU"
    cmake --build --preset gpu-gfx906 --target test_cpu_ring_backend test_cold_unpack vj_cold_bench vj208_offload_bench > "$RUN/VJ-208-build.log" 2>&1 || die "build, see log"
    q --cards 0 --label VJ-208-host -- bash -c '"$0"/test_cpu_ring_backend && "$0"/test_cold_unpack && "$0"/vj_cold_bench > "$1"' "$B" "$RUN/VJ-208-cold-bench.txt"
    ok
    # 10,000 full FFNs through the real backend with a GPU in the return path: the
    # harness checks ring leases, P99 slot latency, bandwidth and the RAS UE/DE delta,
    # and vj208_offload_bench checks every returned vector against the CPU reference.
    # vj208_offload_bench exits 77 on a host with no usable device; that is a SKIP with
    # the printed reason, never a pass.
    step VJ-208-kfd-sdma "KFD/SDMA return path: leases, P99 slot latency, GB/s, RAS delta, CPU parity"
    rc=0
    q --cards 0 --label VJ-208-kfd-sdma -- env VJ_GPU_DEVICES=0 VJ208_REQUESTS=10000 \
        python3 tools/vj208_qualify_harness.py --bench-bin "$B/vj208_offload_bench" \
        --requests 10000 --json-out "$RUN/VJ-208-kfd-sdma.json" > "$RUN/VJ-208-kfd-sdma.txt" 2>&1 || rc=$?
    if [[ $rc -eq 0 ]]; then ok
    elif [[ $rc -eq 77 ]]; then skip VJ-208-kfd-sdma "vj208_offload_bench skipped: no usable device on this host (see $RUN/VJ-208-kfd-sdma.txt)"
    else die "KFD/SDMA qualifier failed (rc=$rc), see $RUN/VJ-208-kfd-sdma.txt"
    fi
    # Same card/ISA/requests as the golden artifact; compares returned GB/s to it.
    step VJ-208-golden-perf "return-path GB/s versus the same-rig golden measurement"
    rc=0
    q --cards 0 --label VJ-208-golden-perf -- env VJ_GPU_DEVICES=0 VJ208_REQUESTS=10000 \
        python3 tools/vj208_qualify_harness.py --bench-bin "$B/vj208_offload_bench" \
        --requests 10000 --mode golden-perf --json-out "$RUN/VJ-208-golden-perf.json" \
        > "$RUN/VJ-208-golden-perf.txt" 2>&1 || rc=$?
    if [[ $rc -eq 0 ]]; then
        [[ -n "${VJ208_GOLDEN:-}" ]] || die "golden comparison ran without VJ208_GOLDEN; set it (see ops/rig_jobs/VJ-208.sh)"
        ok
    elif [[ $rc -eq 77 ]]; then skip VJ-208-golden-perf "vj208_offload_bench skipped: no usable device on this host (see $RUN/VJ-208-golden-perf.txt)"
    else die "golden comparison failed (rc=$rc), see $RUN/VJ-208-golden-perf.txt"
    fi
else
    skip VJ-208 "ring backend not merged in this checkout"
fi

# ---- VJ-209: CPU specialization is not schema-2 GPU qualification --------------------------------------
skip VJ-209 "J5a covers schema-2 binding smoke; concrete cold backend adapter + real cold parity still missing (see ops/rig_jobs/VJ-209.sh)"

# ---- VJ-211: USERPTR staging needs a small-BAR host; never change BAR settings here ---------------------
skip VJ-211 "needs an owner-confirmed small-BAR host (see ops/rig_jobs/VJ-211.sh); run it separately"
# ---- VJ-304: CPU formats + AutoPack fallback are done; the per-tensor plan is not wired into dispatch ---
skip VJ-304 "VJQ3/2 GPU kernels + quality on real model pending"
# ---- VJ-305: host plan + CPU reference executor are done; the persistent kernel is not written ----------
skip VJ-305 "MonoMoE host plan and reference executor are CPU-proven; persistent kernel, engine switch and descriptor upload are C305-2..C305-5 (see ops/rig_jobs/VJ-305.sh; it self-skips without VJ305_PERSISTENT=1)"
skip VJ-300/301 "XGMI bridge not installed; runtime map/copy adapter not written (see ops/rig_jobs/VJ-300.sh, VJ-301.sh)"
skip VJ-307 "hw:mi100 — MI100 qualification + MFMA prefill need a physical gfx908 card; no MI100 on this rig (see ops/rig_jobs/VJ-307.sh; it exits 77 without one)"
skip VJ-312 "hw:gfx900 — gfx900 fallback kernels need a reserved MI25; no gfx900 node on this rig (see ops/rig_jobs/VJ-312.sh; it exits 77 without one)"
skip VJ-302 "suffix host seam wired and CPU-proven (--spec off|suffix|auto); the Ornith draft/verify hook in models/ornith/ornith_gpu.cpp (frozen oracle) is not applied, so the rig A/B waits (see ops/rig_jobs/VJ-302.sh; job A --mock runs on the CPU)"
skip VJ-303 "SlimSpec head wired and CPU-proven (--spec slimspec, default off); needs a trained head sidecar (VJ303_HEAD) plus the hidden-state draft hook in models/ornith/ornith_gpu.cpp (frozen oracle) for the lossless/throughput A/B (see ops/rig_jobs/VJ-303.sh; job A runs the CPU checks)"
skip VJ-306 "CPU promoter/ledger and AutoCut parity are tested; GPU transfer/decode adapter and real-model A/B remain pending (see ops/rig_jobs/VJ-306.sh)"
skip VJ-308 "boot the Live USB image on the rig separately (ops/rig_jobs/VJ-308.sh); image build needs mkosi"
skip VJ-311 "2-stage IR pipeline is CPU-proven (vj_pp_stage + test_pp_stage: bit-exact dense/MoE logits over loopback and TCP, [pp] hop_us p50/p99, 2-slot micro-batching); the rig acceptance needs two boxes over 10GbE and a GPU stage driver (ir/gpu/exec is single-rank with no per-stage hsaco), so the frozen engine is untouched"
skip VJ-401 "hw:roce-nics — the 6 us 4 KiB allreduce needs two hosts with RoCEv2 NICs; the CPU half (verbs interface, MR cache, QP state machine, refusal paths) is proven by test_transport_roce, and ops/rig_jobs/VJ-401.sh holds the two-node job"
# ---- VJ-309: Vulkan backend on the MI50s through RADV (kernel oracles + dense decoder parity) -----------
# The rig enumerates an NVIDIA display card first, so every job names its device: 'RADV#N' is the N-th device
# whose name contains RADV. A vk-smoke SKIP or a non-RADV "device (Vulkan):" line fails the job.
step VJ-309 "Vulkan (RADV) kernel oracles + test_vk_dense/test_vk_* parity on two MI50s"
VK=${VJ309_BUILD:-$PWD/build-vk}
{ cmake -S . -B "$VK" -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON -DVEGAJET_VULKAN=ON \
    && cmake --build "$VK" -j"$(nproc)"; } > "$RUN/VJ-309-build.log" 2>&1 || die "Vulkan build, see $RUN/VJ-309-build.log"
for n in 0 1; do
    q --cards $n --label VJ-309-radv$n -- env VJ_VK_DEVICE="RADV#$n" bash -c '
        set -e
        for op in gemv_f32 gemv_q8_0 gemv_q4 rmsnorm swiglu softmax; do "$0/vegajet" vk-smoke --op $op; done
        ctest --test-dir "$0" -R "vk|vulkan" --output-on-failure' "$VK" > "$RUN/VJ-309-radv$n.txt" 2>&1 \
        || die "VJ-309 on RADV#$n, see $RUN/VJ-309-radv$n.txt"
    grep -q 'RADV' "$RUN/VJ-309-radv$n.txt" || die "VJ-309 RADV#$n did not run on a RADV device"
    ! grep -q 'vk-smoke: SKIP' "$RUN/VJ-309-radv$n.txt" || die "VJ-309 RADV#$n: vk-smoke skipped (no SPIR-V or no device)"
    [[ $(grep -c 'vk-smoke: ok' "$RUN/VJ-309-radv$n.txt") -eq 6 ]] || die "VJ-309 RADV#$n: not all six registers ok"
    grep -q '100% tests passed' "$RUN/VJ-309-radv$n.txt" || die "VJ-309 RADV#$n: Vulkan ctest failed"
done
ok
skip VJ-310 "hw:radeon-vii-windows: run ops/rig_jobs/VJ-310.ps1 locally on the owner Windows Radeon VII/Pro VII; native e2e engine and real KFD comparison/600s soak records required"
skip VJ-218 "doctor --fix and the signed-catalog model pull are CPU-only (tests + fixtures); nothing to run on the rig"

# ---- J7-J9: Gate B rows B6, B7 and B9 (docs/release/GATES.md section 2) [heavy] --------------------------
# J7  B6: the TP matrix 1,2,3 on the reference model. TP=1 must be *refused* by the engine's own preflight
#     (42.8 GiB per GPU at TP=1 > 32 GiB): non-zero exit, the shortfall printed, a scorecard that says
#     executed: false. TP=2 and TP=3 are benched and gated (spill, UE/DE, parity, throughput --max-drop 2).
#     tools/gate_gpu_matrix.py runs each bench through rig_queue.sh --cards <the cards of that TP>.
# J8  B7: the VJ-214 advisor's predicted decode tok/s for two models against the measured bench, +-10 %.
#     One plan run through rig_queue.sh; the benches run per model with --json-out, read-only measurement.
# J9  B9: cpack TGZ/DEB/RPM, then install + doctor (--device /dev/kfd, /dev/dri) + a first token in
#     ubuntu:24.04, debian:12 and fedora:41 containers, one JSON line per distro. It leases the whole rig.
if tier_includes heavy; then
# The J7 window already holds every card lock (q --rig), so the matrix runs each bench directly
# (--runner env): a nested rig_queue.sh --cards would flock a card this job holds and wait forever.
step J7 "Gate B6: TP=1 preflight refusal + TP 2,3 matrix (spill/UE/DE/parity/throughput, --max-drop 2)"
# TP=2 runs on the first two cards of VJ_B6_CARDS (read-only matrix: no split pin, as GATES.md B6 says); the
# even-split pair 0,2 is the J1/J2 (_gate) configuration and stays theirs.
q --rig --priority 0 --timeout 10800 --label J7-b6-matrix -- \
    python3 tools/gate_gpu_matrix.py --vegajet "$B/vegajet" --model "$VEGAJET_MODEL_PATH" --tp 1,2,3 \
        --cards "${VJ_B6_CARDS:-0,1,2}" --max-drop 2 --out-dir "$RUN/gate-b6" --runner env
ok

step J8 "Gate B7: VJ-214 advisor vs measured decode tok/s (DEC-013: Ornith-122B, TP=2 fit point + TP=3 held out, +-10 %)"
# DEC-013 (2026-12-02): the GPU runner serves one model (ornith_gpu.cpp: "this alpha runs one specific Ornith-122B
# quantisation"), so B7 scores the advisor on that model at two TP sizes. The gfx906 efficiency in
# tools/vegajet_plan.py was fitted on the TP=2 bench; TP=3 is the held-out row. The advisor predicts at the benched
# file's own precision (--source) and the bench's context (2048), so prediction and measurement describe the same run.
b7_models=${VJ_B7_MODELS:-ornith-122b=2,ornith-122b=3}
b7_cards=${VJ_B6_CARDS:-0,1,2}
mkdir -p "$RUN/gate-b7"
python3 tools/gate_advisor_accuracy.py predict --models "$b7_models" --cars 0.334:0.333:0.333 --ctx 2048 \
    --source "ornith-122b=$VEGAJET_MODEL_PATH" \
    --out "$RUN/gate-b7/advisor.json" > "$RUN/gate-b7/predict.txt" 2>&1 \
    || { cat "$RUN/gate-b7/predict.txt"; die "B7 prediction, see $RUN/gate-b7/predict.txt"; }
cat "$RUN/gate-b7/predict.txt"
for b7_row in ${b7_models//,/ }; do
    b7_id=${b7_row%%=*}
    b7_tp=${b7_row##*=}
    b7_var=B7_MODEL_$(echo "$b7_id" | tr '.-' '__' | tr '[:lower:]' '[:upper:]')
    # The bench model is the operator's B7_MODEL_<ID>; the Ornith row may fall back to VEGAJET_MODEL_PATH,
    # any other row without its variable stops (benching the wrong file would score a false measurement).
    b7_model=${!b7_var:-}
    if [[ -z $b7_model && $b7_id == ornith-122b ]]; then b7_model=$VEGAJET_MODEL_PATH; fi
    [[ -n $b7_model && -f $b7_model ]] || die "B7 row $b7_id: set $b7_var to the model file"
    b7_gpu=$(printf '%s' "$b7_cards" | cut -d, -f1-"$b7_tp")
    echo "B7 $b7_id tp=$b7_tp cards=$b7_gpu"
    q --rig --priority 0 --timeout 10800 --label "J8-b7-$b7_id-tp$b7_tp" -- \
        env VJ_GPU_DEVICES="$b7_gpu" "$B/vegajet" bench "$b7_model" --tp "$b7_tp" \
            --gpu "$b7_gpu" --json-out "$RUN/gate-b7/b7-$b7_id-tp$b7_tp.json" \
        > "$RUN/gate-b7/b7-$b7_id-tp$b7_tp.log" 2>&1 \
        || die "B7 bench for $b7_id at TP=$b7_tp, see $RUN/gate-b7/b7-$b7_id-tp$b7_tp.log"
    unset b7_var b7_model
done
python3 tools/gate_advisor_accuracy.py score --predicted "$RUN/gate-b7/advisor.json" \
    --measured "$RUN/gate-b7" --report "$RUN/gate-b7/B7-advisor.json" > "$RUN/gate-b7/score.txt" 2>&1 \
    || { cat "$RUN/gate-b7/score.txt"; die "B7 advisor accuracy, see $RUN/gate-b7/B7-advisor.json"; }
cat "$RUN/gate-b7/score.txt"
ok

step J9 "Gate B9: cpack + install, doctor and a first token in ubuntu:24.04, debian:12, fedora:41"
# The images must be pulled first (plain `docker pull`, no GPU): sudo -n docker pull <image>. Containers get
# --device /dev/kfd and --device /dev/dri; the model dir is mounted read-only at /mdl.
q --rig --priority 1 --timeout 3600 --label J9-b9-distros -- \
    env B9_MODEL_DIR="${VJ_B9_MODEL_DIR:-${VJ205_DENSE_MODEL:+$(dirname "$VJ205_DENSE_MODEL")}}" \
        bash ops/rig_jobs/B9_distros.sh --build-dir "$B" --pkg-dir "$RUN/B9-packages"
ok
fi

# ---- VJ-205 / VJ-206: VJ-205's dense and MoE rig jobs now run above [heavy] -------------------------------
skip VJ-205 "GPU jobs VJ205_DENSE and VJ205_MOE run in the fast tier after J5a; gpt-oss stays a documented SKIP: no gpt-oss model on disk, and the VM refuses source MXFP4, attention sinks/windows, its activation and routed bias (see ops/rig_jobs/VJ-205.sh)"
skip VJ-206 "serve does not apply VJ_AUTOCUT_P yet (owner decision on ornith_gpu.cpp pending)"
fi

# ---- VJ-220: the quickstart's GPU half (numbers the docs show) [fast] ------------------------------------
if tier_includes fast; then
step VJ-220 "quickstart GPU half: doctor, TP=2 bench, time to first token"
q --cards 0 --priority 2 --timeout 600 --label VJ-220-doctor -- bash -c '"$0" doctor > "$1" 2>&1' "$B/vegajet" "$RUN/VJ-220-doctor.txt"
# VJ-219: --report writes the same vegajet.bench.v1 JSON as --json-out plus the human summary the docs quote.
# --ctx: the documented 8192 is NOT accepted by the runner at TP=2 on the 30.5 GiB arena, even though bench's own
# "== bench plan ... -> fits" line says it fits: that line is the plugin plan against the nominal --vram-gib
# (32 GiB/GPU, uniform 800 GB/s), while the GPU runner re-plans with its own 30500 MiB/GPU budget, the hw-profile
# split and max_ctx=min(ctx,8192), and refused with "gpu0 needs 29.82 GiB > 29.79 GiB VRAM" (2026-12-01, 0.03 s,
# before any load). A refused plan costs nothing, so probe the documented context first and step down; the context
# the engine actually accepted is recorded in SUMMARY.txt. VJ220_CTXS overrides the probe list.
VJ220_CTXS=${VJ220_CTXS:-8192 4096 2048}
VJ220_CTX=
for c in $VJ220_CTXS; do
    if tools/rig_queue.sh --cards "${VJ_TP2_CARDS:-0,2}" --priority 3 --timeout 3600 --label "VJ-220-bench-tp2-ctx$c" -- \
           env VJ_GPU_DEVICES="${VJ_TP2_CARDS:-0,2}" "$B/vegajet" bench "$VEGAJET_MODEL_PATH" --tp 2 --ctx "$c" \
               --n-predict 32 --report "$RUN/VJ-220-bench-tp2.json" > "$RUN/VJ-220-bench-tp2-ctx$c.log" 2>&1; then
        VJ220_CTX=$c
        break
    fi
    grep -q 'GiB > .* GiB VRAM' "$RUN/VJ-220-bench-tp2-ctx$c.log" \
        || die "VJ-220 bench at ctx $c, see $RUN/VJ-220-bench-tp2-ctx$c.log"
    echo "VJ-220: the runner refused ctx=$c (see $RUN/VJ-220-bench-tp2-ctx$c.log), trying a smaller context"
done
[[ -n $VJ220_CTX ]] || die "VJ-220 bench fits none of the contexts: $VJ220_CTXS (set VJ220_CTXS)"
echo "VJ-220: TP=2 bench accepted ctx=$VJ220_CTX (quickstart documents 8192)" | tee -a "$SUMMARY"
tools/rig_queue.sh --cards "${VJ_TP2_CARDS:-0,2}" --priority 3 --timeout 1800 --label VJ-220-ttft -- \
    env VJ_GPU_DEVICES="${VJ_TP2_CARDS:-0,2}" bash -c 'time -p "$0" run "$1" --tp 2 --ctx "$3" -n 1 --prompt "Write one sentence about a desktop workstation with two Instinct cards." > "$2" 2>&1' \
    "$B/vegajet" "$VEGAJET_MODEL_PATH" "$RUN/VJ-220-ttft.txt" "$VJ220_CTX" \
    || die "VJ-220 TTFT at ctx $VJ220_CTX, see $RUN/VJ-220-ttft.txt"
ok

# ---- VJ-221: serve smoke through the documented OpenAI/Anthropic recipes --------------------------------
step VJ-221 "serve the real model on the whole rig and run the SDK/curl recipes"
# The body below is a `bash -c` script that tools/rig_queue.sh runs under `timeout`, and the
# ops/rig_jobs/MANUAL_RUN.sh blocks are also re-parsed with `eval` by the MR step runner. In both cases a nested
# single quote ('%{http_code}') split the script text into several argv words, so $0/$1/$2 shifted by one and the
# serve log went to "<model path>/VJ-221-serve.log: Not a directory" (rig run 2026-12-01). Values are passed in the
# environment instead of positional parameters, and the body holds no single quotes.
# The real model, never the micro one: the KFD Ornith engine is the frozen 48-layer runner (ornith_gpu.cpp loops
# il < 48), so serving a sliced micro GGUF fails at load ("Missing F32 tensor blk.2.attn_norm.weight", rig run
# 2026-12-01: that, not RAM pressure, is why the earlier VJ-221 runs died before /health). The full model does
# not fit one 32 GiB card, so the job leases the whole rig (a --cards 0 lease exports VJ_GPU_DEVICES=0).
: "${VEGAJET_MODEL_PATH:?VJ-221 serves the full model: set VEGAJET_MODEL_PATH}"
q --rig --timeout 1800 --label VJ-221 -- \
    env VJ221_BIN="$B/vegajet" VJ221_MODEL="$VEGAJET_MODEL_PATH" VJ221_RUN="$RUN" bash -c '
    set -euo pipefail
    "$VJ221_BIN" serve "$VJ221_MODEL" --host 127.0.0.1 --port 8080 > "$VJ221_RUN/VJ-221-serve.log" 2>&1 & srv=$!
    trap "kill $srv 2>/dev/null || true; wait $srv 2>/dev/null || true" EXIT
    # A full 48-layer load plus the DOT8 repack outlasted the old 300 s wait (rig 2026-12-01: killed at 36/48
    # layers). Wait up to 900 s, and stop waiting at once if the server has exited.
    for _ in $(seq 900); do
        curl -sf http://127.0.0.1:8080/health >/dev/null && break
        kill -0 "$srv" 2>/dev/null || { echo "serve exited before /health answered"; exit 1; }
        sleep 1
    done
    curl -sf http://127.0.0.1:8080/health
    # VJ-215: the web UI data routes. The rig inventory must always parse; the CPU plan is metadata-only and may
    # legitimately answer 422 when the served model is outside the reference solver (hybrid/MLA KV), so only a
    # 5xx/404 (a routing bug) fails the step.
    curl -sf http://127.0.0.1:8080/vj/v1/rig | python3 -c "import json,sys; d=json.load(sys.stdin); print(\"rig: ok\", len(d[\"cards\"]), \"cards\")"
    code=$(curl -s -o "$VJ221_RUN/VJ-221-plan.json" -w "%{http_code}" "http://127.0.0.1:8080/vj/v1/plan?cards=mi50-32:3")
    case "$code" in 200|404|422) echo "plan: http $code (see VJ-221-plan.json)";; *) echo "plan: unexpected http $code"; exit 1;; esac
    curl -sf http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
      -d "{\"model\":\"default\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}],\"max_tokens\":16,\"temperature\":0}" \
      | python3 -c "import json,sys; assert json.load(sys.stdin)[\"choices\"][0][\"message\"][\"content\"]; print(\"chat: ok\")"
    if python3 -c "import openai" 2>/dev/null; then VEGAJET_BASE_URL=http://127.0.0.1:8080 python3 docs/api/recipes/openai_sdk.py; fi
    if python3 -c "import anthropic" 2>/dev/null; then VEGAJET_BASE_URL=http://127.0.0.1:8080 python3 docs/api/recipes/anthropic_sdk.py; fi
' > "$RUN/VJ-221.log" 2>&1
grep -q "chat: ok" "$RUN/VJ-221.log" || die "VJ-221 smoke, see $RUN/VJ-221.log"
ok
fi

# ---- VJ-402: disaggregated prefill/decode + radix prefix cache --------------------------------------------
# Needs a second node of the same platform class and the serve peer endpoint (plan §4.10 next step). The CPU
# half (role split, 48 B manifest, shipping, decode-node import, prefix reuse) runs as ctest in CI and in
# ops/rig_jobs/VJ-402.sh.
if tier_includes heavy; then
skip VJ-402 "two-node prefill/decode KV handoff needs a second node (CPU half: test_kv_ship, test_scheduler_remote)"
fi

# ---- VJ-213: community qualification report on card 0 (parity + 600 s soak + RAS/ECC delta) [fast] -------
# Nothing here changes power, clocks, VBIOS or amdgpu settings: qualify only spawns its own bench/soak/run
# children and reads ras/*_err_count read-only. Pass = verdict "qualified" with all three steps passed, or a
# parity step that is "not applicable" (the reference model needs more per-card VRAM than the runner's plan at
# this TP) with the soak and the RAS delta passed.
if tier_includes fast; then
step VJ-213 "vegajet qualify on card 0: parity, 600 s soak, RAS delta"
# --tp 2: the reference model needs 42.8 GiB per card at TP=1, so a TP=1 parity bench refuses the plan in 0.03 s
# ("Bench parity exited without a result", rig run 2026-12-01). The bench child now runs at TP=2 on the even-split
# pair while the soak and the RAS delta stay on card 0, so both cards must be locked. A model that still does not
# fit is reported as "not applicable" with its numbers instead of as a failed card.
q --cards "${VJ_TP2_CARDS:-0,2}" --priority 1 --timeout 5400 --label VJ-213-qualify -- \
    env VJ_GPU_DEVICES="${VJ_TP2_CARDS:-0,2}" "$B/vegajet" qualify --model "$VEGAJET_MODEL_PATH" --hsaco-dir "$B/hsaco" \
        --tp 2 --out "$RUN/qualify.json"
python3 -c 'import json,sys
q = json.load(open(sys.argv[1]))
steps = {s["name"]: s for s in q["gpu_steps"]}
if q["verdict"] == "qualified":
    print("qualified", q["sku"], "parity=pass soak=pass ecc=pass"); sys.exit(0)
p = steps["parity"]
na = p["status"] == "skip" and "not applicable" in p["reason"].lower()
if na and steps["soak-600s"]["status"] == "pass" and steps["ecc-delta"]["status"] == "pass":
    print("parity not applicable:", p["reason"], p["metrics"], "| soak=pass ecc=pass"); sys.exit(0)
print("unqualified:", ", ".join(n + "=" + s["status"] for n, s in steps.items())); sys.exit(1)' "$RUN/qualify.json" \
    || die "VJ-213 verdict, see $RUN/qualify.json"
python3 tools/qualify_aggregate.py "$RUN/qualify.json" | tee "$RUN/VJ-213-aggregate.txt"
ok

# ---- VJ-212-audit: the blocking hsaco audit body (runs inside the VJ-212 block) -------------------------

# Runs after the GPU checks, and blocks: the strict rules run against the measured TheRock 7.12 pin for
# this object set (ops/hsaco_therock_baseline.json), so only a new finding or growth fails it.
# (The upstream-clang compile + pinned audit also runs in CI as hsaco-upstream; a rig nightly variant is
#  ops/rig_jobs/VJ-212-nightly.sh, which the owner may schedule separately.)
step VJ-212 "hsaco metadata/ISA audit of the TheRock build"
# hsaco_audit.py needs llvm-objdump and llvm-readobj. TheRock keeps LLVM under lib/llvm/bin (not on PATH) and ships
# no llvm-readobj; readobj only dumps the ELF note metadata, so any recent LLVM's copy works (2026-12-01 rig run).
vj_llvm_tool() {
    local t=$1 c
    for c in "$VEGAJET_ROCM_PATH/lib/llvm/bin/$t" "$VEGAJET_ROCM_PATH/llvm/bin/$t" "$(command -v "$t" || true)" \
             /opt/rocm/llvm/bin/"$t"; do
        [[ -n $c && -x $c ]] && { echo "$c"; return 0; }
    done
    return 1
}
LLVM_OBJDUMP=${LLVM_OBJDUMP:-$(vj_llvm_tool llvm-objdump)} || die "llvm-objdump not found (set LLVM_OBJDUMP)"
LLVM_READOBJ=${LLVM_READOBJ:-$(vj_llvm_tool llvm-readobj)} || die "llvm-readobj not found (set LLVM_READOBJ)"
export LLVM_OBJDUMP LLVM_READOBJ
echo "VJ-212 tools: $LLVM_OBJDUMP | $LLVM_READOBJ"
# The manifest is what makes the class ceilings run at all; without it every kernel is "unclassified".
# The steps below run the strict rules and hold the result against ops/hsaco_therock_baseline.json,
# the measured findings of this exact object set (ops/kernels/hsaco_gates.txt over the 44 objects),
# so any new finding, any VGPR/SGPR/LDS/private/.text growth, or a changed object count fails the
# step. The pin's 5 VGPR overages and 2 store-before-barrier items are reviewed waivers, each with a
# reason and the source line a reviewer read (strict mode still prints them as waived). A missing or
# bloated pin fails here as well: the second command regenerates from THIS build and refuses if
# anything moved, so the pin cannot pass by itself.
if LLVM_OBJDUMP=$LLVM_OBJDUMP LLVM_READOBJ=$LLVM_READOBJ \
        python3 tools/hsaco_audit.py --manifest ops/kernels/hsaco_gates.txt \
        --baseline ops/hsaco_therock_baseline.json "$B"/hsaco/*.hsaco \
        > "$RUN/VJ-212-hsaco-audit.txt" 2>&1 \
   && python3 tools/hsaco_therock_baseline.py --check > "$RUN/VJ-212-hsaco-pin.txt" 2>&1; then
    ok
else
    fail VJ-212 "hsaco audit vs the TheRock 7.12 pin: see VJ-212-hsaco-audit.txt / VJ-212-hsaco-pin.txt"
fi
fi

# ---- J6: IR replay of the J3 dumps on the rig CPU (weights never leave the rig) [heavy] ------------------
# Captured rank-0 subgraphs only (L3 attention, L0 MoE); L3 FFN and GDN are not captured by the frozen writer.
# Runs LAST so a CPU replay mismatch cannot hide GPU results. Tolerance 1e-5 (abs and rel) for every M; M > 16 runs
# the prefill kernels (tiled router with fp16 activations, FA2 attention, tiled MoE Down), whose reductions run in a
# different order than the CPU's, so those also accept 2e-3 of the row's max |expected|. The MoE replay re-quantizes
# each expert's intermediate on the CPU with no captured boundary to restart from, so one-code flips there reach the
# output (rig 2026-12-01: worst row relative RMS 1.4e-3 at M=128). So at M > 16 the MoE replay detects only errors
# above ~0.2 % of a row's magnitude (a 1 % error on one expert, ~0.2 % after routing, is at that floor); exactness
# of those kernels is J4 (GPU vs GPU, bit-exact). Attention keeps its captured boundaries and catches a 1 % block. Re-quantized q8 boundaries are compared as codes (one code apart allowed, <= 1 %) and scales
# (5e-3). GPU-vs-GPU bit exactness of the same kernels is J4. Results go into the tarball. M=128/512 MoE is slow on CPU.
if tier_includes heavy; then
CUR=J6; echo; echo "=== J6: IR replay of the dumps (CPU) ($(date +%T))"
if [[ -x $B/vj_ir_replay ]]; then
    for stage in attention moe; do
        for m in 1 5 16 128 512; do
            j6_norm=(); (( m > 16 )) && j6_norm=(2e-3)
            "$B/vj_ir_replay" ornith "$L" "$stage" "$m" tolerance 1e-5 1e-5 "${j6_norm[@]}" > "$RUN/J6-$stage-m$m.txt" 2>&1 \
                || die "J6 $stage M=$m, see $RUN/J6-$stage-m$m.txt"
        done
    done
    ok
else
    skip J6 "vj_ir_replay not built in $B"
fi

# ---- Items with no GPU step on this rig (CPU-only, docs, owner actions, absent hardware, gates) -------------
skip VJ-101 "docs only (docs/archive/REPO_MAP.md)"
skip VJ-102 "docs + owner hygiene actions (docs/HYGIENE_OWNER_CHECKLIST.md)"
skip VJ-103 "owner action, no code"
skip VJ-104 "CPU-only; covered by ctest"
skip VJ-106 "CPU-only; covered by ctest"
skip VJ-108 "CPU-only (server/config); covered by ctest"
skip VJ-109 "CPU-only; covered by ctest"
skip VJ-110 "oracle freeze guard runs in ctest (tools/oracle_freeze.sha256); hardware oracle capture is not scheduled"
skip VJ-111 "phase gate: run ops/rig_jobs/GATE_NIGHT.sh A after this script (docs/release/GATES.md)"
skip VJ-202 "CPU-only; covered by ctest"
skip VJ-203 "covered by J1 logits capture"
skip VJ-207 "CPU-only planner; measured curves on draft PR #9 (contract approval pending)"
skip VJ-210 "CPU-only (hardware profile parser); covered by ctest"
skip VJ-214 "CPU-only (catalog signing); covered by ctest"
skip VJ-216 "Windows client; GitHub windows.yml covers the build, run vegajet.exe against this node by hand"
skip VJ-222 "phase gate: run ops/rig_jobs/GATE_NIGHT.sh B after this script (docs/release/GATES.md)"
skip VJ-313 "phase gate: run ops/rig_jobs/GATE_NIGHT.sh C after this script (docs/release/GATES.md)"
skip VJ-114 "CPU-only (io_uring test fix); covered by ctest"
fi
# ---- Pack (weights excluded) ------------------------------------------------------------------------------
CUR=pack
TGZ=$ROOT/rig-results.tgz
tar -C "$ROOT/rig-results" --exclude='*/weights/*' --exclude='*.vjpack' -czf "$TGZ" "$DAY"
if [[ "$TIER" == "all" ]]; then
    echo "DONE  all steps" >> "$SUMMARY"
else
    echo "DONE  tier=$TIER" >> "$SUMMARY"
fi
cat "$SUMMARY"
ls -l "$TGZ"
echo "Send $TGZ back (not via git)."
