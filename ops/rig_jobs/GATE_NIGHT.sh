#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# ============================================================================================
# GATE_NIGHT.sh — the CPU half of one release gate, on any x86-64 box.
#
#   bash ops/rig_jobs/GATE_NIGHT.sh A|B|C|rc [--dry-run]
#
# A  = VJ-111, Phase A  -> v0.1.3      B = VJ-222, Phase B -> v0.2.0 "Plug & Play"
# C  = VJ-313, Phase C  -> v0.3.0      rc = VJ-404, v1.0-rc
#
# Prints PASS/FAIL/SKIP for every CPU row of docs/release/GATES.md, then a reminder list of the
# rows that need the rig or the owner. Exit: 0 all CPU rows pass · 1 any row failed ·
# 3 nothing failed but something was skipped (the gate is NOT closed) · 2 usage/precondition.
#
# Never creates a tag, never pushes, never opens a device, writes only under GATE_OUT.
# Env: GATE_JOBS (2) · GATE_BUILD (build-gate) · GATE_OUT (./build-gate-night) · GATE_HTTP_PORT
# ============================================================================================
set -uo pipefail

usage() {
    local rc=${1:-2}
    cat <<'EOF'
GATE_NIGHT.sh — the CPU half of one release gate, on any x86-64 box.

  bash ops/rig_jobs/GATE_NIGHT.sh A|B|C|rc [--dry-run]

  A  = VJ-111, Phase A  -> v0.1.3      B = VJ-222, Phase B -> v0.2.0 "Plug & Play"
  C  = VJ-313, Phase C  -> v0.3.0      rc = VJ-404, v1.0-rc

Prints PASS/FAIL/SKIP for every CPU row of docs/release/GATES.md, then the rows that need the
rig or the owner. Exit: 0 all CPU rows pass · 1 any row failed · 3 nothing failed but something
was skipped (the gate is NOT closed) · 2 usage/precondition.

Never creates a tag, never pushes, never opens a device, writes only under GATE_OUT.
Env: GATE_JOBS (2) · GATE_BUILD (build-gate) · GATE_OUT (./build-gate-night) ·
     GATE_CI_STAGES (opt,san,selftests,privacy) · GATE_HTTP_PORT (random free port).
EOF
    exit "$rc"
}

for arg in "$@"; do
    case $arg in
        -h|--help) usage 0 ;;
    esac
done
GATE=${1:-}
[[ -n $GATE ]] || usage
shift
[[ $GATE =~ ^(A|B|C|rc)$ ]] || { echo "GATE_NIGHT: unknown gate '$GATE' (A|B|C|rc)" >&2; exit 2; }

DRY=0
for arg in "$@"; do
    case $arg in
        --dry-run) DRY=1 ;;
        *) echo "GATE_NIGHT: unknown argument '$arg'" >&2; exit 2 ;;
    esac
done

# --- precondition: exactly the repository root -------------------------------------------------
ROOT=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "GATE_NIGHT: not a git checkout" >&2; exit 2; }
if [[ $(pwd -P) != "$(cd "$ROOT" && pwd -P)" ]]; then
    echo "GATE_NIGHT: run me from the repository root ($ROOT), not $(pwd -P)" >&2
    exit 2
fi
for need in CMakeLists.txt tools/privacy_audit.sh tools/ci_regression.py ops/rig_jobs/GATE_NIGHT.sh; do
    [[ -e $need ]] || { echo "GATE_NIGHT: missing $need — wrong directory?" >&2; exit 2; }
done

JOBS=${GATE_JOBS:-2}
BUILD=${GATE_BUILD:-build-gate}
OUT=${GATE_OUT:-build-gate-night}
CI_STAGES=${GATE_CI_STAGES:-opt,san,selftests,privacy}
[[ $JOBS =~ ^[1-9][0-9]*$ ]] || { echo "GATE_NIGHT: GATE_JOBS must be a positive integer" >&2; exit 2; }
mkdir -p "$OUT/$GATE"
LOG=$OUT/$GATE

NAMES=() RESULTS=() DETAILS=()
PASS=0 FAIL=0 SKIP=0

record() { NAMES+=("$1"); RESULTS+=("$2"); DETAILS+=("$3"); }

run_check() {  # name, command
    local name=$1 cmd=$2 log
    log=$LOG/$name.log
    if (( DRY )); then
        record "$name" DRY "$cmd"
        echo "DRY   $name: $cmd"
        return 0
    fi
    local start rc
    start=$(date +%s)
    echo "=== $name ($(date +%T))"
    bash -c "$cmd" >"$log" 2>&1
    rc=$?
    if (( rc == 0 )); then
        record "$name" PASS "$(( $(date +%s) - start ))s  $log"
        PASS=$((PASS + 1))
        echo "PASS  $name"
    else
        record "$name" FAIL "rc=$rc  $log"
        FAIL=$((FAIL + 1))
        echo "FAIL  $name (rc=$rc, see $log)"
        tail -n 5 "$log" | sed 's/^/      /'
    fi
}

skip_check() {  # name, reason (a CPU row that cannot run here — counts as an open gate)
    record "$1" SKIP "$2"
    SKIP=$((SKIP + 1))
    echo "SKIP  $1: $2"
}

note_row() {  # name, state (RIG|OWNER), reason — not run, never affects rc
    record "$1" "$2" "$3"
}

# --- CPU rows common to every gate --------------------------------------------------------------
run_check configure "cmake -S . -B '$BUILD' -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON"
run_check build "cmake --build '$BUILD' -j$JOBS"
run_check ctest "ctest --test-dir '$BUILD' --output-on-failure"
run_check privacy "bash tools/privacy_audit.sh"

# --- gate-specific CPU rows --------------------------------------------------------------------
case $GATE in
    A|B|C)
        run_check ci-cpu "python3 tools/ci_regression.py --cpu-only --jobs $JOBS --stages '$CI_STAGES' --report '$OUT/ci-report-$GATE.json'"
        run_check self-test "python3 tools/ci_regression.py --self-test"
        ;;
esac

case $GATE in
    B)
        run_check ui-static "python3 -m unittest tests.python.test_ui_static"
        run_check ui-ctest "ctest --test-dir '$BUILD' -R '^test_ui_static\$' --output-on-failure"
        run_check packaging "ctest --test-dir '$BUILD' -R '^test_packaging_' --output-on-failure"
        if [[ -f $BUILD/CPackConfig.cmake ]]; then
            # B4b needs all three generators. A box without rpmbuild/dpkg-deb builds what it can (TGZ, DEB) and the
            # row is SKIP with the missing tool named - the gate stays open, it is never reported as passed.
            missing=()
            command -v dpkg-deb > /dev/null || missing+=(dpkg-deb)
            command -v rpmbuild > /dev/null || missing+=(rpmbuild)
            if (( ${#missing[@]} == 0 )); then
                run_check cpack "cpack --config '$BUILD/CPackConfig.cmake' -B '$OUT/packages-$GATE'"
            else
                gens="TGZ"; command -v dpkg-deb > /dev/null && gens="TGZ;DEB"
                run_check cpack-partial "cpack --config '$BUILD/CPackConfig.cmake' -G '$gens' -B '$OUT/packages-$GATE'"
                skip_check cpack "${missing[*]} not installed here: built $gens only; B4b needs TGZ+DEB+RPM"
            fi
        else
            skip_check cpack "no CPackConfig.cmake in $BUILD (packaging not configured here)"
        fi
        port=${GATE_HTTP_PORT:-}
        if [[ -z $port ]]; then
            port=$(python3 -c 'import socket
s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')
        fi
        run_check api-mock "set -euo pipefail
'$BUILD/vegajet' serve --mock --port '$port' >'$LOG/api-mock-serve.log' 2>&1 &
pid=\$!
trap 'kill \$pid 2>/dev/null || true; wait \$pid 2>/dev/null || true' EXIT
for _ in \$(seq 120); do curl -fsS 'http://127.0.0.1:$port/health' >/dev/null 2>&1 && break; sleep 0.5; done
curl -fsS 'http://127.0.0.1:$port/health' | grep -q 'ok'
curl -fsS 'http://127.0.0.1:$port/v1/models' | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d[\"data\"]'
curl -fsS 'http://127.0.0.1:$port/' | grep -qi '<html'
curl -fsS -N 'http://127.0.0.1:$port/v1/chat/completions' -H 'Content-Type: application/json' \\
  -d '{\"model\":\"mock\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}' \\
  | grep -q 'data: \\[DONE\\]'"
        ;;
    C)
        run_check doctor "'$BUILD/vegajet' doctor --report '$OUT/doctor-$GATE.json'"
        ;;
    rc)
        run_check abi "ctest --test-dir '$BUILD' -R '^test_kfd_abi_(gate|symbols)\$' --output-on-failure"
        if [[ -f $BUILD/libvegajet-kfd.so.1 ]]; then
            run_check abi-nm "bash tools/abi_check.sh '$BUILD/libvegajet-kfd.so.1'"
        else
            skip_check abi-nm "libvegajet-kfd.so.1 not built by this configuration"
        fi
        ;;
esac

# --- rows this script does not cover (from docs/release/GATES.md) -------------------------------
case $GATE in
    A)
        note_row golden-capture RIG "MANUAL_RUN J1 (VJ-105 goldens)"
        note_row gpu-matrix RIG "MANUAL_RUN J2: TP 1,2,3, --max-drop 1, 129/129, 0 B spill"
        note_row ecc-power RIG "MANUAL_RUN J1/J2: 0 UE/DE, power/thermal inside limits"
        note_row prerequisite-evidence RIG "VJ-107 is code-complete (CPU): its 10k-dispatch soak + power-under-load run (MANUAL_RUN) is what A12 still needs"
        note_row tag INTEGRATOR "integrated tag after A5-A13 are green or downgraded in release/ALPHA_NOTES.md, gate-evidence/A verified"
        ;;
    B)
        note_row version-bump INTEGRATOR "release commit: project(VegaJet VERSION 0.2.0), CHANGELOG.md, release/docs/NOTES_v0.2.0.md"
        note_row ui-acceptance OWNER "ten scripted browser steps, LAN box"
        note_row gpu-matrix RIG "MANUAL_RUN J2: TP 1,2,3 + preflight, --max-drop 2"
        note_row advisor-accuracy RIG "VJ-214 report, two models within +-10%"
        note_row windows-client RIG "CI artifacts + one LAN run, exe SHA-256"
        note_row install-3-distros RIG "./vegajet setup on the three named distros"
        note_row tag INTEGRATOR "integrated tag after every row is green or named in the notes, gate-evidence/B verified"
        ;;
    C)
        note_row commit-gate RIG "tools/vj_commit_gate.sh needs the GPU build (TheRock 7.12)"
        note_row doctor-report RIG "doctor --report on the rig"
        note_row gpu-regression RIG "ci_regression.py --gpu-matrix 1,2,3 --vegajet build-gpu/vegajet --report results/regression.json"
        note_row perf-1pct RIG "fast_bench.sh --tp 3, no drop > 1% vs v0.2.0"
        note_row item-table OWNER "VJ-302..311 green or flagged with an issue id"
        note_row tag INTEGRATOR "integrated tag after the checklist is green"
        ;;
    rc)
        note_row gpu-build RIG "second build of the matrix needs the GPU toolchain"
        note_row parity RIG "129/129 bit-exact on the reference set"
        note_row perf RIG "scorecard vs v0.3.0, no drop > 1%"
        note_row zero-spill RIG "isa_audit.py report, 0 B private segment"
        note_row ecc RIG "0 UE / 0 DE across six RAS blocks"
        note_row capacity-disagg RIG "vj_capacity_bench, vj_disagg_bench 200 requests"
        note_row transport RIG "2-node AR matrix (ops/rig_jobs/VJ-401.sh)"
        note_row docs-sdk OWNER "scorecard-sourced README numbers, licensing decision (VJ-103)"
        note_row tag INTEGRATOR "integrated tag after RC1-RC13b, any red stops the sequence"
        ;;
esac

# --- table ---------------------------------------------------------------------------------------
echo
printf '%-6s %-24s %-6s %s\n' GATE CHECK RESULT DETAIL
printf '%-6s %-24s %-6s %s\n' ------ ------------------------ ------ ------------------------------
for i in "${!NAMES[@]}"; do
    printf '%-6s %-24s %-6s %s\n' "$GATE" "${NAMES[$i]}" "${RESULTS[$i]}" "${DETAILS[$i]}"
done

echo
echo "GATE $GATE CPU rows: $PASS pass, $FAIL fail, $SKIP skip (logs: $LOG)"
if (( DRY )); then
    echo "DRY RUN: nothing was executed; the table is a plan, not evidence."
    exit 0
fi
if (( FAIL > 0 )); then
    echo "GATE $GATE: FAIL — fix the red rows before anything else; no tag."
    exit 1
fi
if (( SKIP > 0 )); then
    echo "GATE $GATE: INCOMPLETE — CPU rows that could run are green, $SKIP skipped; the gate is not closed."
    exit 3
fi
echo "GATE $GATE: CPU half PASS. The rig/owner rows above are still required (docs/release/GATES.md)."
exit 0
