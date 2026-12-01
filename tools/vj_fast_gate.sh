#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Tier-1 fast inner-loop gate (<30 s) for rapid CPU iteration without Tier-3 CI/ASan overhead:
#   1) Incremental CPU build (auto-uses ccache/sccache and ninja if installed; nice -n 15, -j 4)
#   2) Oracle freeze checksum verification (tools/check_oracle_freeze.py)
#   3) Diff-only working-tree privacy scan (modified + untracked files only)
#   4) Fast ctest subset (respects --label-regex/-L or -R/--test-regex if supplied)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

BUILD_DIR="${VEGAJET_BUILD_CPU:-${ROOT_DIR}/build-cpu}"
JOBS="${VEGAJET_FAST_JOBS:-4}"
LABEL_REGEX=""
TEST_REGEX=""
SELF_TEST=0

usage() {
    cat <<'EOF'
Usage: tools/vj_fast_gate.sh [options]
Options:
  --help, -h                 Show this help message and exit
  --self-test                Validate gate prerequisites and diff-only privacy scanner
  --build-dir <dir>          CPU build directory (default: $VEGAJET_BUILD_CPU or build-cpu)
  --jobs <n>                 Parallel build/test jobs under nice -n 15 (default: 4)
  --label-regex, -L <regex>  Pass ctest label regex (-L)
  --test-regex, -R <regex>   Pass ctest test-name regex (-R)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h)
            usage
            exit 0
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        --build-dir)
            [[ $# -ge 2 ]] || { echo "vj_fast_gate: --build-dir requires an argument" >&2; exit 2; }
            BUILD_DIR="$2"
            shift 2
            ;;
        --jobs)
            [[ $# -ge 2 ]] || { echo "vj_fast_gate: --jobs requires an argument" >&2; exit 2; }
            JOBS="$2"
            shift 2
            ;;
        --label-regex|-L)
            [[ $# -ge 2 ]] || { echo "vj_fast_gate: $1 requires an argument" >&2; exit 2; }
            LABEL_REGEX="$2"
            shift 2
            ;;
        --test-regex|-R)
            [[ $# -ge 2 ]] || { echo "vj_fast_gate: $1 requires an argument" >&2; exit 2; }
            TEST_REGEX="$2"
            shift 2
            ;;
        *)
            echo "vj_fast_gate: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if ! [[ "${JOBS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "vj_fast_gate: --jobs must be a positive integer, got: ${JOBS}" >&2
    exit 2
fi

# Assemble privacy regex from fragments (matching tools/privacy_audit.sh) so this script
# does not self-match.
privacy_regex() {
    local p_home='/ho''me/'
    local p_mount='/mn''t/'
    local p_bdf='(^|[^[:xdigit:]])[[:xdigit:]]{4}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[0-7]([^[:xdigit:]]|$)'
    local p_models="(^|[^[:alnum:]_./-])/mod""els([/\"'[:space:]]|$)"
    local p_rom='\.r''om([^[:alnum:]]|$)'
    local p_gguf='\.gg''uf([^[:alnum:]]|$)'
    local p_copyleft='SPDX-License-Identifier:.*(LG''PL|(^|[^A])G''PL)-'
    printf '%s' "${p_home}|${p_mount}|${p_models}|${p_bdf}|${p_rom}|${p_gguf}|${p_copyleft}"
}

run_diff_privacy_scan() {
    local re fail=0 rc=0 path
    re="$(privacy_regex)"
    local -a changed_files=()
    mapfile -t changed_files < <(
        {
            git diff --name-only --diff-filter=ACMRTUXB
            git diff --cached --name-only --diff-filter=ACMRTUXB
            git ls-files --others --exclude-standard
        } | sort -u
    )

    if [[ ${#changed_files[@]} -eq 0 ]]; then
        echo "DIFF PRIVACY SCAN: clean (0 changed/untracked files)"
        return 0
    fi

    for path in "${changed_files[@]}"; do
        [[ -f "${path}" && ! -L "${path}" ]] || continue
        if LC_ALL=C grep -nIE -- "${re}" "${path}"; then
            echo "DIFF PRIVACY SCAN: LEAK in ${path}" >&2
            fail=1
        else
            rc=$?
            [[ ${rc} -eq 1 ]] || return "${rc}"
        fi
    done

    if [[ ${fail} -ne 0 ]]; then
        echo "DIFF PRIVACY SCAN: FAIL" >&2
        return 1
    fi
    echo "DIFF PRIVACY SCAN: PASS (${#changed_files[@]} file(s) scanned)"
    return 0
}

if [[ ${SELF_TEST} -eq 1 ]]; then
    [[ -f "${ROOT_DIR}/tools/check_oracle_freeze.py" ]] || { echo "missing tools/check_oracle_freeze.py" >&2; exit 1; }
    python3 "${ROOT_DIR}/tools/check_oracle_freeze.py" --root "${ROOT_DIR}" >/dev/null
    run_diff_privacy_scan >/dev/null
    echo '{"tool":"vj_fast_gate","status":"SELF_TEST_PASS"}'
    exit 0
fi

T0=$(date +%s)

echo "=== [1/4] INCREMENTAL CPU BUILD (jobs=${JOBS}, nice -n 15) ==="
if [[ ! -d "${BUILD_DIR}" ]]; then
    CMAKE_ARGS=(-B "${BUILD_DIR}" -DVEGAJET_CPU_ONLY=ON)
    if command -v ninja >/dev/null 2>&1; then
        CMAKE_ARGS+=(-G Ninja)
    fi
    LAUNCHER=""
    if command -v sccache >/dev/null 2>&1; then
        LAUNCHER="sccache"
    elif command -v ccache >/dev/null 2>&1; then
        LAUNCHER="ccache"
    fi
    if [[ -n "${LAUNCHER}" ]]; then
        CMAKE_ARGS+=(
            "-DCMAKE_C_COMPILER_LAUNCHER=${LAUNCHER}"
            "-DCMAKE_CXX_COMPILER_LAUNCHER=${LAUNCHER}"
        )
    fi
    nice -n 15 cmake "${CMAKE_ARGS[@]}"
fi
nice -n 15 cmake --build "${BUILD_DIR}" -j "${JOBS}"

echo "=== [2/4] ORACLE FREEZE CHECK ==="
python3 "${ROOT_DIR}/tools/check_oracle_freeze.py" --root "${ROOT_DIR}"

echo "=== [3/4] DIFF-ONLY PRIVACY CHECK ==="
run_diff_privacy_scan

echo "=== [4/4] FAST CTEST ==="
CTEST_ARGS=(--test-dir "${BUILD_DIR}" --output-on-failure -j "${JOBS}")
if [[ -n "${LABEL_REGEX}" ]]; then
    CTEST_ARGS+=(-L "${LABEL_REGEX}")
fi
if [[ -n "${TEST_REGEX}" ]]; then
    CTEST_ARGS+=(-R "${TEST_REGEX}")
fi
if [[ -z "${LABEL_REGEX}" && -z "${TEST_REGEX}" ]]; then
    CTEST_ARGS+=(--timeout 15 -E '(gpu|stress|slow)')
fi
nice -n 15 ctest "${CTEST_ARGS[@]}"

T1=$(date +%s)
echo "FAST GATE: PASS ($((T1 - T0))s)"
