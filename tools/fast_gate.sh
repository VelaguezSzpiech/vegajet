#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail

root=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$root"

usage() {
    echo 'Usage: tools/fast_gate.sh [--cpu-build DIR] --target NAME --test NAME [--gpu-build DIR --hsaco MODULE] [--jobs N]'
    echo 'Builds one CPU target, runs one exact CTest, and audits privacy. The optional gfx906 HSACO check compiles and inspects only.'
}
fail() { printf 'fast_gate: %s\n' "$*" >&2; exit 2; }
cpu=${VEGAJET_BUILD_CPU:-build-cpu}
jobs=${VEGAJET_FAST_JOBS:-4}
gfx= module= target= test_name=
while (($#)); do
    case $1 in
        --help|-h) usage; exit 0 ;;
        --cpu-build|--target|--test|--gpu-build|--hsaco|--jobs)
            [[ $# -ge 2 && -n $2 && $2 != --* ]] || fail "$1 needs a value"
            case $1 in
                --cpu-build) cpu=$2 ;;
                --target) target=$2 ;;
                --test) test_name=$2 ;;
                --gpu-build) gfx=$2 ;;
                --hsaco) module=$2 ;;
                --jobs) jobs=$2 ;;
            esac
            shift 2 ;;
        *) fail "unknown option: $1" ;;
    esac
done
[[ $target =~ ^test_[a-zA-Z0-9_]+$ && $test_name =~ ^test_[a-zA-Z0-9_]+$ ]] || fail 'name one test_… target and one test_… CTest entry'
[[ $jobs =~ ^([1-9]|1[0-9]|2[0-4])$ ]] || fail '--jobs must be 1–24'
if [[ -n $gfx || -n $module ]]; then
    [[ -n $gfx && $module =~ ^[a-zA-Z0-9_]+$ ]] || fail 'specify both --gpu-build DIR and --hsaco MODULE'
fi

cache_value() { sed -n "s/^$2:[^=]*=//p" "$1/CMakeCache.txt"; }
check_tree() {
    [[ -f $1/CMakeCache.txt ]] || fail "configure the build tree first: $1"
    local source
    source=$(cache_value "$1" CMAKE_HOME_DIRECTORY)
    [[ -n $source && $(realpath -e -- "$source") == "$root" ]] || fail "$1 belongs to another checkout"
    [[ $(cache_value "$1" VEGAJET_CPU_ONLY) == "$2" ]] || fail "$1 needs VEGAJET_CPU_ONLY=$2"
}

check_tree "$cpu" ON
if [[ -n $gfx ]]; then
    check_tree "$gfx" OFF
    [[ $(cache_value "$gfx" VEGAJET_GFX_ARCH) == gfx906 ]] || fail "$gfx is not a gfx906 build"
    out=$(cache_value "$gfx" VEGAJET_HSACO_DIR)
    [[ -n $out ]] || fail "$gfx has no HSACO output directory"
    cmake --build "$gfx" --target "${module}_hsaco" --parallel "$jobs"
    meta=$("$gfx/vj_hsaco_gate" "$out/$module.hsaco")
    printf '%s\n' "$meta"
    [[ $meta =~ \|[[:space:]][0-9]+[[:space:]]kernels,[[:space:]]0[[:space:]]waived, ]] || fail 'HSACO metadata gate used a waiver'
    isa=$("$gfx/vj_isa_scan" "$out/$module.hsaco")
    printf '%s\n' "$isa"
    grep -Eq 'lds_dword=0$' <<< "$isa" || fail 'HSACO contains scalar LDS-direct loads'
fi
cmake --build "$cpu" --target "$target" --parallel "$jobs"
ctest --test-dir "$cpu" --no-tests=error --output-on-failure -R "^${test_name}$"
bash "$root/tools/privacy_audit.sh"
