#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-220: run the CPU blocks of docs/QUICKSTART.md inside distro containers.
#
# Convention in QUICKSTART.md: every ```sh fence is preceded by one tag line
#     <!-- run: cpu -->            runs on any Linux host, no GPU, no weights
#     <!-- run: cpu expect=1 -->   same, but that block is expected to exit 1
#     <!-- run: gpu -->            needs the cards, /dev/kfd or real model weights
# This script extracts the `cpu` blocks in document order and runs them in one
# container per distro. The harness (not the reader) provides the inputs those
# blocks assume: the CPU build on PATH, VEGAJET_API_KEY, and MODEL pointing at a
# miniature Ornith fixture written by the `vj_mini_gguf` test helper, so the CPU
# path runs without downloading 70 GB of weights.
#
# usage: tools/docs_distro_test.sh [--distro NAME]... [--runtime podman|docker]
#                                  [--jobs N] [--doc FILE] [--list] [--dry-run]
#                                  [--keep]
#   --distro    repeatable; default: all three (ubuntu-24.04 fedora-41 debian-12)
#   --runtime   container runtime; default: the first of podman, docker found
#   --jobs      build parallelism inside the container (default 2: the lane
#               budget, not the host's CPU count)
#   --dry-run   print the container commands instead of running them
#   --keep      keep the generated scripts and logs in the scratch directory
# exit: 0 every selected distro passed (or nothing could run: SKIP), 1 a block
#       failed or a distro was not built, 2 usage error.
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
DOC=$ROOT/docs/QUICKSTART.md
JOBS=2
RUNTIME=""
KEEP=0
DRY=0
DISTROS=()

die() { printf 'docs_distro_test: %s\n' "$*" >&2; exit 2; }
say() { printf '%s\n' "$*"; }

usage() { sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; }

ALL_DISTROS=(ubuntu-24.04 fedora-41 debian-12)

distro_image() {
    case $1 in
        ubuntu-24.04) echo docker.io/library/ubuntu:24.04 ;;
        fedora-41)    echo docker.io/library/fedora:41 ;;
        debian-12)    echo docker.io/library/debian:12 ;;
        *) return 1 ;;
    esac
}

# Package install line per distro family.
distro_packages() {
    case $1 in
        ubuntu-*|debian-*) echo "cmake ninja-build g++ python3 curl" ;;
        fedora-*)          echo "cmake ninja-build gcc-c++ python3 curl" ;;
        *) return 1 ;;
    esac
}

distro_prepare() {
    case $1 in
        ubuntu-*|debian-*)
            printf '%s\n' 'export DEBIAN_FRONTEND=noninteractive' \
                'apt-get update -qq' \
                'apt-get install -y -qq --no-install-recommends '"$PKGS"' >/dev/null' ;;
        fedora-*)
            printf '%s\n' 'dnf -y -q install '"$PKGS"' >/dev/null' ;;
    esac
}

while [ $# -gt 0 ]; do
    case $1 in
        --distro)  shift; [ $# -gt 0 ] || die '--distro needs a name'; DISTROS+=("$1") ;;
        --runtime) shift; [ $# -gt 0 ] || die '--runtime needs a name'; RUNTIME=$1 ;;
        --jobs)    shift; [ $# -gt 0 ] || die '--jobs needs a number'; JOBS=$1 ;;
        --doc)     shift; [ $# -gt 0 ] || die '--doc needs a path'; DOC=$1 ;;
        --list)    printf '%s\n' "${ALL_DISTROS[@]}"; exit 0 ;;
        --dry-run) DRY=1 ;;
        --keep)    KEEP=1 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
    shift
done

[ ${#DISTROS[@]} -gt 0 ] || DISTROS=("${ALL_DISTROS[@]}")
for d in "${DISTROS[@]}"; do
    distro_image "$d" >/dev/null || die "unknown distro: $d (see --list)"
done
case $JOBS in ''|*[!0-9]*) die "--jobs must be a positive integer" ;; esac
[ -f "$DOC" ] || die "no such document: $DOC"

# ---- runtime detection -------------------------------------------------------
if [ -z "$RUNTIME" ]; then
    for candidate in podman docker; do
        if command -v "$candidate" >/dev/null 2>&1; then RUNTIME=$candidate; break; fi
    done
fi
if [ -z "$RUNTIME" ]; then
    say "SKIP: neither podman nor docker is installed, so the distro matrix did not run."
    say ""
    say "How to run it:"
    say "  1. install podman (rootless is fine) or docker"
    say "  2. from the repository root: tools/docs_distro_test.sh"
    say "     or: tools/docs_distro_test.sh --distro ubuntu-24.04 --runtime docker"
    say ""
    say "The script needs network access to pull the base images and install"
    say "cmake/ninja/g++/python3 inside them. No GPU is used."
    exit 0
fi
if ! command -v "$RUNTIME" >/dev/null 2>&1; then
    die "requested runtime '$RUNTIME' is not on PATH"
fi

# ---- extract the tagged blocks ----------------------------------------------
WORK=$(mktemp -d "${TMPDIR:-/tmp}/vj220-docs.XXXXXX")
cleanup() { [ "$KEEP" = 1 ] || rm -rf -- "$WORK"; }
trap cleanup EXIT

BLOCKS=$WORK/blocks
mkdir -p "$BLOCKS"
MANIFEST=$WORK/manifest
: >"$MANIFEST"

awk -v outdir="$BLOCKS" -v manifest="$MANIFEST" '
    /^<!-- run: (cpu|gpu)( [a-z]+=[^ ]+)* -->$/ {
        tag = $0; sub(/^<!-- run: /, "", tag); sub(/ -->$/, "", tag); next
    }
    /^```/ {
        if (inblock) { inblock = 0; close(file); next }
        if (tag != "") {
            n++
            split(tag, t, " ")
            expect = "expect=0"
            if (t[2] != "") expect = t[2]
            sub(/^expect=/, "", expect)
            file = sprintf("%s/block-%03d.sh", outdir, n)
            printf "%d %s %s %s\n", n, t[1], expect, file >> manifest
            printf "" > file
            inblock = 1
            tag = ""
            next
        }
    }
    inblock { print >> file; next }
    /^```/ { inblock = 0; tag = "" }
' "$DOC"

TOTAL=$(wc -l <"$MANIFEST" | tr -d ' ')
CPU_BLOCKS=$(awk '$2 == "cpu"' "$MANIFEST" | wc -l | tr -d ' ')
GPU_BLOCKS=$(awk '$2 == "gpu"' "$MANIFEST" | wc -l | tr -d ' ')
if [ "$TOTAL" -eq 0 ]; then
    die "no tagged shell blocks found in $DOC"
fi
if [ "$CPU_BLOCKS" -eq 0 ]; then
    die "no 'cpu' blocks found in $DOC"
fi

say "doc:    ${DOC#"$ROOT"/}"
say "blocks: $TOTAL tagged ($CPU_BLOCKS cpu, $GPU_BLOCKS gpu)"
say "runtime: $RUNTIME, jobs: $JOBS"

# ---- the in-container harness ------------------------------------------------
cat >"$WORK/harness.sh" <<'HARNESS'
# Runs inside the container, from the copy of the tree in /work.
set -u
export PATH="/work/build/cpu-release:$PATH"
export VEGAJET_API_KEY="${VEGAJET_API_KEY:-vegajet-local}"
MANIFEST=/scripts/manifest
failed=0
ran=0
skipped=0
fixture=0

# The cpu blocks assume MODEL is exported. Build the vj_mini_gguf helper once
# the documented CPU build has produced the compiler output it links against,
# and point MODEL at the miniature Ornith fixture it writes.
prepare_model() {
    [ "$fixture" = 1 ] && return 0
    [ -f build/cpu-release/build.ninja ] || return 0
    cmake --build --preset cpu-release --target vj_mini_gguf >/dev/null 2>&1 || return 0
    if ./build/cpu-release/vj_mini_gguf /work/mini-ornith 2>/dev/null; then
        export MODEL=/work/mini-ornith
        fixture=1
        printf 'harness: MODEL=%s (miniature Ornith fixture)\n' "$MODEL"
    fi
}

printf '\n== %s ==\n' "$DISTRO_LABEL"
while read -r n tag expect file; do
    [ "$tag" = "cpu" ] || { skipped=$((skipped + 1)); continue; }
    prepare_model
    printf -- '--- block %s (expect exit %s)\n' "$n" "$expect"
    ( set -e; . "$file" )
    rc=$?
    if [ "$rc" = "$expect" ]; then
        ran=$((ran + 1))
        printf -- '    ok (exit %s)\n' "$rc"
    else
        failed=$((failed + 1))
        printf -- '    FAIL: exit %s, expected %s (block %s)\n' "$rc" "$expect" "$n"
        break
    fi
done <"$MANIFEST"

printf 'result: %s blocks ran, %s skipped (gpu), %s failed\n' "$ran" "$skipped" "$failed"
[ "$failed" = 0 ]
HARNESS

# ---- run one container per distro -------------------------------------------
status=0
summary=()
for d in "${DISTROS[@]}"; do
    image=$(distro_image "$d")
    PKGS=$(distro_packages "$d")
    SCRIPTS=$WORK/scripts-$d
    mkdir -p "$SCRIPTS" "$WORK/logs-$d"
    cp "$WORK/harness.sh" "$SCRIPTS/"
    cp "$BLOCKS"/block-*.sh "$SCRIPTS/" 2>/dev/null || true
    # The harness reads the same manifest, with the container-side script paths.
    awk '{ printf "%s %s %s /scripts/block-%03d.sh\n", $1, $2, $3, $1 }' "$MANIFEST" >"$SCRIPTS/manifest"
    {
        echo 'set -eu'
        distro_prepare "$d"
        cat <<'BOOT'
mkdir -p /work
tar -C /src -cf - --exclude=.git --exclude=./build --exclude=./build-lane . 2>/dev/null | tar -C /work -xf -
cd /work
BOOT
        printf 'export DISTRO_LABEL=%q\n' "$d"
        printf 'export CMAKE_BUILD_PARALLEL_LEVEL=%s\n' "$JOBS"
        echo 'exec sh /scripts/harness.sh'
    } >"$SCRIPTS/run.sh"

    cmd=("$RUNTIME" run --rm -v "$ROOT":/src:ro -v "$SCRIPTS":/scripts:ro \
         -e VEGAJET_API_KEY "$image" sh /scripts/run.sh)
    printf '\n=== %s (%s) ===\n' "$d" "$image"
    if [ "$DRY" = 1 ]; then
        printf '%q ' "${cmd[@]}"; printf '\n'
        summary+=("$d: dry-run")
        continue
    fi
    if "${cmd[@]}" 2>&1 | tee "$WORK/logs-$d/run.log"; then
        summary+=("$d: PASS")
    else
        status=1
        summary+=("$d: FAIL (log: $WORK/logs-$d/run.log)")
    fi
done

say ""
say "summary:"
for line in "${summary[@]}"; do say "  $line"; done
if [ "$KEEP" = 1 ] || [ "$status" != 0 ]; then
    say "artifacts: $WORK"
    KEEP=1
    trap - EXIT
fi
exit "$status"
