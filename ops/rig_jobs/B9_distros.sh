#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# ============================================================================================
# B9_distros.sh — Gate B9: install the packaged build and reach a first token on three Linux
# distros, in containers on the rig, with the GPUs passed through (no ROCm package, no driver step).
#
#   sudo -n docker pull ubuntu:24.04; sudo -n docker pull debian:12; sudo -n docker pull fedora:41
#   bash ops/rig_jobs/B9_distros.sh --build-dir build/gpu-gfx906 --model-dir DIR [--pkg-dir DIR]
#                                  [--distro NAME]... [--dry-run] [--keep]
#
#   B9_MODEL_DIR   directory holding the small VJ205_DENSE_MODEL file, mounted read-only at /mdl
#                  (default: dirname of $VJ205_DENSE_MODEL)
#   B9_MODEL       model file name inside /mdl (default: basename of that file)
#   B9_BUILD_DIR   build tree whose CPackConfig.cmake is used (default: build/gpu-gfx906)
#   B9_PKG_DIR     where cpack writes the packages and the report (default: rig-results/<day>/B9-packages)
#   B9_SUDO        command prefix for docker (default: `sudo -n` when sudo exists, else nothing)
#   B9_DOCKER      docker binary (default: docker)
#   B9_IMAGE_PREFIX / B9_IMAGE_PORTS   registry rewrite + mirror ports for air-gapped hosts
#   B9_CPUS / B9_MEMORY                docker run limits (default: 4 / 16g)
#   B9_PROMPT / B9_N_PREDICT           first-token prompt and decode length (default: Hello / 8)
#   B9_PKG_OVERRIDE                    package file name to install instead of the built one (a test hook)
#
# Per distro (ubuntu:24.04, debian:12, fedora:41 — each meets the glibc >= 2.35 / libstdc++ >= 12 floor
# packaging.cmake declares):
#   1. one `cpack -G TGZ;DEB;RPM` of the GPU build (before the loop): the packages under test;
#   2. the image's own installer (dpkg/apt or rpm/dnf) installs the native package into a plain base
#      image, pulling only libgomp when the image lacks it;
#   3. `vegajet --version` and `vegajet doctor --json`, with `--device /dev/kfd --device /dev/dri`
#      (that is what makes the row a rig check: the doctor probe reads the real cards);
#   4. `vegajet run /mdl/<model> -n N --prompt ...` on the read-only mounted model dir: a first token.
# One JSON line per distro (schema vegajet.b9-distros/1) lands in $B9_PKG_DIR/B9-distros.jsonl, with the
# container log next to it. Exit: 0 every distro passed, 1 a distro failed, 2 usage/precondition.
#
# This script never opens /dev/kfd itself and never changes power, clocks or VBIOS; the GPUs are used only
# by the containers it starts, so run it through the rig queue:
#   tools/rig_queue.sh --rig --priority 1 --timeout 3600 -- bash ops/rig_jobs/B9_distros.sh ...
# ============================================================================================
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"

DISTROS=(ubuntu-24.04 debian-12 fedora-41)
BUILD_DIR=${B9_BUILD_DIR:-build/gpu-gfx906}
MODEL_DIR=${B9_MODEL_DIR:-${VJ205_DENSE_MODEL:+$(dirname "$VJ205_DENSE_MODEL")}}
PKG_DIR=${B9_PKG_DIR:-}
IMAGE_PREFIX=${B9_IMAGE_PREFIX:-}
IMAGE_PORTS=${B9_IMAGE_PORTS:-}
CPUS=${B9_CPUS:-4}
MEMORY=${B9_MEMORY:-16g}
PROMPT=${B9_PROMPT:-Hello}
N_PREDICT=${B9_N_PREDICT:-8}
DOCKER=${B9_DOCKER:-docker}
PKG_OVERRIDE=${B9_PKG_OVERRIDE:-}
DRY=0
KEEP=0
SELECTED=()

die()   { printf 'B9_distros: %s\n' "$*" >&2; exit 2; }
say()   { printf '%s\n' "$*"; }
# bash-3.2 has no `${var,,}`: case-fold option values by hand.
lower() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]'; }
usage() { sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case $1 in
        --build-dir) shift; [[ $# -gt 0 ]] || die '--build-dir needs a path'; BUILD_DIR=$1 ;;
        --model-dir) shift; [[ $# -gt 0 ]] || die '--model-dir needs a path'; MODEL_DIR=$1 ;;
        --pkg-dir)   shift; [[ $# -gt 0 ]] || die '--pkg-dir needs a path'; PKG_DIR=$1 ;;
        --distro)    shift; [[ $# -gt 0 ]] || die '--distro needs a name'; SELECTED+=("$1") ;;
        --docker)    shift; [[ $# -gt 0 ]] || die '--docker needs a binary'; DOCKER=$1 ;;
        --sudo)      shift; B9_SUDO=$1 ;;
        --dry-run)   DRY=1 ;;
        --keep)      KEEP=1 ;;
        -h|--help)   usage; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
    shift
done
[[ ${#SELECTED[@]} -gt 0 ]] && DISTROS=("${SELECTED[@]}")
for d in "${DISTROS[@]}"; do
    case $d in
        ubuntu-24.04|debian-12|fedora-41) ;;
        *) die "unknown distro: $d (known: ubuntu-24.04 debian-12 fedora-41)" ;;
    esac
done

if [[ -z ${B9_SUDO+x} ]]; then
    if command -v sudo > /dev/null; then B9_SUDO="sudo -n"; else B9_SUDO=""; fi
fi
IFS=' ' read -r -a B9_SUDO_ARR <<< "$B9_SUDO"

image_tag() {
    case $1 in
        ubuntu-24.04) echo "ubuntu:24.04" ;;
        debian-12)    echo "debian:12" ;;
        fedora-41)    echo "fedora:41" ;;
    esac
}
package_glob() {   # the native package the distro's installer takes (CPACK_DEBIAN_FILE_NAME=DEB-DEFAULT, RPM-DEFAULT)
    case $1 in
        ubuntu-24.04|debian-12) echo "vegajet_*_amd64.deb" ;;
        fedora-41)              echo "vegajet-[0-9]*.x86_64.rpm" ;;
    esac
}
mirror_image() {   # B9_IMAGE_PREFIX="REGISTRY[:PORT],PATHPREFIX" rewrites docker.io/... onto a mirror
    local tag registry pathprefix
    tag=$(image_tag "$1")
    [[ -z $IMAGE_PREFIX ]] && { echo "$tag"; return; }
    registry=${IMAGE_PREFIX%%,*}
    pathprefix=""
    [[ $IMAGE_PREFIX == *,* ]] && pathprefix="/${IMAGE_PREFIX#*,}"
    echo "${registry}${pathprefix}/docker.io/${tag}"
    : "$tag"
}

MODEL_NAME=${B9_MODEL:-$(basename "${VJ205_DENSE_MODEL:-${MODEL_DIR:+model.bin}}")}
DAY=$(date +%F)
PKG_DIR=${PKG_DIR:-rig-results/$DAY/B9-packages}
mkdir -p "$PKG_DIR" 2>/dev/null || true
[[ -d $PKG_DIR && -w $PKG_DIR ]] || die "cannot write $PKG_DIR (set --pkg-dir or B9_PKG_DIR)"
SUMMARY=$PKG_DIR/B9-distros.jsonl

# ---- 1. one cpack run per format (TGZ, DEB, RPM): a missing generator (rpmbuild) is named, never silent --
CPACK_CFG=$BUILD_DIR/CPackConfig.cmake
say "packages: $PKG_DIR (from $CPACK_CFG)"
if (( DRY )); then
    say "  cpack --config $CPACK_CFG -G TGZ\\;DEB\\;RPM -B $PKG_DIR"
else
    [[ -f $CPACK_CFG ]] || die "no $CPACK_CFG: configure and build a GPU tree first (cpack packages the built binaries)"
    [[ -x $BUILD_DIR/vegajet ]] || die "no $BUILD_DIR/vegajet: the GPU build is not built"
    : > "$PKG_DIR/cpack.log"
    for gen in TGZ DEB RPM; do
        # One generator per call: `-G TGZ;DEB;RPM` stops at the first failure and silently drops the rest.
        cpack --config "$CPACK_CFG" -G "$gen" -B "$PKG_DIR" >> "$PKG_DIR/cpack.log" 2>&1
        cpack_rc=$?
        say "  cpack -G $gen: $([[ $cpack_rc -eq 0 ]] && echo ok || echo "exit $cpack_rc (see cpack.log)")"
        if [[ $cpack_rc -ne 0 && $gen == RPM ]]; then
            say "  note: the RPM needs rpmbuild on this host (apt install rpm / dnf install rpm-build); the"
            say "        fedora-41 row will report the missing package instead of installing one"
        fi
    done
    ls -1 "$PKG_DIR"/vegajet* > /dev/null 2>&1 || die "cpack built no package, see $PKG_DIR/cpack.log"
fi
: > "$SUMMARY"

status=0
for d in "${DISTROS[@]}"; do
    pkg_glob=$(package_glob "$d")
    log=$PKG_DIR/$d.log
    say ""
    say "=== $d"
    pkg_file=""
    if [[ -n $PKG_OVERRIDE ]]; then
        pkg_file=$PKG_DIR/$PKG_OVERRIDE
    else
        pkg_file=$(ls -1 "$PKG_DIR"/$pkg_glob 2>/dev/null | head -n 1)
    fi
    image=$(mirror_image "$d")
    if [[ -z $pkg_file || ! -f $pkg_file ]]; then
        say "  FAIL: no package matching $pkg_glob in $PKG_DIR"
        printf '{"schema":"vegajet.b9-distros/1","ok":false,"distro":"%s","image":"%s","error":"no package (%s)"}\n' \
            "$d" "$image" "$pkg_glob" >> "$SUMMARY"
        status=1
        continue
    fi
    say "  image $image, package ${pkg_file##*/}"
    if [[ -z $MODEL_DIR || ! -d $MODEL_DIR ]]; then
        say "  FAIL: no model dir (set --model-dir, B9_MODEL_DIR or VJ205_DENSE_MODEL)"
        printf '{"schema":"vegajet.b9-distros/1","ok":false,"distro":"%s","image":"%s","error":"no model dir"}\n' \
            "$d" "$image" >> "$SUMMARY"
        status=1
        continue
    fi

    docker=( "${B9_SUDO_ARR[@]}" "$DOCKER" )
    run=( "${docker[@]}" run --rm
          --device /dev/kfd --device /dev/dri
          --cpus "$CPUS" --memory "$MEMORY"
          -v "$MODEL_DIR":/mdl:ro
          -v "$PKG_DIR":/pkg:ro
          -v "$ROOT/ops/rig_jobs/b9_container.sh":/b9.sh:ro
          -e "PKG=${pkg_file##*/}" -e "MODEL=/mdl/$MODEL_NAME"
          -e "PROMPT=$PROMPT" -e "N_PREDICT=$N_PREDICT"
          "$image" bash /b9.sh )
    if (( DRY )); then
        printf '  '; printf '%q ' "${run[@]}"; printf '\n'
        continue
    fi
    if ! "${docker[@]}" image inspect "$image" > /dev/null 2>&1; then
        say "  FAIL: image $image is not pulled (pull it first: ${B9_SUDO:+$B9_SUDO }docker pull $image)"
        printf '{"schema":"vegajet.b9-distros/1","ok":false,"distro":"%s","image":"%s","error":"image not pulled"}\n' \
            "$d" "$image" >> "$SUMMARY"
        status=1
        continue
    fi
    "${run[@]}" > "$log" 2>&1
    rc=$?
    result=$(grep -a '^B9_RESULT ' "$log" | tail -n 1 | sed 's/^B9_RESULT //')
    if [[ -z $result ]]; then
        result=$(printf '{"schema":"vegajet.b9-distros/1","ok":false,"distro":"%s","image":"%s","error":"container printed no result (rc=%s)"}' \
            "$d" "$image" "$rc")
    fi
    printf '%s\n' "$result" >> "$SUMMARY"
    passed=$(printf '%s' "$result" | python3 -c 'import json,sys; print(1 if json.load(sys.stdin).get("ok") else 0)' 2>/dev/null || echo 0)
    if [[ $rc -eq 0 && $passed == 1 ]]; then
        say "  PASS"
    else
        say "  FAIL (rc=$rc, see ${log#"$ROOT"/})"
        tail -n 15 "$log" | sed 's/^/    /'
        status=1
    fi
done

say ""
say "summary: $SUMMARY"
python3 - "$SUMMARY" <<'PYEOF'
import json
import sys
for line in open(sys.argv[1], encoding="utf-8"):
    if not line.strip():
        continue
    row = json.loads(line)
    print("  %-12s %-6s %s %s" % (row.get("distro", "?"), "PASS" if row.get("ok") else "FAIL",
                                  row.get("distro_version", ""), row.get("error", "")))
PYEOF
if (( KEEP )); then say "kept: $PKG_DIR"; fi
say "B9: $([[ $status -eq 0 ]] && echo PASS || echo FAIL)"
exit "$status"
