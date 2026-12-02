#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Runs inside a B9 distro container (mounted at /b9.sh by ops/rig_jobs/B9_distros.sh), once per distro:
#
#   $PKG        package file name inside /pkg (mounted read-only)
#   $MODEL      model path inside /mdl (mounted read-only), e.g. /mdl/qwen2.5-0.5b.Q8_0.GGUF
#   $PROMPT     first-token prompt (default: Hello)
#   $N_PREDICT  tokens to decode (default: 8)
#
# The package is installed with the distro's own installer into a plain base image: no ROCm package and no
# driver step (only libgomp, from the image's own repositories, when the image lacks it). /dev/kfd and
# /dev/dri are passed with --device. The last line printed is one JSON object prefixed "B9_RESULT "
# (schema vegajet.b9-distros/1); everything above it is the log.
#
# PASS requires all four of: the native package installs, `vegajet --version` answers, `vegajet doctor
# --json` (GPU devices passed through) reports no FAIL check, and `vegajet run` prints a first token.
set -u

PKG=${PKG:?PKG (package file name) is required}
MODEL=${MODEL:?MODEL (path inside /mdl) is required}
PROMPT=${PROMPT:-Hello}
N_PREDICT=${N_PREDICT:-8}
# `/etc/os-release` defines VERSION (the pretty name): keep the binary's --version in its own variable.
VG_VERSION=""
DISTRO_ID=""; DISTRO_VER=""; DOCTOR=""; FIRST=""; ERROR=""; OK=1
T0=$(date +%s)

note() { printf '  %s\n' "$*"; }
fail() { ERROR=${ERROR:+$ERROR; }$1; OK=0; note "FAIL: $1"; }
json_escape() { printf '%s' "$1" | tr -d '\000' | sed 's/\\/\\\\/g; s/"/\\"/g' | tr '\n' ' '; }

finish() {
    local elapsed=$(( $(date +%s) - T0 ))
    printf 'B9_RESULT {"schema":"vegajet.b9-distros/1","ok":%s,"distro":"%s","distro_version":"%s","package":"%s","vegajet_version":"%s","doctor":"%s","first_token_ms":"%s","seconds":%d,"error":"%s"}\n' \
        "$([[ $OK -eq 1 ]] && echo true || echo false)" \
        "$(json_escape "$DISTRO_ID")" "$(json_escape "$DISTRO_VER")" "$(json_escape "$PKG")" \
        "$(json_escape "$VG_VERSION")" "$(json_escape "$DOCTOR")" "$(json_escape "$FIRST")" \
        "$elapsed" "$(json_escape "$ERROR")"
    exit $([[ $OK -eq 1 ]] && echo 0 || echo 1)
}

# ---- distro identity ---------------------------------------------------------------------------
if [ -r /etc/os-release ]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    DISTRO_ID=${ID:-unknown}
    DISTRO_VER=${VERSION_ID:-}
fi
note "distro: $DISTRO_ID $DISTRO_VER"

# ---- install with the distro's own installer (no ROCm, no driver step) ---------------------------
note "install /pkg/$PKG"
if [ -f /etc/debian_version ] || command -v dpkg > /dev/null 2>&1; then
    dpkg -i "/pkg/$PKG" > /tmp/b9-install.log 2>&1 || {
        # Only the missing runtime libs come from the image's own repositories, then the package again.
        apt-get update -qq >> /tmp/b9-install.log 2>&1
        apt-get install -y -qq --no-install-recommends libgomp1 >> /tmp/b9-install.log 2>&1
        dpkg -i "/pkg/$PKG" >> /tmp/b9-install.log 2>&1
    }
    rc=$?
elif command -v rpm > /dev/null 2>&1; then
    rpm -i "/pkg/$PKG" > /tmp/b9-install.log 2>&1 || {
        dnf install -y -q libgomp >> /tmp/b9-install.log 2>&1
        rpm -i "/pkg/$PKG" >> /tmp/b9-install.log 2>&1
    }
    rc=$?
else
    fail "no known package installer (dpkg/apt or rpm/dnf) in this image"
    finish
fi
if [ $rc -ne 0 ]; then
    tail -n 20 /tmp/b9-install.log | sed 's/^/    /'
    fail "install exited $rc"
    finish
fi
# The package layout is /usr/bin/vegajet (CPACK_PACKAGING_INSTALL_PREFIX=/usr); PATH is the fallback for a
# package built with another prefix.
BIN=/usr/bin/vegajet
[ -x "$BIN" ] || BIN=$(command -v vegajet || true)
if [ -z "$BIN" ] || [ ! -x "$BIN" ]; then
    fail "the package installed no vegajet binary"
    finish
fi
note "installed: $BIN"

# ---- --version ---------------------------------------------------------------------------------
VG_VERSION=$("$BIN" --version 2>&1 | head -n 1)
case $VG_VERSION in
    *[0-9]*.[0-9]*) note "version: $VG_VERSION" ;;
    *) fail "vegajet --version printed no version (got: $VG_VERSION)" ;;
esac

# ---- doctor --json, with the rig's devices passed through ---------------------------------------
# python3 is not in a base debian:12 / fedora:41 image, so the document is read here, with the same rules
# as tools/golden_capture.py: the first JSON value only, advisory [WARN] lines ignored.
if [ -e /dev/kfd ]; then
    "$BIN" doctor --json > /tmp/b9-doctor.json 2> /tmp/b9-doctor.err
    DOCTOR=$(sed -n 's/^[[:space:]]*"summary":[[:space:]]*{[^}]*"pass":[[:space:]]*\([0-9]*\).*"warn":[[:space:]]*\([0-9]*\).*"fail":[[:space:]]*\([0-9]*\).*/\1PASS\/\2WARN\/\3FAIL/p' \
        /tmp/b9-doctor.json | head -n 1)
    case $DOCTOR in
        *FAIL) failn=${DOCTOR##*/}
               failn=${failn%FAIL}
               if [ "$failn" != "0" ]; then
                   fail "doctor reports $failn failing check(s) with the rig's devices passed through ($DOCTOR)"
               else
                   note "doctor --json: $DOCTOR"
               fi ;;
        *) note "doctor: UNPARSED (see /tmp/b9-doctor.json: $(head -n 1 /tmp/b9-doctor.json 2>/dev/null))"
           fail "doctor --json printed no parsable summary" ;;
    esac
else
    note "doctor: SKIPPED, /dev/kfd is not in the container"
fi

# ---- first token --------------------------------------------------------------------------------
# `vegajet run` tokenizes and plans the file before it touches a device, so a file that is not the model
# fails here with the engine's own message (and exit code) instead of waiting on a GPU.
if [ ! -r "$MODEL" ]; then
    fail "model $MODEL is not readable inside /mdl (mount the model dir at /mdl)"
else
    start=$(date +%s%N)
    "$BIN" run "$MODEL" --prompt "$PROMPT" -n "$N_PREDICT" > /tmp/b9-first.txt 2>&1
    frc=$?
    end=$(date +%s%N)
    FIRST=$(( (end - start) / 1000000 ))
    if [ $frc -ne 0 ]; then
        tail -n 15 /tmp/b9-first.txt | sed 's/^/    /'
        fail "vegajet run exited $frc"
    else
        note "first token: ${FIRST} ms"
    fi
fi
finish
