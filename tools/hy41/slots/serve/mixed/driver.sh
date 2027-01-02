#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Invoke under light.sh. No engine linking or dispatch.
set -euo pipefail
umask 077
ulimit -c 0
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd -L)
base="$DEV_BULK/builds/hy41/cert-1229-1229/slots/serve/mixed"
stage="$base/source-v2"
out=$1
rows=$2
passes=$3
[[ "$(dirname "$(realpath -m "$out")")" == "$base" && "$out" == /* ]]
[[ $rows =~ ^(128|256|512)$ && $passes =~ ^(1|8|32)$ ]]
mkdir "$out"
export TMPDIR="$out"
cd "$stage"
echo "ea5e37c7c345ea3392bbe70be0b1a7bd6c9a4e602f79edc46b78d1f793d43d6a  verified.sha256" | sha256sum --quiet -c -
sha256sum --quiet -c verified.sha256
sha256sum --quiet -c inputs.sha256
cd source
sha256sum --quiet -c ../source.sha256
clang++ -std=c++20 -Wall -Wextra -Werror -pedantic -isystem . -isystem include \
    -O0 -DHY41_SLOT_CPU_FIXTURE -DHY41_MIXED_ROWS="$rows" -DHY41_MIXED_PASSES="$passes" \
    ../test_driver.cpp -pthread -o "$out/check-driver"
sha256sum --quiet -c ../source.sha256
cd "$out"
printf '%s %s\n' "$rows" "$passes" > policy
sha256sum check-driver policy "$here/driver.sh" "$stage/verified.sha256" > verified.sha256
sha256sum --quiet -c verified.sha256
sha256sum check-driver verified.sha256
echo 'PASS built CPU fixture only'
