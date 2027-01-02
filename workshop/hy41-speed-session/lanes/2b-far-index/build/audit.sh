#!/bin/bash
set -eu
export TMPDIR="$PWD/build"
(cd source && bash tools/privacy_audit.sh) >build/privacy.log 2>&1 || test $? = 1
export GIT_DIR="$PWD/source/.git"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export GIT_WORK_TREE="$tmp" GIT_INDEX_FILE="$tmp/../audit.index"
git read-tree HEAD
git checkout-index --all --prefix="$tmp/"
(cd "$tmp" && bash tools/privacy_audit.sh) >build/privacy.head.log 2>&1 || test $? = 1
cmp build/privacy.head.log build/privacy.log
printf 'Full audit output identical to HEAD.\n'
unset GIT_INDEX_FILE
export GIT_WORK_TREE="$tmp/patch"
mkdir -p "$GIT_WORK_TREE/ops"
cp source/ops/privacy_baseline.txt "$GIT_WORK_TREE/ops/"
git -C source --work-tree="$PWD/source" diff --name-only -z | (cd source; xargs -0 cp --parents -t "$GIT_WORK_TREE")
export GIT_INDEX_FILE="$tmp/../patch.index"
(cd "$GIT_WORK_TREE"; bash "$tmp/tools/privacy_audit.sh") >build/privacy.patch.log 2>&1
printf 'Changed files pass privacy audit.\n'
