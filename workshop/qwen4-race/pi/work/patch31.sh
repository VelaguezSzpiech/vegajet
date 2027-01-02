#!/bin/bash
set -eu
name=$1; shift
for p; do
 f=${p##*/}
 diff -u --label a/$p --label b/$p ../src/$p draft31/$f || test $? = 1
done > "$name.patch"
git -C ../src apply --check ../work/"$name.patch"
