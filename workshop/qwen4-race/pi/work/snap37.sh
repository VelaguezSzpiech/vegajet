#!/bin/bash
set -eu
name=$1; shift
for p; do
 src=snap37/$p
 if ! test -f "$src"; then src=../src/$p; fi
 diff -u --label a/$p --label b/$p "$src" d37/$p || test $? = 1
 mkdir -p snap37/$(dirname $p)
 cp d37/$p snap37/$p
done > "$name.patch"
