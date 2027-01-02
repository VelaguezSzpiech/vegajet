#!/bin/bash
# obj.sh engine|prompt|prefill_engine|noprompt   one object file of the program (noprompt: the decode program alone, linked)
S=/srv/dev/projects/hy41-flash/spa/src; O=/srv/dev-bulk/builds/hy41/s1227b/spa/merge-run/obj; mkdir -p $O; cd $S; export TMPDIR=/srv/dev-bulk/builds/hy41/s1227b/spa/merge-run/tmp
F="--param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. -I/srv/dev-bulk/builds/hy41/s1227b/spa/merge-run/cmake/generated -Iinclude -I/usr/include/libdrm"
case $1 in engine) x="-DHY41_WITH_PROMPT tools/hy41_engine.cpp";; noprompt) x="tools/hy41_engine.cpp";; *) x="tools/hy41_$1.cpp";; esac
MEM=2500M ../../heavy.sh g++ $F -c -o $O/$1.o $x > $O/$1.log 2>&1; r=$?; echo "$1 rc=$r"; grep -E 'error' $O/$1.log | cut -c1-260 | head -${2:-14}
