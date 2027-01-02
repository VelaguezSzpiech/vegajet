#!/bin/bash
# compiles the runtime: OUT SRC flags...
o=$1 s=$2; shift 2; O=/srv/dev-bulk/builds/hy41/core
g++ -std=c++20 --param ggc-min-expand=15 --param ggc-min-heapsize=180000 "$@" -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c $s -o $o
