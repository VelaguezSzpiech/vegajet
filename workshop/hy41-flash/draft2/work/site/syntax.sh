#!/bin/bash
# syntax.sh   check of tools/hy41_engine.cpp in w3 without code generation
cd /srv/dev-bulk/builds/hy41/draft2/w4; O=/srv/dev-bulk/builds/hy41/draft2/eng; export TMPDIR=/srv/dev-bulk/builds/hy41/draft2
/srv/dev/projects/hy41-flash/light.sh timeout 100 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -fsyntax-only -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm tools/hy41_engine.cpp 2>&1 | grep -E "error|Error|rror:" | head -14 | cut -c1-260
echo "syntax rc=${PIPESTATUS[0]}"
