#!/bin/bash
export CXX="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384"; cd /srv/dev-bulk/builds/hy41/split9/wk
OUT=/srv/dev-bulk/builds/hy41/split9/engk /srv/dev/projects/hy41-flash/heavy.sh timeout 1200 tools/hy41_build.sh gates engine; echo "rc $?"
