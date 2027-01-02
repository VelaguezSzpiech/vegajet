#!/bin/bash
cd "$(dirname "$0")"; until grep -q "^DONE" sparse.log 2>/dev/null; do sleep 5; done; cp sparse.log sparse_shapes.log; KEEP=1 ADD0=1 ./sparse.sh 102 103 104 106 109 112
