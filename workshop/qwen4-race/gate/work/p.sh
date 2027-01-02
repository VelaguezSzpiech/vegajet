#!/bin/bash
# every CPU job of the gate: 4 threads, nice 19; ../../freeze.py pins it and stops it during DeepSeek timing jobs
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec nice -n 19 "$@"
