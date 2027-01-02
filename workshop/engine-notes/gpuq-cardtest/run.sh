#!/bin/bash
# Known exact test for one card after a reset (gpuq-card-reset). Real expert weights, two formats, compared bit for bit with the CPU.
T=/srv/dev-bulk/gpuq-cardtest; exec env VJ_ALLOW_GPU=1 python3 -B $T/guarded.py $T/probe --run $T/mod $T/experts_l7.bin $T/experts_l4_q1.bin
