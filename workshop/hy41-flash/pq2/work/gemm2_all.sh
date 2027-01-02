#!/bin/bash
cd "$(dirname "$0")"; ./build_gemm2.sh > build_gemm2.log 2>&1 || { echo "BUILD FAILED" >> build_gemm2.log; exit 1; }; ./sim_gemm2.sh
