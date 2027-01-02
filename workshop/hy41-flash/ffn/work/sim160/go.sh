#!/bin/bash
cd "$(dirname "$0")"; for s in ${W:-values k_b router+rd+sh_gu}; do timeout 1500 ../../../sim.sh python3 -B run.py $s; done; echo SIM-DONE
