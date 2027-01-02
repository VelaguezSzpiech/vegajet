#!/bin/bash
cd "$(dirname "$0")"; while pgrep -f "cldense/work/p8/probe" >/dev/null; do sleep 5; done
./sim.sh d2 8 0 1 2; ./sim.sh e2 8 0 1 2
