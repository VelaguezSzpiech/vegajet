#!/bin/bash
# flow test rebuilt with the 64-byte lines, 2 layers x 32 tokens x 1 half, then 2 layers x 32 x 2 halves
cd "$(dirname "$0")"; ./test_flow.sh build && T=1500 ./test_flow.sh 2 32 1 1 2 && T=1500 ./test_flow.sh 2 32 2 2 2; echo "rc=$?"
