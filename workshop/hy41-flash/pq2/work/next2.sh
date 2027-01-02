#!/bin/bash
# flow test with two-row products: 2 layers x 32, then 3 layers x 96
cd "$(dirname "$0")"; ./test_flow.sh build && T=1500 ./test_flow.sh 2 32 1 1 2 0 1 && LONG=1 T=3400 ./test_flow.sh 3 96 1 1 3 0 1; echo "rc=$?"
