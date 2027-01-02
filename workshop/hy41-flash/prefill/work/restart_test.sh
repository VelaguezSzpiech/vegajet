#!/bin/bash
# restart_test.sh   a decoding that goes on at a later position with the caches of another one gives the same bits as one in one piece (emulator, small model, 3 layers, 132 rows)
cd "$(dirname "$0")"; OUT=flow4 ./local.sh build && CHUNKS=2 RESTART=1 PICK=0,1,2 OUT=flow4 ./local.sh 160 132 3
