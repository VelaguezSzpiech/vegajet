#!/bin/bash
# order.sh NN: dump of all packets of a 1,200-token prompt with the bytes they touch, then the race check over all layers
cd "$(dirname "$0")"; . ./env.sh; B=$W/b$1; mkdir -p order
g++ -std=c++17 -O2 -fopenmp -I $B/build/generated -I $S -I $S/include -I $S/tools -I/usr/include/libdrm -o test_order $S/tests/test_iq_tile_bounds.cpp $(ls $B/obj/*.o | grep -vE "iq_tile_prefill|iq_prefill_decode") -lpthread -ldl && VJ_ORDER_DUMP=order/p1200 lim ./test_order && lim python3 order.py
