#!/bin/bash
# flows.sh   whole lists, today against small: 32, 64 and 128 rows over 21 layers (all formats, layer 15 with two), and 64 rows in two batches over 3 layers
W=$(cd "$(dirname "$0")" && pwd); for x in "64 120 2 3" "64 60 1 21" "32 30 1 21" "128 120 1 21"; do $W/flow.sh $x; done; echo FLOWS-DONE
