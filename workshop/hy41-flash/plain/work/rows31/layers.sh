#!/bin/bash
# layers.sh   ways 30 and 26 at 128 rows with the pieces of 64 (trial merge, no engine) against today's kernels of same8 in two batches of 64: machine code, real weights
cd "$(dirname "$0")"; R=/srv/dev/projects/hy41-flash; export TH=2
{ for p in 0 128 384 512 896 1792; do for l in 0 1 17 10 20 41; do case "$l-$p" in 0-*|1-0|1-1792|20-0|20-896) echo "0 $l $p attn ffn";; *) echo "0 $l $p attn";; esac; done; done; echo "0 30 0 attn ffn"; echo "0 42 1792"
echo "1 20 896 attn"; echo "2 20 0 attn ffn"; echo "4 17 1792 attn"; } | xargs -P 2 -L 1 bash -c 'p=$0; f=bits/$1-$2-plant$p.log; PLANT=$p '$R'/sim.sh timeout 1500 python3 -B layer.py "$@" > $f 2>&1'
for l in 0 896 1792; do MORE=0 $R/sim.sh timeout 900 python3 -B layer.py 41 $l attn > bits/41-$l-last.log 2>&1; done
grep -H "RESULT\|Error\|NOT ALIVE" bits/*.log | cut -c1-170
