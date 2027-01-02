#!/bin/bash
# layers.sh   the bit test over all kinds of layers and positions, three planted errors, the head; two at a time with two threads
cd "$(dirname "$0")"; R=/srv/dev/projects/hy41-flash; mkdir -p bits; export TH=2
{ for p in 0 896 1792; do for l in 0 1 10 15 17 20 30 41; do case $l in 41) echo "0 $l $p attn";; *) if [ $p = 0 ] || [ $l = 1 ] || [ $l = 20 ]; then echo "0 $l $p attn ffn"; else echo "0 $l $p attn"; fi;; esac; done; echo "0 42 $p"; done
echo "1 20 896 attn"; echo "2 20 0 attn ffn"; echo "3 17 1792 attn"; } | xargs -P 2 -L 1 bash -c 'p=$0; f=bits/$1-$2-plant$p${MORE:+-full}.log; PLANT=$p '$R'/sim.sh timeout 1500 python3 -B layer.py "$@" > $f 2>&1'
{ sha256sum /srv/dev-bulk/builds/hy41/plain/engine_rows1/mod/*.hsaco | cut -c1-16 | sha256sum | cut -c1-16; tail -1 /srv/dev/projects/irongate/sim/VERSIONS | cut -c1-60; for f in bits/*.log; do tail -5 $f; done; } > layers.log; grep -E "RESULT|Error" layers.log
