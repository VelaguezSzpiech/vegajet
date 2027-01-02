#!/bin/bash
# realstep.sh build | screen | run CASE(short|long) ARM LOG [extra args]   draft's whole-step CPU test with real weights, plus stage B
set -eu; cd /srv/dev/projects/hy41-flash/draft2/src; b=/srv/dev-bulk/builds/hy41/draft2/tp; c0=/srv/dev-bulk/builds/hy41/draft/cases; export TMPDIR=$b; I=/srv/ai/work/hy41-draft2-img
G=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; mkdir -p $I ../work/realstep; for i in 0 1 2; do ln -sfn /srv/ai/work/hy41-draft-img/card$i.bin $I/card$i.bin; done
case $1 in
build) ../../light.sh timeout 300 g++ -std=c++20 -O2 -march=native -ffp-contract=off -w -DHY41_EMU -I. -I$b/cmake/generated -Iinclude tests/test_hy41_draft_realstep.cpp $b/obj/gguf_reader.o -o $b/realstep;;
screen) ../../sim.sh timeout 600 $b/realstep --img $I --part1 $G --make-screen;;
run) c=$2; a=$3; l=$4; shift 4; ../../sim.sh timeout 1500 $b/realstep --img $I --part1 $G --case $c0/$c.dfin --ref $c0/$c.dfref --arm $a "$@" > ../work/realstep/$l.log 2>&1;;
esac
