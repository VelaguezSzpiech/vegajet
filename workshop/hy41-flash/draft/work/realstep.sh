#!/bin/bash
# realstep.sh build | img | run CASE(short|long) ARM LOG [extra args]   whole draft step on the CPU with real weights
set -eu; cd /srv/dev/projects/hy41-flash/draft/src; b=/srv/dev-bulk/builds/hy41/draft; export TMPDIR=$b/tp; I=/srv/ai/work/hy41-draft-img
case $1 in
build) ../../light.sh g++ -std=c++20 -O2 -march=native -ffp-contract=off -w -DHY41_EMU -I. -I$b/tp/cmake/generated -Iinclude tests/test_hy41_draft_realstep.cpp tests/hy41_draft_q8_emu.cpp $b/tp/obj/gguf_reader.o -o $b/tp/realstep;;
img) ../../sim.sh timeout 600 $b/tp/realstep --img $I --weights /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --make-img;;
img8) mkdir -p $I-q8; ../../sim.sh timeout 600 $b/tp/realstep --img $I-q8 --weights /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --weights8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --make-img;;
run) case $3 in *+q8*) I=$I-q8;; esac; c=$2; a=$3; l=$4; shift 4; ../../light.sh timeout 100 $b/tp/realstep --img $I --part1 /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --case $b/cases/$c.dfin --ref $b/cases/$c.dfref --arm $a "$@" > ../work/realstep/$l.log 2>&1;;
esac
