#!/bin/bash
# values_chain.sh   layer check of the even values (order of sums differs) in the emulator: small model with plants, then real weights, text tool, batches of 64, 32 and 128. The limits stay as they are.
cd /srv/dev/projects/hy41-flash/prefill/work; O=/srv/dev-bulk/builds/hy41/prefill/local; G=/srv/dev/projects/hy41-flash/ref/work/golden; export VALUES=1 OUT=flow5
echo "== small"; PICK=0,1,2 PLANTS=1 BASE=$O/base-small.bin ./local.sh 64 15 3 || echo "rc=$?"
export MODEL=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf PICK=0,1,9,17,20,36,41
for N in 64 32 128; do echo "== real tool $N"; P=; [ $N != 64 ] || P=1; [ -n "$P" ] && export PLANTS=1 || unset PLANTS; TEXT=$G/tool.i32 BASE=$O/base-tool.bin ./local.sh $N 31 || echo "rc=$?"; done; echo "DONE values"
