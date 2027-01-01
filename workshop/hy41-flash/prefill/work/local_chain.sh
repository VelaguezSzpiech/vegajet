#!/bin/bash
# local_chain.sh   build, small random model with plants, then real weights: texts tool and code, batches of 64, 32 and 128 rows against one decoding
cd /srv/dev/projects/hy41-flash/prefill/work; O=/srv/dev-bulk/builds/hy41/prefill/local; G=/srv/dev/projects/hy41-flash/ref/work/golden
./local.sh build || exit 1
rm -f $O/base-*.bin; echo "== small"; PICK=0,1,2 PLANTS=1 BASE=$O/base-small.bin ./local.sh 64 15 3 || { echo "rc=$?"; exit 1; }; PICK=0,1,2 BASE=$O/base-small.bin ./local.sh 32 15 3 || { echo "rc=$?"; exit 1; }
export MODEL=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf PICK=0,1,9,17,20,36,41
for t in tool code; do for N in 64 32 128; do echo "== real $t $N"; P=; [ $t$N != tool64 ] || P=1; [ -n "$P" ] && export PLANTS=1 || unset PLANTS; TEXT=$G/$t.i32 BASE=$O/base-$t.bin ./local.sh $N 31 || { echo "rc=$?"; break; }; done; done; echo "DONE chain"
