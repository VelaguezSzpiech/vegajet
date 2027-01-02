#!/bin/bash
set -u
cd /srv/dev/projects/ds41-iq1m/csa
NEW=$PWD/work/trials/csa-m1-picks/mod
OLD=$PWD/work/step/chain/mod
P=$PWD/work/bin
echo "=== OLD csa_m1_probe ==="
env VJ_GPU_DEVICES=0 $P/csa_m1_probe --gpu $OLD
echo "rc_old=$?"
sleep 3
echo "=== NEW csa_m1_probe (verify FP64) ==="
env VJ_GPU_DEVICES=0 $P/csa_m1_probe --gpu $NEW
echo "rc_new=$?"
sleep 3
echo "=== attn_pos_probe NEW ==="
env VJ_GPU_DEVICES=0 $P/attn_pos_probe --gpu $NEW
echo "rc_pos=$?"
