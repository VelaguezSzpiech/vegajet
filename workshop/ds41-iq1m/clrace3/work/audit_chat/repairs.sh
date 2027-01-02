#!/bin/bash
# repairs.sh: the two repairs with the new and with the old line (copies of 3c51e9c6 in new/, oldmask/, oldstart/; objects and modules of chat2, read only)
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; B=/srv/dev-bulk/builds/ds41-iq1m-clrace3/audit_chat; export TMPDIR=/srv/dev-bulk/builds/ds41-iq1m-clrace3/tmp; D=$T/chat2
E=(VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=ship-row1 VJ_SPEC_OPT_M6=ship-rows)
cc(){ (cd $B/$1; nice -n19 taskset -c 0-8,12-20 g++ -std=c++17 -O1 -fopenmp -fno-access-control $4 -I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm tests/$2.cpp $D/list/backend.o $D/list/rest.a -o $B/o/$3 -lpthread -ldl 2>&1 | grep -E " error|undefined" | head -5); }
for v in new oldmask; do cc $v test_chat_masks masks_$v & cc $v test_spec_masks smasks_$v & done; wait
for v in new oldstart; do mkdir -p $B/o/cut_$v; bash $B/new/tests/chat_start_cut.sh $B/$v $B/o/cut_$v; cc $v test_chat_start start_$v -I$B/o/cut_$v & done; wait
for v in new oldmask; do echo "== iq --chat masks to kernels, $v"; env "${E[@]}" $B/o/masks_$v $D/mod 2>/dev/null | grep -E "^switches|PASS|FAIL" | cut -c1-170 | awk '{k=$1; n[k]++; if (n[k]<=2 || /test_chat/) print} END {for (k in n) print k, n[k]}'
 echo "== test_spec_masks, $v"; env VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_DENSE_P8=0 $B/o/smasks_$v $D/mod 2>/dev/null | grep -E "^FAIL|test_spec_masks" | cut -c1-240 | head -8; done
for v in new oldstart; do for p in 0 1; do echo "== start of iq --chat, $v, p8=$p"; env "${E[@]}" VJ_IQ_DENSE_P8=$p $B/o/start_$v $D/mod 2>&1 | grep -E "CHAT START|stand-in" | cut -c1-200; done; done
