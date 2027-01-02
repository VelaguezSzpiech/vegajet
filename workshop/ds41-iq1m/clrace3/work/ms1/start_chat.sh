#!/bin/bash
# (copy of clctx/start_chat.sh, writes only into the folder of clrace3) start_chat.sh BUILD-FOLDER SOURCE [-DVJ_OLD_RUNTIME] : start of --chat (tests/test_chat_start.cpp, chain cut out of SOURCE) and refusals of the real upload_to_vram, both with the objects of BUILD
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; D=$1; S=$2; X=${3-}; Y=/srv/dev-bulk/builds/ds41-iq1m-clrace3/tmp; mkdir -p $Y; O=$(mktemp -d $Y/start_chat.XXXXXX); export TMPDIR=$O; trap 'rm -rf $O' EXIT
bash $S/tests/chat_start_cut.sh $S $O; cd $S; I="-I$O -I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm"
g++ -std=c++17 -O1 -fopenmp -fno-access-control $X $I tests/test_chat_start.cpp $D/obj/ds41_iq1m_kfd_backend.o $D/list/rest.a -o $O/start -lpthread -ldl
g++ -std=c++17 -O1 -fopenmp -fno-access-control $X $I tests/test_upload_refusal.cpp $D/obj/kfd_runtime.o $D/list/rest.a -o $O/refuse -lpthread -ldl
$O/refuse 2>&1 || echo "refusal check rc=$?"
rc=0; for p8 in "" 1; do env ${p8:+VJ_IQ_DENSE_P8=$p8} VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=ship-row1 VJ_SPEC_OPT_M6=ship-rows $O/start $D/mod > $O/log 2>&1 || rc=1; echo "matrices ${p8:-normal}:"; grep -E "CHAT START|stand-in|vegajet::kfd|RECORDER" $O/log | cut -c1-300 || tail -3 $O/log; done; exit $rc
