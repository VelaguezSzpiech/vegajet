export T=/srv/dev-bulk/builds/ds41-iq1m-clctx; export D=$T/dec3b L=/srv/dev-bulk/builds/ds41-iq1m-clrace3/audit_pr/l TMPDIR=/srv/dev-bulk/builds/ds41-iq1m-clrace3/tmp; mkdir -p $L; cd /srv/dev-bulk/builds/ds41-iq1m-clrace3/audit_pr/src
g++ -std=c++17 -O1 -g -fopenmp -fno-access-control -I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm tests/test_iq_long_chain.cpp $D/list/backend.o $D/list/rest.a -lpthread -ldl -o $L/new 2>&1 | grep -E " error|undefined"
[ -x $L/new ] || { echo NOBUILD; exit 1; }
one(){ k=$1.$2.$4; E="VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 VJ_FLOW_OPT=0x20005f5b5ffa"
 g(){ env $E $3 timeout 400 setarch -R $2 $D/mod $L/$k.$1 $P $M $K > $L/$k.$1.out 2>&1 || echo "$k $1 FAILED $(tail -1 $L/$k.$1.out | cut -c1-200)"; }
 P=$1 M=$2 K=$3; g base $D/list/order A=1; g off $L/new A=1; g on $L/new VJ_PROBE=1
 c(){ [ -s $L/$k.$1 ] && [ -s $L/$k.$1.buf ] && cmp -s $L/$k.$1 $L/$k.$2 && cmp -s $L/$k.$1.buf $L/$k.$2.buf && echo identical || echo DIFFERENT; }
 echo "$k base/off $(c base off) off/on $(c off on) lines=$(wc -l < $L/$k.on) $(grep -h ^PROBE $L/$k.on.out)"; rm -f $L/$k.*; }
export -f one
for p in 1200 1047744; do for m in 1 6; do a=0x20005f5b5ffa; b=0x476228125f5b5ffa; [ $m = 1 ] && a=0x2000df597ffa b=0x7422000df597ffa; echo $p $m $a staging; echo $p $m $b ship; done; done | xargs -P1 -L1 bash -c 'one $0 $1 $2 $3' | sort -V; echo LISTSDONE
