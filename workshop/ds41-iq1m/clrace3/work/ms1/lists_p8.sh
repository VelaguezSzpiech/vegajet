# lists_p8.sh : launch lists of one decode step with VJ_IQ_DENSE_P8=1 (the stack default) against the p8 arm of =3 (the form that ran on the cards), and against =3 without densep8 (must differ)
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; D=$T/dec3b; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; S=$Z/stack1; L=$Z/stack1b/l; mkdir -p $L; export TMPDIR=$Z/tmp; cd $S
nice taskset -c 0-8,12-20 g++ -std=c++17 -O1 -fopenmp -fno-access-control -I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm tests/test_spec_masks.cpp $D/list/backend.o $Z/stack1g/list/rest.a -o $L/new -lpthread -ldl 2>&1 | grep -E " error|undefined"
P8M1=$(printf %#x $((0x7422000df597ffa|(1<<63)))); P8M6=$(printf %#x $((0x476228125f5b5ffa|(1<<63))))
E="VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 VJ_FLOW_OPT=0x20005f5b5ffa"
for p in 1200 12480 262336 1047744; do for m in 1 2 3 4 5 6; do
 g(){ n=$1; shift; env $E "$@" timeout 400 nice taskset -c 0-8,12-20 setarch -R $L/new $D/mod $L/$n $p $m > $L/$n.out 2>&1 || echo "$p $m $n FAILED $(tail -1 $L/$n.out | cut -c1-200)"; }
 g one VJ_IQ_DENSE_P8=1; g turn VJ_IQ_DENSE_P8=3 VJ_SPEC_OPT_M1=$P8M1 VJ_SPEC_OPT_M6=$P8M6; g normal VJ_IQ_DENSE_P8=0
 c(){ [ -s $L/$1 ] && cmp -s $L/$1 $L/$2 && cmp -s $L/$1.buf $L/$2.buf && echo byte-identical || echo different; }
 echo "$p $m: =1 against p8 arm of =3 $(c one turn), against normal $(c one normal), lines $(wc -l < $L/one)"; done; done; rm -rf $L; echo LISTSDONE
