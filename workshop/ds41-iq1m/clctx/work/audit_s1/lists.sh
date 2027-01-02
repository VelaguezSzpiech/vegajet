p=$1; m=$2; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; L=$T/audit_s1/l; E="VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 VJ_FLOW_OPT=0x20005f5b5ffa"
g(){ w=$1; n=$2; shift 2; env $E "$@" timeout 400 nice -n19 taskset -c 0-8,12-20 setarch -R $L/$w $T/dec3b/mod $L/$p.$m.$n $p $m >/dev/null 2>&1 || echo "$p $m $n FAILED"; }
g new a; g old b; g new c VJ_IQ_DENSE_P8=1; g old d VJ_IQ_DENSE_P8=1
c(){ [ -s $L/$p.$m.$1 ] && cmp -s $L/$p.$m.$1 $L/$p.$m.$2 && cmp -s $L/$p.$m.$1.buf $L/$p.$m.$2.buf && echo same || echo DIFFERENT; }
echo "$p $m: off against staging $(c a b), p8 against staging p8 $(c c d), off against p8 $(c a c), lines $(wc -l < $L/$p.$m.a)"
