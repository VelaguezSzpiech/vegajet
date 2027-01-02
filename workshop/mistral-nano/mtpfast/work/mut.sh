#!/bin/bash
# mutations of the fast kernels that the CPU comparison must notice
S=/tmp/claude-1000/s/199020028731/scratchpad/mut; R=/srv/dev-bulk/builds/m5n/mtpfast/src
one() { n=$1; f=$2; a=$3; b=$4; mkdir -p $S/$n; cp -r $R/ops $R/core $R/tests $R/tools $S/$n/
python3 - "$S/$n/$f" "$a" "$b" <<'P'
import sys
p,a,b=sys.argv[1:]; s=open(p).read(); assert a in s,a; open(p,'w').write(s.replace(a,b,1))
P
sed -i 's/^for c in .*; do "\$w/for c in "2 13 2" "0 0 0"; do "$w/' $S/$n/tests/m5n_fast_emu/run.sh
echo "== $n"; $S/$n/tests/m5n_fast_emu/run.sh $S/$n/w 2>&1 | grep -E "FAIL|comparisons" | head -6; rm -rf $S/$n; }
one router_order ops/kernels/m5n/vj_m5n_gemv_m_body.hiph "s + p1 + p2 + p3" "s + p3 + p2 + p1"
one expert_order ops/kernels/m5n/vj_m5n_moe_m_body.hiph "acc[t] += vjred::lane_xor<1u>(acc[t]);
        acc[t] += vjred::lane_xor<2u>(acc[t]);" "acc[t] += vjred::lane_xor<2u>(acc[t]);
        acc[t] += vjred::lane_xor<1u>(acc[t]);"
one rerank_order ops/kernels/m5n/vj_m5n_draft_head.hip "const uint32_t i = e * 64u + lane;
            acc = fmaf" "const uint32_t i = (2u - e) * 64u + lane;
            acc = fmaf"
