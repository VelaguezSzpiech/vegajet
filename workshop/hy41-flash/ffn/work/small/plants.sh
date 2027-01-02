#!/bin/bash
# plants.sh   five wrong kernels: the special cases of the probe must refuse each of them
W=/srv/dev-bulk/builds/hy41/ffn/smallw; S=/srv/dev-bulk/builds/hy41/ffn/small; H=/srv/dev/projects/hy41-flash; K=$S/ops/kernels; n=0; ok=1
one() { n=$((n+1)); python3 -I - $K/vj_hy41_prefill_small.hip $W/plant$n.hip "$2" "$3" <<'P' || exit 1
import sys
s=open(sys.argv[1]).read(); assert s.count(sys.argv[3])==1,(sys.argv[3],s.count(sys.argv[3])); open(sys.argv[2],'w').write(s.replace(sys.argv[3],sys.argv[4]))
P
rm -rf $W/pm$n; cp -r $W/probe/mod $W/pm$n; $H/heavy.sh bash $W/cc.sh $W/pm$n/vj_hy41_prefill_small.hsaco ../../../smallw/plant$n >/dev/null 2>&1
(cd $W/pm$n; rm SHA256SUMS; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
$H/ffn/work/small/replay_probe.sh cases $W/plant$n.log $W/pm$n; /usr/bin/grep -q "^probe FAILED: other bits" $W/plant$n.log && echo "PASS refused: $1: $(/usr/bin/grep '^OUT' $W/plant$n.log)" || { ok=0; echo "FAIL not refused: $1"; tail -3 $W/plant$n.log; }; }
one "equal values: highest wave lane first" "(uint32_t)__builtin_ctzll(__builtin_amdgcn_uicmp(at, 8u, 36))" "63u - (uint32_t)__builtin_clzll(__builtin_amdgcn_uicmp(at, 8u, 36))"
one "equal values: highest of a lane first" "for (int i = 7; i >= 0; --i) { const bool is" "for (int i = 0; i < 8; ++i) { const bool is"
one "no mark behind five to seven tokens" "for (uint32_t s = rem; s < 8u; ++s)" "for (uint32_t s = rem + 1u; s < 8u; ++s)"
one "raw rows: one row too many at the end of a text" "if (m < rn && m + 64u >= rn)" "if (m <= rn && m + 64u >= rn)"
one "last bit of one position in the pool key" "for (int q = 0; q < 4; ++q) s[o] += v[i][q] * x[q];" "for (int q = 3; q >= 0; --q) s[o] += v[i][q] * x[q];"
[ $ok = 1 ] && echo "PLANTS PASS" || echo "PLANTS FAIL"
