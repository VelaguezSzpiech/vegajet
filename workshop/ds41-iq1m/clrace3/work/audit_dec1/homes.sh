#!/bin/bash
# homes.sh: the recorder of rec.sh once more, with the '# mem' lines (which card an address lies in) that path_check.py needs; then path_check on every list. Own copies only.
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; C=/srv/dev-bulk/builds/ds41-iq1m-clprefill; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; A=$Z/audit_dec1; L=$A/l; H=$A/h; mkdir -p $H; export TMPDIR=$Z/tmp L H T C; G=$T/gbuild-ship/generated; S=$A/src
p(){ python3 -I - "$1" "$2" <<'P'
import sys
s=open(sys.argv[1]).read()
def r(a,b):
    global s; assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
r('bool Device::alloc_vram(size_t r, uint64_t n, uint32_t, KfdBuffer& b, bool all) { b = {}; b.va = g_next = (g_next + 0x1fffff) & ~0x1fffffull; b.size = n; b.handle = 1;','struct AuHome{uint64_t a,b;int c;}; static std::vector<AuHome> au_homes;\nbool Device::alloc_vram(size_t r, uint64_t n, uint32_t, KfdBuffer& b, bool all) { b = {}; b.va = g_next = (g_next + 0x1fffff) & ~0x1fffffull; b.size = n; b.handle = 1; au_homes.push_back({b.va,b.va+n,int(r)});')
r('KfdBuffer& b) { return map_shared(r, n, b, false); }','KfdBuffer& b) { if (!map_shared(r, n, b, false)) return false; au_homes.push_back({b.va,b.va+n,int(r)}); return true; }')
r('KfdBuffer& b) { return map_shared(r, n, b, true); }','KfdBuffer& b) { if (!map_shared(r, n, b, true)) return false; au_homes.push_back({b.va,b.va+n,3}); return true; }')
i=s.index('        std::fclose(rec::out); std::fclose(rec::buf_out);')
ns='vegajet::kfd::' if 'vegajet::kfd' in s else 'kfd::'
s=s[:i]+'        for (auto& h : '+ns+'au_homes) std::fprintf(rec::out, "# mem %s %llx-%llx\\n", h.c==3?"host":("m"+std::to_string(h.c)).c_str(), (unsigned long long)h.a, (unsigned long long)h.b);\n'+s[i:]
open(sys.argv[2],'w').write(s)
P
}
p $S/tests/test_iq_long_chain.cpp $H/cand.cpp; p $C/merge/tests/test_iq_long_chain.cpp $H/stag.cpp
r(){ g++ ${6-} -std=c++17 -O1 -g -fopenmp -fno-access-control -I$2 -I$1 -I$1/include -I$1/tools -I/usr/include/libdrm -o $H/$5 $3 $4 -lpthread -ldl 2>&1 | grep -E " error|undefined" | head -3; }
r $C/merge $C/gbuild-m/generated $H/stag.cpp "$C/m2/list/backend.o $C/m2/list/rest.a" stag & r $S $G $H/stag.cpp "$L/b1.o $L/o1.a" cand_s & r $S $G $H/cand.cpp "$L/b1.o $L/o1.a" cand &
r $S $G $H/cand.cpp $L/o3.a cand3 & r $C/st-slots $Z/gbuild/generated $H/cand.cpp $C/draft8/t/rest.a draft8 -DVJ_OLD_RUNTIME & wait
one(){ p=$1; m=$2; k=$p.$m; s=$3; b=$4; mods=$5; mask=$6; p8=${7-}; f=$H/$k.$s.$b.tsv
 env ${p8:+VJ_IQ_DENSE_P8=$p8} VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 timeout 400 setarch -R $H/$b $mods $f $p $m $mask >/dev/null 2>$f.err || echo "$k $s $b rc=$?"
 nice python3 -I $T/dec1/tests/path_check.py $f > $f.path 2>&1; echo "$k $s $b: $(tail -1 $f.path) md5 $(sed 's/first at.*//' $f.path | md5sum | cut -c1-8)"; }
export -f one; M=$T/dec1b/mod
for k in "1200 1" "1047744 1" "1200 6" "1047744 6"; do set -- $k; if [ $2 = 1 ]; then live=0x2000df597ffa; ship=$((0x7422000df597ffa)); comb=$((0x7022000df597ffa|0x8060000000000000)); else live=0x20005f5b5ffa; ship=$((0x476228125f5b5ffa)); comb=$((0x70220005f5b5ffa|0xc060081200000000)); fi
 [ $2 = 6 ] && [ $1 = 1200 ] && { ship=$((ship&~(1<<53))); comb=$((comb&~(1<<53))); }; live=$((live))
 echo "$k live stag $C/m2/mods $live"; echo "$k live cand_s $M $live"; echo "$k ship cand $M $ship"; echo "$k comb draft8 $C/draft8/mod $comb 3"; echo "$k comb cand3 $M $comb 3"; done | xargs -P9 -L1 bash -c 'one "$@"' _
echo HOMESDONE
