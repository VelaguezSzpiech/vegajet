#!/bin/bash
# simcount.sh   own copy of the simulator d6476e8ccf61 with ONE addition: it counts the 64-byte lines of the expert weights (args gate, up; rooms of 512 x 417792 bytes) that loads touch, bring into level 1, and bring from card memory. Times must stay equal to the original.
set -euo pipefail; S=/srv/dev/projects/irongate/sim; D=/srv/dev-bulk/builds/hy41/decode3/simcount; mkdir -p $D; cp -f $S/*.py $S/emu.cpp $S/fakekfd.cpp $S/fakekfd.so $S/fakehip.inc $S/VERSIONS $S/forecast $D/; rm -f $D/emu.so
python3 - $D <<'P'
import sys; D=sys.argv[1]; s=open(D+'/emu.cpp').read()
def one(a,b):
    global s; assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
one('struct Tw { u32 cu,','static u64 WL[2][2], WN[3]; static bool wt(u64 l) { return (l >= WL[0][0] && l < WL[0][1]) || (l >= WL[1][0] && l < WL[1][1]); }\nstruct Tw { u32 cu,')
one('const bool h = a.hit(ln[i]); here = a.now;','const bool h = a.hit(ln[i]); if (wt(ln[i])) { ++WN[0]; WN[1] += !h; } here = a.now;')
one('else { double& dram = dq[at(ln[i], NM, SH, HA)];','else { if (o.unit == U_LOAD && wt(ln[i])) ++WN[2]; double& dram = dq[at(ln[i], NM, SH, HA)];')
one('void emu_free(void* s)','const u64* emu_weight_lines() { return WN; }\nvoid emu_free(void* s)')
one('Job j; j.pr = (Prog*)prog;','for (int i = 0; i < 2; ++i) { u64 b; memcpy(&b, ka + 8 * i, 8); WL[i][0] = b >> 6; WL[i][1] = b ? (b + 512ull * 417792) >> 6 : 0; WN[i] = 0; } WN[2] = 0;\n    Job j; j.pr = (Prog*)prog;')
open(D+'/emu.cpp','w').write(s)
p=D+'/card.py'; s=open(p).read()
one("    soft.last = list(LIB.emu_soft()[:4])\n","    soft.last = list(LIB.emu_soft()[:4])\n    if timed and '_pre_' in name:\n        import sys; LIB.emu_weight_lines.restype = C.POINTER(C.c_uint64); print('LINES', name, *LIB.emu_weight_lines()[:3], '%.3f' % out[0], file=sys.stderr, flush=True)\n")
open(p,'w').write(s)
P
echo "copy in $D"
