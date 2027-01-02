#!/bin/bash
# cc.sh SRC OUTNAME FLAGS...  compile one kernel, print resources and the hot loop's instruction mix
cd /srv/dev/projects/ds41-iq1m/main/src; C=/opt/rocm-6.4.1; O=../work/step/row1; S=$1 N=$2; shift 2
TMPDIR=$PWD/../work/gtmp $C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I. -Iinclude "$@" -o $O/$N.b $S 2>&1 | head -20
$C/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$N.b --output=$O/$N.hsaco --unbundle && $C/lib/llvm/bin/llvm-objdump -d $O/$N.hsaco > $O/$N.s
$C/lib/llvm/bin/llvm-readelf --notes $O/$N.hsaco | grep -E '\.(name|vgpr_c|vgpr_s|private_seg|group_seg|max_flat)' | tr -s ' ' | tr '\n' ' '; echo
python3 - $O/$N.s <<'P'
import re,sys,collections
L=[]
for x in open(sys.argv[1]):
    m=re.match(r'\s+(\S+)\s?(.*?)\s*// ([0-9A-F]+):',x)
    if m: L.append((int(m[3],16),m[1],m[2]))
ad={a:i for i,(a,_,_) in enumerate(L)}
for i,(a,o,r) in enumerate(L):
    if o.startswith('s_cbranch') or o=='s_branch':
        d=int(r.split()[0]); d-=65536 if d>32767 else 0
        t=ad.get(a+4+4*d)
        if t is not None and t<i:
            c=collections.Counter(re.sub(r'_(e32|e64|sdwa|dpp)$','',q) for _,q,_ in L[t:i+1])
            print('loop',i-t+1,'instr, VALU',sum(n for q,n in c.items() if q[0]=='v'),dict(c.most_common(30)))
P
