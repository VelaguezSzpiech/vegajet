#!/bin/bash
# filler.sh LAYERS DENSE   does anything of the 38 text rows depend on the filler rows 38..63? And 64 rows at once against 32 + 6. Emulator, CPU only.
S=/srv/dev/projects/hy41-flash/prefill/src; R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/prefill/engine_v9/filler; mkdir -p $O/bulk; cd $S; set -e
CC="/opt/rocm-6.4.1/lib/llvm/bin/clang++ -std=c++20 -O1 -g0 -mf16c -mavx2 -w -Itests/hy41_emu -I. -Iops/kernels"
if [ "$1" = build ]; then $R/heavy.sh timeout 900 $CC -c tests/test_hy41_prefill_flow.cpp -o $O/flow.o; $R/heavy.sh timeout 900 $CC -c tests/hy41_step_emu_tu.cpp -o $O/step.o; $CC $O/flow.o $O/step.o -o $O/flow -fuse-ld=lld; echo built; exit; fi
r() { REAL=38 FILLER=$2 OUT=$O/$1.bin $R/heavy.sh timeout 1500 $O/flow $3 $4 $5 1 $6 $O/bulk 0 1; }
r a64 1 $1 64 1 $2; r b64 2 $1 64 1 $2; r a32 1 $1 32 2 $2
cmp $O/a64.bin $O/b64.bin && echo "PASS fillers 1 and 2: every byte of the 38 text rows equal ($(stat -c %s $O/a64.bin) bytes)"
python3 -B - $O/a64.bin $O/a32.bin $1 <<'P'
# 64 rows at once against 32 + 6. The files hold per batch: 16 ids per layer and row, x of the head; then caches, keys, last logits.
import sys, numpy as np
L=int(sys.argv[3]); a,b=(open(f,'rb').read() for f in sys.argv[1:3]); D=3072
def cut(d,rows):
    i=[];x=[];o=0
    for r in rows:
        i.append(np.frombuffer(d,'<u4',(L-1)*r*16,o).reshape(L-1,r,16)); o+=(L-1)*r*64; x.append(np.frombuffer(d,'<f4',r*D,o).reshape(r,D)); o+=r*D*4
    return np.sort(np.concatenate(i,1),2),np.concatenate(x),d[o:]
(i,x,r),(j,y,s)=cut(a,[38]),cut(b,[32,6]); assert len(r)==len(s),(len(r),len(s))
print('experts: %d of %d choices differ'%((i!=j).any(2).sum(),i.shape[0]*38)); d=np.linalg.norm(x-y,axis=1)/np.linalg.norm(y,axis=1); print('x of the head, relL2 per row: median %.2g largest %.2g (row %d)'%(np.median(d),d.max(),d.argmax()))
n=120832*4; u,v=np.frombuffer(r[-n:],'<f4').astype('f8'),np.frombuffer(s[-n:],'<f4').astype('f8'); print('last logits: relL2 %.2g, largest difference %.3g'%(np.linalg.norm(u-v)/np.linalg.norm(v),abs(u-v).max()))
P
