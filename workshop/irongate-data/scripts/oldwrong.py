# kernels whose values the version b7528db12e72 got wrong without a word: sign flags on v_cndmask/v_mov/v_cvt_f32_f16 |x|, clamp on integers and mix
import sys,glob; sys.path.insert(0,'/srv/dev/projects/irongate/simdev'); import isa
from collections import defaultdict
import importlib.util, numpy as np, re
# both dpp maps, taken as source text so that no simulator library is loaded
def grab(p):
    t=open(p).read(); a=t.index('def dpp_map(m):'); b=t.index('def swizzle(text):'); d={'np':np}; exec(t[a:b],d); return d['dpp_map']
OLD,NEW=grab(sys.argv.pop(1)),grab('/srv/dev/projects/irongate/simdev/card.py')
for f in sys.argv[1:]:
    c=isa.Code(f); st=sorted((c.at[c.start[n]],n) for n in c.kd); hit=defaultdict(int)
    for k,i in enumerate(c.ins):
        b,m,a=i.base,i.mods,i.a
        if b[0]!='v': continue
        if any(k2.startswith(('row_','wave_','quad_')) and k2!='row_mask' for k2 in m):
            o,n_=np.asarray(OLD(m)),np.asarray(NEW(m))
            if not np.array_equal(o,n_): hit[[n for s,n in st if s<=k][-1], 'dpp']+=1
        fl=any(x[3] or x[4] is True for x in a[1:]); isf=b.endswith('f32')
        if fl and b in('v_cndmask_b32','v_mov_b32') or b=='v_cvt_f32_f16' and any(x[4] is True for x in a[1:]) or 'clamp' in m and (not isf or b=='v_fma_mix_f32'):
            hit[[n for s,n in st if s<=k][-1], b+(' clamp' if 'clamp' in m else ' sign')]+=1
    for (n,b),z in hit.items(): print(f.split('/')[-1],n,b,z)
