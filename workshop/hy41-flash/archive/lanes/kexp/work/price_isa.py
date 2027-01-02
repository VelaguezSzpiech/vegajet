# Derived lower bounds; no device access. Hot loops are unrolled twice.
from pathlib import Path
import collections,re
base=Path('/srv/dev-bulk/builds/hy41/kexp/hs')
for arm in ['c1','p1']:
    for op in ['gu','down']:
        for f,bb in [(23,136),(21,110)]:
            t=(base/arm/(op+str(f)+'.isa')).read_text(); start=t.index('s_barrier'); t=t[start:t.index('s_branch 65',start)]
            ins=re.findall(r'^\s*(\w+)',t,re.M);assert ins.count('v_dot2_f32_f16')==32
            count=collections.Counter(w.split('_')[0] for w in ins)
            n=16*(512*12 if op=='gu' else 1536*2)
            # Locked spec 1.725 GHz x 3840 lanes, no bubbles or conflict stalls, one issue per lane/cycle.
            v=count['v']/2; us=n*16*v/(1725*3840); read=n*bb/840000
            print(f'DERIVED {arm} {op}{f} hot VALU={v:g}/16, LDS={count["ds"]/2:g}/16, global={count["global"]/2:g}/16; issue {us:.2f} us, read {read:.2f} us, allowance {read*1725*3840/(n*16):.1f} VALU/16 at read floor')
