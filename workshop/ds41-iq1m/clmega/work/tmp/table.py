import sys,re
from collections import Counter,defaultdict
sys.path.insert(0,'../../clmri/src/tools'); import vj_step_budget as b
from pathlib import Path
D=Path('../../gate/math_engine/catalogs/critpath'); C=[(16,1),(16,6),(1200,1),(1200,6)]
R=defaultdict(dict); top={}
for c in C:
    f=D/f'pos{c[0]}_m{c[1]}.txt'; t=Counter()
    names=Counter()
    for us,l in re.findall(r'^\s*([\d.]+) us\s+[\d.]+%\s+(.+)$',f.read_text(),re.M):
        us=float(us); w=l.split()
        if l.startswith('parallel launch'): k='overlap'; n=l
        elif w[0]=='flag': k='wait'; n=l
        elif w[0]=='gap' : k='rest'; n=l
        elif w[0]=='host:': k='host'; n=l
        else:
            s=w[2]; n=' '.join(w[2:])
            k=next(k for k,p in b.GROUPS.items() if s.startswith(p))
            if k=='copy/pub/wait': k='copy'
            if k=='CSA/rest': k='csa' if s.startswith(('csa','compress','idx','wave')) else 'rest'
        t[k]+=us; names[k,n]+=us
    for k,v in t.items(): R[k][c]=v
    R['total'][c]=sum(t.values()); top[c]=names
for k in R: print(k,*(round(R[k].get(c,0)) for c in C))
for k in ['dense','GU','Down','state','host','router','copy','wait','csa','rest','overlap']:
    print('--',k)
    for c in C: print('  ',c,'; '.join(f'{n} {v:.0f}' for (kk,n),v in top[c].most_common() if kk==k and v>90))
