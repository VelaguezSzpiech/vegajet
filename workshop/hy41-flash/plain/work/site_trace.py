"""site_trace.py LOG..   sites of a stamped trace: shortest card per site (exchange itself) and time of the other cards above it (skew), per site kind and layer type"""
import re,sys,collections,statistics as st
for f in sys.argv[1:]:
    b=collections.defaultdict(dict); order=[]
    for l in open(f,errors='replace'):
        m=re.match(r'MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+)',l)
        if m: b[int(m[1]),m[2]][int(m[3])]=float(m[4])
    print('==',f); ALL=0
    sp=lambda l:l==0 or l%4==1
    for part in ('site_ffn','site_attn','close','site_head'):
        for nm,S in (('window',lambda l:not sp(l)),('sparse',sp)):
            q=[[v[c] for c in range(3)] for (l,p),v in b.items() if p==part and S(l)]
            if not q: continue
            mn=[min(x) for x in q]; print('  %-10s %s n %2d  cards %s | shortest card: mean %.2f min %.2f max %.2f, sum %4.0f | mean of cards above shortest %.2f us, sum %3.0f | shortest is card %s'%(part,nm,len(q),' '.join('%.2f'%st.mean(x[c] for x in q) for c in range(3)),st.mean(mn),min(mn),max(mn),sum(mn),st.mean(sum(x)/3-min(x) for x in q),sum(sum(x)/3-min(x) for x in q),[sum(x.index(min(x))==c for x in q) for c in range(3)]))
    tiny=[(p,l,'%.2f'%st.mean(v.values())) for (l,p),v in b.items() if p in('act','begin','argmax','copy','inputs')]; print('  small launches',tiny)
