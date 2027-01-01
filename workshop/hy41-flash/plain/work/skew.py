import re,sys
import statistics as st
for f in sys.argv[1:]:
    b={}
    for l in open(f,errors='replace'):
        m=re.match(r'MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+)',l)
        if m: b.setdefault(int(m[1]),{}).setdefault(m[2],{})[int(m[3])]=float(m[4])
    print('==',f)
    sp=lambda l:l==0 or l%4==1
    A=['q_a+kv_a','q_a+kv_a+index_k','q_b+k_b+norm','attend+gate','attend+gate+index_store','values','out']
    F=['ffn_first','ffn_in','expert_gate/up','expert_down','ffn_out']
    tot={}
    for nm,S in (('window',[l for l in range(1,42) if not sp(l)]),('sparse',[l for l in range(1,42) if sp(l)])):
        for part in A+F+['site_ffn','site_attn','close']:
            r=[b[l][part] for l in S if part in b[l]]
            if r: print('  %s %-24s n %2d  '%(nm,part,len(r)),' '.join('%6.2f'%st.mean(x[c] for x in r) for c in range(3)))
        for half,P in (('attention',A),('ffn',F)):
            R=[[sum(b[l][p][c] for p in P if p in b[l]) for c in range(3)] for l in S]
            g=[max(x)-sum(x)/3 for x in R]
            tot[nm,half]=sum(g); print('  %s %s half: mean %s | slowest less mean %.2f us a layer, %d layers, %.0f us a step; slowest is card'%(nm,half,' '.join('%.2f'%st.mean(x[c] for x in R) for c in range(3)),st.mean(g),len(g),sum(g)),[sum(x.index(max(x))==c for x in R) for c in range(3)])
            noise=[st.pstdev(x[c]-sum(x)/3 for x in R) for c in range(3)]; print('     spread over layers',['%.2f'%v for v in noise])
    print('  bound, perfect balance:',{k:round(v) for k,v in tot.items()},round(sum(tot.values())))
