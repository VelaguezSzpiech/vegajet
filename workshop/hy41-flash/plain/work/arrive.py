"""arrive.py LOG  per half: arrival of each card at the site (sum of the parts since the last site, stamps), site time per card, end; which card is last, what the last one spends"""
import re,sys,collections,statistics as st
b=collections.defaultdict(dict)
for l in open(sys.argv[1],errors='replace'):
    m=re.match(r'MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+)',l)
    if m: b[int(m[1]),m[2]][int(m[3])]=float(m[4])
A={'q_a+kv_a+index_k','q_a+kv_a','q_b+k_b+norm','attend+gate+index_store','attend+gate','values','out'}
F={'ffn_in','expert_gate/up','expert_down','ffn_out'}
sp=lambda l:l==0 or l%4==1
for name,parts,site in (('attention half',A,'site_ffn'),('ffn half',F,'site_attn')):
    for kind,S in (('window',lambda l:not sp(l)),('sparse',sp)):
        last=collections.Counter(); w=[]; own=[]; lead=[]; rows=[]
        for l in range(0,42):
            if not S(l) or (l,site) not in b or (name=='ffn half' and (l==0 or l in(1,11,21,31))): continue
            t=[sum(b[l,p].get(c,0) for p in parts if (l,p) in b) for c in range(3)]; s=[b[l,site][c] for c in range(3)]
            k=max(range(3),key=lambda c:t[c]); last[k]+=1; own.append(s[k]); w.append([max(t)-x for x in t]); rows.append([t[c]+s[c] for c in range(3)])
        if own: print(f'{name:15s}{kind:7s} n {len(own):2d} last to arrive {dict(last)} | arrives before the last, cards 0/1/2: '+' '.join('%.2f'%st.mean(x[c] for x in w) for c in range(3))+' | site of the last card %.2f (sum %.0f) | arrival+site per card '%(st.mean(own),sum(own))+' '.join('%.2f'%st.mean(r[c] for r in rows) for c in range(3)))
