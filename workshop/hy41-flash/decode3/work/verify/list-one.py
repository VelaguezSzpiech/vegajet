"""list-one.py K-LIST PLAIN-LIST OUT   K-LIST with the one-row lines of the plain step (v-gu53.txt: tails to the @mix site, waves with 32 early gate tiles, gate/up v52 and v53). Lines of kernels for several rows stay as they are."""
import sys
K=[l.split() for l in open(sys.argv[1])]; P={l.split()[1].split('<')[0]:l.split() for l in open(sys.argv[2])}; base=lambda l:l[1].split('<')[0]; have={base(l) for l in K}; changed=0; out=[]
names=have|set(P)
for l in K:
    p=P.get(base(l))
    if p and p!=l and base(l)!='vj_hy41_copy': changed+=1; print(' '.join(l),'->',' '.join(p)); l=p
    out.append(l)
out+=[p for n,p in P.items() if n not in have]
for l in out:
    for t in l[3].split(','): assert t in('-','self') or t in names,(l,t)
print(changed,'lines changed, new:',[n for n in P if n not in have]); open(sys.argv[3],'w').write('\n'.join(map(' '.join,out))+'\n')
