"""Share of right words at draft place 1..5 from step logs. depth-5 arms check all five words every step (no selection); the 'free' arms check only what the rule offered (selection)."""
import re,glob; from collections import defaultdict
def cond(S): # S: (offered,right) -> right at place j given place j checked and all before right
    o=[]
    for j in range(5):
        n=sum(a>j and r>=j for a,r in S); h=sum(a>j and r>j for a,r in S); o.append(f'{h/n:.2f} ({n})' if n>=10 else '-')
    return ' '.join(o)
print('all five always checked (IQ1_S on the cards):'); D=defaultdict(list)
for f in sorted(glob.glob('/srv/dev/projects/ds41-iq1m/*/work/cards/*.log')):
    t=open(f,errors='replace').read()
    for arm,p,s,r,k in re.findall(r'SPEC STEP (dspark-depth-5\S*) (\S+) s=(\d+) rows=(\d) keep=(\d)',t):
        if r=='6' and 'oldbody' not in arm: D[p].append((5,int(k)-1))
for p,S in sorted(D.items()): print(f'  {p:12} {len(S):4} steps  words/step {1+sum(r for _,r in S)/len(S):.2f}  place 1-5: {cond(S)}')
print('only what the rule offered (whole stack, new default; higher than unselected):'); D=defaultdict(list); N=defaultdict(int)
for f in ('scoresh_stack','scoresh_on','score1m_stack','score1m_on','comb12_a','comb12_b','comb1m_a','comb1m_b'):
    for a,p,r,k in re.findall(r'SPEC STEP (dspark-lazy\S*) (\S+) s=\d+ rows=(\d) keep=(\d)',open(f'../cards/{f}.log',errors='replace').read()):
        N[p]+=1
        if r!='1': D[p].append((int(r)-1,int(k)-1))
for p,S in sorted(D.items()): print(f'  {p:14} offered in {len(S)}/{N[p]} steps = {len(S)/N[p]:.0%}  place 1-5: {cond(S)}  | word 1 offered AND right: {sum(r>0 for _,r in S)/N[p]:.2f} of steps')
