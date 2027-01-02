"""What the r64 kernels save on the measured step of mega12 (queue order as measured). Ratios: simulator new/old per shape."""
import sys,statistics as st
sys.path.insert(0,'../../../clmega/work')
import os; os.chdir('../../../clmega/work')
T='traces/mega12-trace-p1200.tsv'; sys.argv=['dag',T,'1','0']
src=open('dag.py').read().split('def main():')[0]; exec(src)
R={'q_b':(16.73/23.02,13.4/18.04),'o_a':(14.46/17.19,11.8/13.55),'o_b':(16.56/20.49,13.0/17.07),'head':(167/210.,)*2}
out={}
for x in res:
    N,dep,pure,role,Q,TT,first,ht,by=build(x); al=lambda q,i:True
    base=span(N,dep,pure,Q,first,al)[0]+ht
    kind={}
    for r in (0,1,2):
        for l in range(40):
            d=[k for k in by[r,l,'chain'] if k.n.startswith('dense_q5k_row1')]
            for k in d:
                if role.get(k)=='q_b': kind[k]='q_b'
            i=[k for k in d if role.get(k)=='o_a o_b post']
            if len(i)==2: kind[i[0]]='o_a'; kind[i[1]]='o_b'
    for k in N:
        if k.n.startswith('dense_q5k_row1') and k not in kind and pure[k]>200: kind[k]='head'
    def go(sel):
        p={k:(v*R[kind[k]][1 if k.r==1 else 0] if kind.get(k) in sel else v) for k,v in pure.items()}
        return span(N,dep,p,Q,first,al)[0]+ht
    for n,s in dict(measured=None,base=[],q_b=['q_b'],o_a=['o_a'],o_b=['o_b'],attention=['q_b','o_a','o_b'],head=['head'],all=list(R)).items():
        out.setdefault(n,[]).append(TT if s is None else go(s))
    out.setdefault('count',[]).append(len(kind))
b=st.median(out['base'])
for n,v in out.items(): print(f'{n:10} {st.median(v):9.1f}  {st.median(v)-b:+8.1f}')
