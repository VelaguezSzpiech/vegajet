"""Waves of routed experts in the trace, per card: format, big (more than 120 jobs of 16) or not, count, ms of the five launches, ms on average."""
from collections import defaultdict
for card in '012':
    W=[];cur={}
    for l in open('joint23.tsv'):
        x=l.split('\t')
        if x[0]!='P' or x[2]!=card:continue
        n=x[4].split('@')[0].replace('vj_ds41_tile_','')
        if n.startswith('gu_') and 'q5k' not in n: cur['f']=n.rsplit('_k',1)[0];cur[int(n.rsplit('_k',1)[1].split('_')[0])]=(int(x[6]),(int(x[11])-int(x[10]))/25)
        elif cur: W.append(cur);cur={}
    S=defaultdict(list)
    for w in W:
        a=w.get(16,(0,0))[0];S[w['f'],'big' if a>120 else 'mid' if a>40 else 'small'].append((sum(v[1] for k,v in w.items() if k!='f'),[w.get(k,(0,))[0] for k in(16,8,4,2,1)]))
    for k,v in sorted(S.items()):
        m=[sum(q[1][i] for q in v)/len(v) for i in range(5)]
        print(card,*k,'waves',len(v),'sum %.1f ms mean %.0f us'%(sum(q[0] for q in v)/1e3,sum(q[0] for q in v)/len(v)),'jobs '+'/'.join('%.0f'%q for q in m))
