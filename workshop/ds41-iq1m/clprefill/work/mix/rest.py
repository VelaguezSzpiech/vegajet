"""Further launches to join: Down of a wave (five launches), shared expert (two strips per layer). Per card, ms per prompt, from the trace."""
from collections import defaultdict
fit={}
for l in open('scr/launch-ends.log'):
    if 'T =' in l: x=l.split();fit.setdefault((x[0],x[2]),float(l.split('T =')[1].split('+')[0])/1e3)
for card in '012':
    R=[]
    for l in open('joint23.tsv'):
        x=l.split('\t')
        if x[0]=='P' and x[2]==card: R.append((int(x[10])/25e3,int(x[11])/25e3,x[4].split('@')[0].replace('vj_ds41_tile_',''),x[5],int(x[6])))
    R.sort();down=0;q=[];w=[]
    for i,r in enumerate(R):
        if r[2].startswith('dn_') and 'q5k' not in r[2]:
            w.append(max(0,fit.get((r[2],r[3]),0)))
        elif w: down+=sum(w)-max(w);w=[]
        if r[2]=='gu_q5k_k16': q.append(i)
    first=q[0::2];second=q[1::2];idle=save=add=0
    for a,b in zip(first,second):
        e=next(k for k in range(a,len(R)) if R[k][2]=='dn_q5k_k16')
        n=R[a][4];work=(R[a][1]-R[a][0]-.386)+(R[e][1]-R[e][0]-.048)   # what would move behind the router
        gap=sum(max(0,R[k+1][0]-R[k][1]) for k in range(e,b))           # card empty between the two strips
        idle+=gap;save+=.386+.048;add+=work
    print('card',card,'Down: ends beyond the longest of a wave %.1f ms | shared expert: joining saves %.1f, moves %.1f ms of work behind the router; card empty between the strips now %.1f ms'%(down,save,add,idle))
