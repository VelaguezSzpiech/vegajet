import collections,numpy as np
T='/srv/dev-bulk/builds/hy41/decode3/engine_trace1/dump-trace64a/trace.txt'
B={};S=collections.defaultdict(list);L=collections.defaultdict(list)
for l in open(T):
    if l[0]=='B': q=l.split();B[int(q[1]),int(q[2])]=float(q[4])
    elif l[0]=='S': q=l.split();S[int(q[1]),int(q[2])].append((float(q[4]),float(q[5])))
    elif l[0]=='L': q=l.rstrip().split(' ',8);L[int(q[1]),int(q[2])].append((int(q[3]),int(q[4]),int(q[5]),int(q[6])/25,int(q[7])/25,*q[8].split('|',1)))
for r in (0,1,2):
    P=[p for k,p in B if k==r]
    print('pass',r,'segments',{len(S[r,p]) for p in P},'us a token: queue %.1f run %.1f all %.1f'%tuple(np.mean([(sum(x[0] for x in S[r,p]),sum(x[1] for x in S[r,p]),B[r,p]) for p in P],0)/64))
    print('   queue by segment',np.mean([[x[0] for x in S[r,p]] for p in P],0).round(0),'run',np.mean([[x[1] for x in S[r,p]] for p in P],0).round(0))
P=[p for k,p in B if k==1]
for c in range(3):
    ov=[]
    for p in P:
        for s,(q,run) in enumerate(S[1,p]):
            x=[y for y in L[p,c] if y[0]==s]; ov.append((s,run-(x[-1][4]-x[0][3]),len(x)))
    print('card',c,'run minus first-to-last stamp by segment',[(s,round(np.mean([o for q,o,n in ov if q==s])),[n for q,o,n in ov if q==s][0]) for s in sorted({q for q,_,_ in ov})])
for w in ('index store','plan','top 16','query norm','turn','shared act','gather','combine','index k','begin'):
    d=[(y[4]-y[3],y[2]) for p in P for y in L[p,0] if y[6]==w]
    print(w,len(d)/len(P),'median %.1f min %.1f max %.1f'%(np.median([x for x,_ in d]),min(d)[0],max(d)[0]))
