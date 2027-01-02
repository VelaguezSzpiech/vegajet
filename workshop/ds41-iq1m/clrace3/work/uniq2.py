import pickle,collections as C,statistics as S
P=pickle.load(open('tmp/routes.pkl','rb'))
rows={}
for q in P:
    if q['n']==1: rows[q['p']]=[q['e'][l][0] for l in range(40)]
six=[q for q in P if q['n']==6 and all(None not in e for e in q['e'])]
def stat(groups,name):
    d=[];h=C.Counter();per=C.defaultdict(list)
    for g in groups:
        for l in range(40):
            c=C.Counter(x for r in g for x in r[l]); d.append(len(c)); per[l].append(len(c))
            for v in c.values(): h[v]+=1
    t=sum(h.values()); d.sort()
    print(name,'passes',len(groups),'different experts per layer: mean %.1f p10 %d median %d p90 %d max %d;'%(S.mean(d),d[len(d)//10],d[len(d)//2],d[len(d)*9//10],d[-1]),'rows per expert',{k:round(100*h[k]/t) for k in sorted(h)},'%%, mean %.2f'%(sum(k*v for k,v in h.items())/t), 'layers min/max mean %.1f %.1f'%(min(map(S.mean,per.values())),max(map(S.mean,per.values()))))
    return per
stat([[[q['e'][l][r] for l in range(40)] for r in range(6)] for q in six],'reading, 6 rows')
for m in (1,2,3,4,5,6):
    ps=[p for p in rows if all(p+i in rows for i in range(m))]
    per=stat([[rows[p+i] for i in range(m)] for p in ps],'true words %d rows'%m)
