import pathlib,statistics as s,collections
p=pathlib.Path('../../main/work/t22/real22p'); pl={(a,b):d for a,b,c,d in [map(int,l.split()) for l in open(p.parent/'split22/use.place')]}; ts={(a,b):sum(1-pl[b,i] for i in c) for a,b,*c in [list(map(int,l.split())) for l in open(p/'all.trace')]};
for name,base,n in [l.split() for l in open(p/'segments')][2:]:
 rows=collections.defaultdict(list)
 for l in (p/(name+'.tsv')).read_text().splitlines()[1:]:
  if 'head' in l: continue
  a,b,*t=map(int,l.split()); d=ts[a+int(base),b];rows[d,bool(t[-2])].append((t[-3]+t[-4]-t[-1])/1000)
 print(name,[(k,len(v),round(s.mean(v),1)) for k,v in sorted(rows.items())])
