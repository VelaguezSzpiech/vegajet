import json,re,collections
t=json.load(open('tensors.json'))
agg=collections.OrderedDict()
for k,(d,s,n) in sorted(t.items()):
    if k.startswith('vision') or k.startswith('patch') or k.startswith('pre_mm'): continue
    g=re.sub(r'\.\d+\.','.N.',k)
    key=(g,d,tuple(s))
    a=agg.setdefault(key,[0,0]); a[0]+=1; a[1]+=n
for (g,d,s),(c,n) in agg.items(): print(c,g,d,list(s),n)
