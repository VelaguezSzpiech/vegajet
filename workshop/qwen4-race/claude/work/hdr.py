import json,struct,urllib.request,sys,re,math,collections
repo=sys.argv[1]; out=sys.argv[2]
idx=json.load(open('index.json'))
def rng(f,a,b):
    r=urllib.request.Request(f'https://huggingface.co/{repo}/resolve/main/{f}',headers={'Range':f'bytes={a}-{b}'})
    return urllib.request.urlopen(r,timeout=60).read()
T={}
for f in sorted(set(idx['weight_map'].values())):
    n=struct.unpack('<Q',rng(f,0,7))[0]; h=json.loads(rng(f,8,7+n)); h.pop('__metadata__',None)
    for k,v in h.items(): T[k]=[f,v['dtype'],v['shape'],v['data_offsets'][0]+8+n,v['data_offsets'][1]-v['data_offsets'][0]]
json.dump(T,open(out,'w'))
A=collections.OrderedDict()
for k,v in sorted(T.items()):
    if 'visual' in k: continue
    p=re.sub(r'\d+','N',k); a=A.setdefault((p,v[1],tuple(v[2])),[0,0]); a[0]+=1;a[1]+=math.prod(v[2])
for (p,d,s),(c,n) in A.items(): print(c,d,s,round(n/1e6,2),'M',p)
