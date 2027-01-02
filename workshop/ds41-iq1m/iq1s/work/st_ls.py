import json,struct,sys,glob,collections,re
g=collections.OrderedDict()
for f in sorted(glob.glob('$MNT/e/models-test/deepseek-v4.1-flash-1214/model-0004[456]*.safetensors')):
    with open(f,'rb') as h: d=json.loads(h.read(struct.unpack('<Q',h.read(8))[0]))
    for k,v in d.items():
        if k=='__metadata__': continue
        n=re.sub(r'experts\.\d+','experts.N',k); s=v['data_offsets'][1]-v['data_offsets'][0]
        c=g.setdefault((n,v['dtype'],tuple(v['shape'])),[0,0]); c[0]+=1; c[1]+=s
for (n,t,s),(c,b) in g.items(): print(f'{n} {t} {s} x{c} {b/1e6:.1f}MB')
