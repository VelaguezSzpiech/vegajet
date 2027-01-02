import json,struct,glob,re,collections,sys
out={}
for f in sorted(glob.glob('/srv/ai/work/mistral5-nano-src/consolidated-*.safetensors')):
    with open(f,'rb') as h:
        n=struct.unpack('<Q',h.read(8))[0]
        if not 0<n<200_000_000: print(f,'header not ready',n); continue
        b=h.read(n)
        try: j=json.loads(b)
        except Exception as e: print(f,'header incomplete'); continue
    j.pop('__metadata__',None)
    for k,v in j.items(): out[k]=(v['dtype'],v['shape'],v['data_offsets'][1]-v['data_offsets'][0])
    print(f,'ok',len(j))
json.dump(out,open('tensors.json','w'))
