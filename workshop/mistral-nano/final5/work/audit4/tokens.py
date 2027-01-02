import glob,struct,json,collections
from pathlib import Path
w=Path('../../../final4/work'); f=open(glob.glob('/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf')[0],'rb');
def get(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def string():return f.read(get('Q'))
def read(t):
 if t==8:return string()
 if t==9:
  tp=get('I');return [read(tp) for _ in range(get('Q'))]
 return get('BbHhIif?xxQqd'[t])
print(f.read(4),get('I'));nt,nk=get('Q'),get('Q');print(nt,nk)
for i in range(nk):
 k=string(); t=get('I');v=read(t)
 if k==b'tokenizer.ggml.tokens': vocab=v;print(vocab[1000:1015],vocab[1500:1510]);
 if k in [b'tokenizer.ggml.model',b'tokenizer.ggml.pre',b'general.name']:print(k,v)
for i in range(nt):
 k=string();shape=[get('Q') for _ in range(get('I'))];t=get('I');at=get('Q');
 if k in [b'output.weight',b'token_embd.weight']:print(k,shape,t,at);out=at if k==b'output.weight' else 0
print(f.tell());
texts={p.stem:list(map(int,p.read_text().split())) for p in (w/'nll').glob('*.ids')}
for name,ids in texts.items():
 s=b''.join(vocab[j] for j in ids);print(name,len(ids),s[:400],s[len(s)//2:len(s)//2+100],s[-160:]);
 grams=lambda a:set(zip(*(a[i:] for i in range(10))))
 print('unique 10grams',len(grams(ids)),'shared 10grams',[(k,len(grams(ids)&grams(a))) for k,a in texts.items() if k!=name]);
for line in open(w/'nll2.jsonl'):
 o=json.loads(line);ids=o.pop('ids');print(o,len(ids),ids==texts['long'])
