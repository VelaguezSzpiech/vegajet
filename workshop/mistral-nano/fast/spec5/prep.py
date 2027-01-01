"""Generate reproducible native readout captures from the disjoint export."""
import torch, json, os, numpy as np,sys,hashlib,collections
from pathlib import Path
w=Path(__file__).absolute().parent;b=w.parent
base=Path(os.environ['DQ'])/'track1'
d=base.parent/'track5'
assert os.environ['VJ_ALLOW_GPU']=='0'
d.mkdir(exist_ok=True,mode=0o700)
assert not list(d.glob('*.cap'))
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save_ids(name,x):
 v=np.array(x,'<i4')
 assert v.ndim==1 and len(v) and v.min()>=0 and v.max()<262144
 p=d/(name+'.ids')
 if p.exists():assert p.read_bytes()==v.tobytes()
 else:p.write_bytes(v.tobytes())
def data(src):
 return np.fromfile(b/'bench'/(src+'.ids'),'<i4')
save_ids('continuation',data('continuation'))
rows=list(map(json.loads,(base/'manifest.jsonl').open()))
assert len({r['data_id']for r in rows})==27==len(rows)
assert collections.Counter(x['split']for x in rows)=={'train':18,'eval':9}
lines=[]; export=[];counts=collections.Counter()
for stop in (8192,249984,1047552):
 lines += [f'load {stop}','layers 15','suite original','transport q8','mass 0 0','low 3523','variant capture stock 16384 3938']
 for item in sorted(rows,key=lambda x:x['data_id']):
  key=item['data_id'];s,name=key.split('-',1)
  if int(s)!=stop:continue
  assert name in {w+c for w in ('','answer-','public-') for c in ('code','prose','edit')}
  expect='eval'if name.endswith('edit')else 'train'
  assert item['split']==expect
  src=base/item['file'];pt=torch.load(src,map_location='cpu',weights_only=True)
  md=pt['metadata'];x=pt['input_ids'].numpy()
  assert len(x)==item['seq_len'] and x.ndim==1 and len(x)>255
  anchors=x[-255:]
  q=x[:-255]
  assert np.array_equal(q,data(name+'.1')),(key,len(q),len(data(name+'.1')))
  assert all(md['hashes'][t+'_sha256']==sha(b/'bench'/(key+'.'+t))for t in ('taps','mtp'))
  assert np.array_equal(anchors,md['mtp']['anchor_tokens'])
  assert np.array_equal(md['mtp']['abs_positions'], stop+len(q)+np.arange(255))
  n=next((i for i,u in enumerate(anchors)if u==2),255)
  assert n>0 and len(q)+n+3<=1024
  save_ids(name+'.1',q);save_ids(key+'.anchor',anchors[:n])
  for scale in ([0,.85] if 34 in anchors[:n] else [0]):
   stream='think' if scale else 'base'
   lines += [f'concise {scale} 0',f's5capture {name} 1 3 {n} 0']
   counts[expect+'_'+stream]+=n
   export.append(dict(id=key,split=expect,rows=n,tail=len(q),stop=stop,scale=scale,capture=f'{key}.{stream}.cap',
                      source=item['file'],source_sha256=sha(src),anchors_sha256=sha(d/(key+'.anchor.ids'))))
assert len([r for r in export if not r['scale']])==27 and counts['train_think']>0 and counts['eval_think']>0
assert not torch.cuda.is_initialized()
(d/'capture.plan').write_text('\n'.join(lines)+'\n')
(d/'paired.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in export))
print('27 verified histories, supervised anchors',counts,'streams',len(export),'estimated bytes',sum(counts.values())*(3*3072*4+552))
