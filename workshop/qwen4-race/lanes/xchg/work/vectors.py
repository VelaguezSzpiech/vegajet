import sys,glob,numpy as np
sys.path.insert(0,'../../claude/src/tools/qwen4');import q4_gguf
p=glob.glob('/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit/*.gguf')[0];t=q4_gguf.read(p)[2]
rng=np.random.default_rng(16); x=np.zeros((3,96,2048),dtype='<f4')
for j,(name,widths) in enumerate([('ssm_out',[1280,1536,1280]),('attn_output',[2048,0,2048]),('ffn_down_shexp',[160,192,160])]):
 for b in range(4):
  l=8*b+(3 if j==1 else 0); a=t[f'blk.{l}.{name}.weight']; assert a['type']=='Q8_0' and sum(widths)==a['dims'][0]
  w=np.fromfile(p,dtype=[('d','<f2'),('q','i1',32)],count=a['bytes']//34,offset=a['offset']); w=(w['d'][:,None].astype('f')*w['q']).reshape(2048,-1)
  s=np.linalg.norm(w,axis=1); print(name,l,'peak',s.argmax(),'ratio',round(s.max()/np.median(s),2))
  start=0
  for r,n in enumerate(widths):
   z=rng.standard_normal((8,n)).astype('f')*np.exp(rng.normal(0,.6,(8,1)))
   x[r,24*b+j:24*(b+1):3]=z@w[:,start:start+n].T; start+=n
x.tofile('work/tmp/vectors')
