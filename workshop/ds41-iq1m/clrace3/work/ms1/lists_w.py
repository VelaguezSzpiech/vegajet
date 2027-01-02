"""lists_w.py : stack1g against stack1w, 36 cases. Expected: the second step no longer uploads (and waits for) the weights; their buffer is the first copy; nothing else differs.
Compared: every launch with card, kernel, order, and all its memory spans as buffer:offset (.buf); the list by event and name without the one upload and its wait."""
import subprocess,os,re
Z='/srv/dev-bulk/builds/ds41-iq1m-clrace3'; L=Z+'/tmp/gw2'; M='/srv/dev-bulk/builds/ds41-iq1m-clctx/dec3b/mod'; ok=0; met=set()
for q in '01':
  for p in ('1200','262336','1047744'):
    for m in '123456':
      b={};n={}
      for w in 'GW':
        e={**os.environ,'VJ_FLOW_KA_VRAM':'pool','VJ_IQ_PLANAR':'0','VJ_IQ_PLANAR_Q1':'0','VJ_IQ_EXPERT_ORDER':'1','OMP_NUM_THREADS':'1','VJ_FLOW_OPT':'0x20005f5b5ffa','VJ_IQ_DENSE_P8':q}
        subprocess.run(['nice','taskset','-c','0-8,12-20','setarch','-R',f'{L}/{w}',M,f'{L}/l.{w}',p,m],env=e,cwd=Z+'/stack1',capture_output=True,check=True)
        b[w]=open(f'{L}/l.{w}.buf').read().split('\n'); n[w]=[tuple(x.split('\t')[:2]) for x in open(f'{L}/l.{w}').read().split('\n')]
      s={(x,y) for g,h in zip(b['G'],b['W']) for x,y in zip(re.findall(r'\w:(\d+):',g),re.findall(r'\w:(\d+):',h)) if x!=y}
      same=len(b['G'])==len(b['W'])>1000 and len(s)==1
      if same: x,y=next(iter(s)); same=[re.sub(rf'(\w):{x}:',rf'\1:{y}:',g) for g in b['G']]==b['W'] and not any(re.search(rf'\w:{x}:',h) for h in b['W'])
      names=n['G'][0]==('m0','upload') and n['G'][1]==('host','wait') and n['G'][2:]==n['W']
      ok+=same and names; met|=s
      if not(same and names): print(q,p,m,'DIFFERENT',s,same,names)
print(ok,'of 36 equal but for the one upload and its buffer',met)
