import sys,os,io,contextlib,collections,math
trace='clmega/work/traces/mega12-trace-p1200.tsv'
# map global P index -> (name,groups)
gmap={}
for l in open(trace):
 t=l.rstrip().split('\t')
 if len(t)>=18 and t[0]=='P' and t[4]!='BARRIER':
  try:
   gx,gy,gz,wx,wy,wz=int(t[5]),int(t[6]),int(t[12]),int(t[7]),int(t[13]),int(t[14]); groups=math.ceil(gx/wx)*math.ceil(gy/wy)*math.ceil(gz/wz)
  except: continue
  gmap[int(t[3])]=(t[4].split('@')[0],groups)
src=open('clmri/src/tools/vj_step_crit.py').read()
def full(n):
 if n.startswith('kfd_memcpy'): return 'kfd_memcpy_u32'
 if n.startswith('vj_ds41_iq1m_'): n=n[len('vj_ds41_iq1m_'):]
 if n.endswith('_f32'): n=n[:-4]
 return 'vj_ds41_iq1m_'+n
for rows in (1,6):
 sys.argv=['x',trace,str(rows),'--top','0']; ns={}
 with contextlib.redirect_stdout(io.StringIO()): exec(compile(src,'vj_step_crit.py','exec'),ns)
 per={}; cnts={}
 for l in open(f'dsmoe/work/cold_sim135_m{rows}.txt'):
  p=l.split()
  if len(p)>=6 and (p[0].startswith('vj_') or p[0]=='kfd_memcpy_u32'):
   try: cnts[p[0]]=float(p[1]); per[p[0]]=float(p[4])/float(p[1])
   except: pass
 res=ns['res']; N=len(res); acc=collections.Counter(); tot=0
 for (T,A,perl,seg),M,marks,Q in res:
  # index Q by (rank, k.i)
  qm={(r,k.i):k for r,q in Q.items() for k in q if k.s is not None}
  for a,b,r,l,w in seg:
   if not w.startswith('kernel '): continue
   tag=w.split(' ',2)[2].replace(' [routed]',''); name=full(tag)
   if name not in per or name=='kfd_memcpy_u32' and False: continue
   # find k.s==a and k.r==r and name short match
   k=next((k for k in qm.values() if k.r==r and abs(k.s-a)<1e-6 and full(k.n.replace('_m6_f32','_m6').replace('_f32',''))==name), None)
   # fallback name match only
   if k is None:
    # Q k.r is set, k.i maps; find Q entry by matching k.n short
    short=tag.replace('vj_ds41_iq1m_','')
    k=next((k for k in qm.values() if k.r==r and k.n==short and abs(k.s-a)<1e-6),None)
   if k is None: continue
   gi=gmap.get(k.i)
   if gi is None: continue
   gn,groups=gi
   if groups!=1: continue
   acc[gn]+=1/N; tot+=per.get(name,0.0)/N if name in per else 0
   # add per launch
   acc[(gn,'loss')]+=per[name]/N
 print('=== rows',rows,'steps',N,'crit-path group1 fetch545-vs100 sum us/step',round(sum(v for k,v in acc.items() if isinstance(k,tuple)),2))
 for k,v in sorted(((k,v) for k,v in acc.items() if isinstance(k,str)), key=lambda kv:-acc[(kv[0],'loss')]):
  print(f' {k:34s} path cnt/step {v:6.2f} per-launch {per.get(k,0):5.2f} loss/step {acc[(k,"loss")]:6.2f}')
