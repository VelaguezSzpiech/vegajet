#!/usr/bin/env python3
import json,sys,functools,hashlib
from pathlib import Path
sys.path[:0]=['../src/tools','/srv/dev/projects/irongate/sim'];import hy41_score_v2 as v2,isa,card
B=Path('/srv/dev-bulk/builds/hy41');E=B/'draft2/eng24';M=E/'mod';C=B/'astra2/scorev2';ver=card.version();assert ver=='d6476e8ccf61'
@functools.lru_cache(None)
def pub(obj,name):
 return v2.first_publish(isa.Code(str(M/(obj+'.hsaco'))),name)
def row(c,t,p):return {'counters':{k:c[k] for k in ('dram_b','l2_b','l1_b','alu','lds','ta')},'publication':p,'times':{'stock':t},'version':ver}
def saved(key,obj,name):
 f=C/(key+'.json')
 if not f.exists():
  a=card.Stored(str(C/(key+'.trace'))).play([{'dram':520.}])[0];f.write_text(json.dumps(a))
 c=json.loads(f.read_text());return row(c,c['us'],pub(obj,name))
def add(f,rank,w,a,b):
 pairs.setdefault(f,[]).append((rank,w,[a],[b]))
def draft(f):
 d=B/'astra3/v2b'/f;rs=[json.loads(line) for line in (d/'raw.jsonl').read_text().splitlines()];ps=json.loads((d/'pairs.json').read_text());assert len(rs)==2*len(ps)
 for i,p in enumerate(ps):
  old,new=rs[2*i:2*i+2];op=p['op'];k=p['k'];assert old['name']==p['old'] and new['name']==p['new'] and p['version']==old['version']==new['version']==ver
  src={'down':p['old'],'ap':'vj_hy41_draft_split','rmq':'vj_hy41_rmq','val':'vj_hy41_rmi'}.get(op,f'rows_k{k}')
  obj='vj_hy41_'+f+'_'+p['old'].removeprefix('vj_hy41_')
  a=row(old['counters'],old['times']['stock'],pub(src,p['old']));b=row(new['counters'],new['times']['stock'],pub(obj,p['new']))
  add(f,p['rank'],p['weight'],a,b)
def raw():
 for l,w in [(0,12),(2,30)]:
  name='vj_hy41_lin_qk_t';key=f'qk0-{l}-0';add('qk',0,w,saved(key,'vj_hy41_trips2',name),saved(key+'_v2','vj_hy41_v2_qk',name+'_v2'))
 for r in range(int(sys.argv[1])):
  for l,fmt,n in [(3,16,5),(6,22,2),(10,22,7),(17,18,3),(24,21,11),(36,23,12)]:
   name=f'vj_hy41_gu_s64_sl_{fmt}';suffix='_v53' if fmt in (18,21) else '_v52';obj=name.replace('hy41_',f'hy41{suffix}_');key=f'gu{r}-{l}'
   add('gu',r,n,saved(key,name,name),saved(key+suffix,obj,name+suffix))
pairs={}
for f in ('va3f','va3o','va3p','va3v','va3t2'):draft(f)
if sys.argv[1]!='draft':raw()
for f,p in pairs.items():
 a,b=v2.aggregate(p);print(f,len(p),round(a,3),round(b,3),round(b-a,3),set((x[2][0]['publication'],x[3][0]['publication']) for x in p),flush=True)
# Deduplicate identical work rows across launches by saving the two service demands
# only in the printed diagnostic, not in the regression fixture.
(C/('pairs-'+sys.argv[1]+'.json')).write_text(json.dumps(pairs))
