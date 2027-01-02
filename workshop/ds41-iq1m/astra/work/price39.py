import json,subprocess,pathlib,statistics,math
P=pathlib.Path('../../main/work/t26'); G='../../gate/math_engine/iron-rule'; M='ds41_iq1m_tp3'
hot=[set() for _ in range(40)];sizes=[0]*40
for line in (P/'split26/use.place').read_text().splitlines():
 l,e,b,r=map(int,line.split());sizes[l]=b
 if r: hot[l].add(e)
assert all(len(s)==275 for s in hot)
rows=[None]*8
for i,line in enumerate((P/'long26/all.trace').read_text().splitlines()):
 step,l,*ids=map(int,line.split());assert step==8+i//40 and i%40==l and len(set(ids))==6
 if not l: rows.append([])
 rows[-1].append(set(ids))
assert len(rows)==6416
for name,start in [('code',4016),('prose',5216)]:
 data=rows[start:start+1200];assert [[set(x) for x in r] for r in json.load(open(P/f'split26/test-{name}/after.json'))['routes']]==data
 for m in (1,2,4,6,8,16,32,64,128,256):
  nb=len(data)//m; total=outside=volume=peak=0
  for j in range(nb):
   for l in range(40):
    unique=set.union(*(r[l] for r in data[j*m:(j+1)*m]));cold=unique-hot[l]
    total+=len(unique); outside+=len(cold);volume+=len(cold)*sizes[l];peak=max(peak,len(cold))
  c=dict(rows=m,miss_rate=outside/total);f=pathlib.Path(f'cost39-{name}{m}.json');f.write_text(json.dumps(c))
  result=subprocess.check_output([G,'ram','--model',M,'--config',f]);o=json.loads(result);pathlib.Path(str(f)+'.log').write_bytes(result)
  print(name,m,nb,'unique',round(total/nb/40,3),'miss',outside,'/',total,round(outside/total,6),'max_layer',peak,'MB/row',round(volume/nb/m/1e6,3),'model_MB',round(o['copied_bytes_per_step']/m/1e6,3),'model_us/row',round(o['step_us']/m,2),'wait',round(o['parts_us']['waiting_for_ram']/m,2))
