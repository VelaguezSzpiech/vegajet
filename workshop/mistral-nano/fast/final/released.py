"""Consolidate the lease, grant, complete sampled history, release and RAS."""
import ast,sys,time,json,re,shutil,hashlib,subprocess
from pathlib import Path
w=Path(__file__).absolute().parent
b=w.parent
m=b.parent
label=sys.argv[1]
def write(name,data):
 (w/'logs'/(label+'-'+name)).write_bytes(data)
def run(*a):return subprocess.check_output(list(map(str,a)))
status=run('gpuq','status')
write('release',status)
print('Queue',status.decode().strip())
st=json.loads(status)
if st.get('mode')!='managed':sys.exit(75)
assert not st['jobs']and st['queue_clear_cards']==[0,1,2],st
ras=run('python3','-IB',b/'ras-check');write('ras-after',ras)
raw=(w/'logs'/(label+'.log')).read_text(errors='replace')
g=ast.literal_eval(next(line.split(' ',1)[1]for line in raw.splitlines() if line.startswith('GRANT ')))
assert g['cards']==[0,1,2]and g['power_cap']==175 and g['mclk_mhz']==1140
pat=r'cards released in (\d+) ms: (\d+) queues, (\d+) blocks, (\d+) errors'
release=re.findall(pat,raw)
assert len(release)==1 and release[0][1]=='3'and release[0][3]=='0'and int(release[0][2])>0,release
pre=w/'logs'/(label+'-ras-before')
t0=float(pre.read_text().splitlines()[0]); t1=float(ras.decode().splitlines()[0])
assert t0<=g['created']+1<=t1
if label=='golden-q8':f=w/'proof'/(label+'.jsonl')
else:
 root=b/('swarm4/staged' if label.startswith("swarm-") else 'production')/'telemetry'
 paths=[p for p in root.glob('*.jsonl') if t0<=p.stat().st_mtime<=t1]
 assert len(paths)==1,paths
 f=paths[0]
 for x in [f,Path(str(f)+'.vr')]:shutil.copyfile(x,w/'proof'/(label+'.jsonl'+('.vr'if x.suffix=='.vr'else '')))
v=[tuple(map(float,l.split()))for l in Path(str(f)+'.vr').read_text().splitlines()]
h=[json.loads(l)for l in f.read_text().splitlines()]
assert len(h)>5 and abs(len(v)-len(h))<=1
assert all(0<=x[0]-vr[0]<2 for x,vr in zip(h,v))
assert t0<=h[0][0]<h[-1][0]<=t1
assert len(h)>=int((h[-1][0]-h[0][0])/2)
peaks=[[max(x[1][r]for x in h),*[max(x[2][bus][i]for x in h)for i in [0,1]]] for r,bus in enumerate(('0c','45','48'))]
# The guard samples more often. Preserve both sources and take the
# conservative peak even if a single polling cycle caught the difference.
sampler=[list(x)for x in peaks]
peaks2=re.findall(r'peak mem=(\[.*?\])C junction=(\[.*?\])C card48_vrmem1=(\d+)',raw)
assert len(peaks2)==1,peaks2
mem2,jun2,vr2=peaks2[0]
mem2=ast.literal_eval(mem2);jun2=ast.literal_eval(jun2)
assert len(mem2)==len(jun2)==3
for i in range(3):
 peaks[i][1]=max(peaks[i][1],jun2[i]);peaks[i][2]=max(peaks[i][2],mem2[i])
within_rail=all(a<=30.2 and j<=88 and m<=71 for a,j,m in peaks)
pauses=[l[:180]for l in raw.splitlines() if ('pause' in l.lower() or 'cooling' in l.lower()) and 'pause_ms=0.0' not in l]
metrics=[json.loads(l.split('NANO_METRICS ',1)[1]) for l in raw.splitlines() if 'NANO_METRICS 'in l]
vr=max(int(vr2),int(max(x[1] for x in v)))
print('Pauses',pauses[:3],'VrMem1',vr)
# Do not hide cooling within a long uncached growth prefill. The engine
# timestamps each 8192-token slice. Record the observed gaps separately.
slices=[(int(x),int(t))for x,t in re.findall(r'prefill (\d+)/524160 at (\d+) ms',raw)]
gaps=[(y[0],y[1]-x[1]) for x,y in zip(slices,slices[1:]) if y[0]-x[0]==8192]
long_gaps=[(pos,ms)for pos,ms in gaps if ms>15000]
print('Growth prefill deltas over 15s',long_gaps)
within_rail=within_rail and vr<126
# Monotonic send and completion stamps bracket the installed 256-token turns.
# Neither a capped thought nor missing thermal logging is a speed measurement.
bounds=[]
offset=time.time()-time.monotonic()
for x in metrics:
 if x['generated']!=256 or x['prompt']<249984:continue
 a=offset+x['sent_ns']/1e9;z=offset+x['done_ns']/1e9
 readings=[s for s in h if a-.65<=s[0]<=z+.65]
 regs=[y for stamp,y in v if a-.65<=stamp<=z+.65]
 assert readings and regs
 bounds.append(dict(id=x['id'],j=max(p[0]for s in readings for p in s[2].values()),hbm=max(p[1]for s in readings for p in s[2].values()),vr=max(regs),ms=(z-a)*1000))
# The lease-wide total is emitted once at shutdown. Attribute it only
# if the independently measured long read accounts for it, with thermal
# threshold samples confined to that uncached read. Otherwise fail closed.
pause_ms=0.
attributed=False
if pauses:
 assert len(pauses)==1 and len(bounds)>0 and long_gaps
 pause_ms=float(re.fullmatch(r'thermal pause_ms=([0-9.]+) peak_j=[0-9.]+',pauses[0]).group(1))
 growth=[q for q in metrics if q['prompt']==524160 and q['cached']==249984]
 assert len(growth)==1 and pause_ms>0
 k=growth[0];start=offset+k['sent_ns']/1e9;end=offset+k['done_ns']/1e9
 elapsed=(k['done_ns']-k['sent_ns'])/1e6
 residual=elapsed-k['prefill_ms']-k['decode_ms']-pause_ms
 hot=[rec[0]for rec,(_,reg) in zip(h,v) if reg>=122 or any(p[0]>=88 or p[1]>=71 for p in rec[2].values())]
 attributed=bool(hot) and min(hot)>=start and max(hot)<=end and 0<=residual<250
 print('Whole lease cooling ms',pause_ms,'growth read residual ms',round(residual,3),'threshold samples',len(hot),'confined to long read',attributed)
timed_clean=(not pauses or attributed) and all(i['j']<88 and i['hbm']<71 and i['vr']<122 for i in bounds)
assert all('ue' in row for row in ras.decode().splitlines()[1:]) and len(ras.decode().splitlines())==19
d=dict(lease_pause_ms=pause_ms,growth_attributed=attributed,sampled_cards=sampler,guard=dict(hbm=mem2,junction=jun2,vr=int(vr2)),long_growth_intervals=long_gaps,thermal_ok=within_rail,timed_no_observed_pause=timed_clean,turn_bounds=bounds,profile=label,grant=g,release=[int(x)for x in release[0]],cards=peaks,vr=vr,t0=t0,t1=t1,samples=len(h),max_gap=max(y[0]-x[0]for x,y in zip(h,h[1:])),pauses=pauses,requests=len(metrics),generated=sum(r['generated']for r in metrics),ue=0,de=0)
print('Grant and release verified',label,release,'observed thermal rail',within_rail,'no observed timed pauses',timed_clean,'peaks',peaks,'VrMem1',vr)
(w/'proof'/(label+'-health.json')).write_text(json.dumps(d,indent=2))
assert within_rail and timed_clean,d
subprocess.run(['bash',b/'protect','final release '+label],check=True)
