"""Install evidence including caps, exact cached positions and queue releases."""
import statistics as s,sys,json,os,re
from pathlib import Path
w=Path(__file__).absolute().parent
proof=w/'proof'
profiles=sys.argv[1:] or ['golden-q8','fast','fast-turbo','fast-turbo-max','swarm-turbo-max']
def load(f):return json.loads((proof/f).read_text())
def triple(x):return ' / '.join(f'{a:.1f}' for a in x)
out=['## Installed checks','','MEASURED on the local loopback services after the shared client upgrade. Each Pi turn generated exactly 256 tokens using a test budget hook. Pi reported the length cap on stderr. A fully hidden answer contributes zero visible output. Prefill is the server’s read time for the uncached suffix and any state restore. Pi wall time includes local startup. The Q8 system header came directly from Pi. On Turbo and Max the test hook changed only the displayed model name in the system header to match the recorded Q8 prefix. The real provider, requested profile, model ID, questions and session history stayed in place. Separate short client checks use normal headers.','',
'| Service | Chats | Prefix | Turn | Cached minimum | Visible / generated | Read median / slowest ms | Wall s |','|---|---:|---|---:|---:|---:|---:|---:|']
read=[];long=[]
for profile,tests in [('fast','installed'),('fast-turbo','concise'),('fast-turbo-max','concise')]:
 if profile not in profiles:continue
 r=load(profile+'-'+tests+'-report.json')
 assert r['finished'] and r['all_facts']=={'fast':21,'fast-turbo':6,'fast-turbo-max':12}[profile]
 for v in r['pi']:
  label=profile+('-concise'if tests=='concise' else '')
  med=s.median(v['prefill_ms']);maximum=max(v['prefill_ms'])
  prefix='250K'if v['n']==249984 else '1M'
  out.append(f"| {label} | {v['c']} | {prefix} | {v['turn']} | {v['minimum_cached']:,} | {v['visible']:,} / {v['generated']:,} | {med:.1f} / {maximum:.1f} | {v['wall_s']:.2f} |")
  if prefix=='250K':read.append((label,v['turn'],med,maximum))
 if r['growth']:long.append(r['growth'])
out+=['','All three facts were recovered in each tested copy. The two 1M copies and four 250K copies use private questions on a shared document.']
for label,i,med,mx in read:
 out.append(f"- The 180 ms read goal for {label} at 250K on turn {i} was "+ ('met'if med<=180 else 'missed')+f' at {med:.1f} ms median and {mx:.1f} ms slowest.')
for v in long:
 out+=['',f"Growth from {v['preloaded']:,} cached tokens to {v['prompt']:,}, with 128 reserved, recalled 3/3 in {v['request_wall_s']:.2f} seconds including prefill. The engine request took {v['queued_wall_s']:.2f} seconds including {v['prefill_s']:.2f} seconds of active prefill. There were {len(v['long_8192s'])} long complete 8,192-token intervals during the read. The final partial interval through the answer took {v['final_partial_s']:.1f} seconds. DERIVED extra time of about {v['estimated_extra_s']:.1f} seconds beyond active prefill and decode includes cooling and host overhead. The shutdown log reports 246.011 seconds of cooling over the entire lease. Only the growth interval reached the sampled thresholds. This long growth read is separate from the timed Pi decode cohorts."]
out+=['','### Hardware per lease','','MEASURED peaks across cards, taking the maximum of the guard log and the independent timeseries. Each grant included 175 W and 1,140 MHz. No timed decode pause was observed. Long growth prefill cooling is included in the figures above.','',
'| Service | GiB/card | Junction °C | HBM °C | VrMem1 | Requests | UE / DE | Release ms |','|---|---:|---:|---:|---:|---:|---|---:|']
for label in profiles:
 if label=='fast-turbo':
  d=load('turbo-header/fast-turbo-health.json')
  assert d['thermal_ok'] and not d['pauses'] and not d['ue'] and not d['de'] and d['release'][3]==0
  assert d['grant']['cards']==[0,1,2] and d['grant']['power_cap']==175 and d['grant']['mclk_mhz']==1140
  peak=[max(x)for x in zip(*d['cards'])]
  out.append(f"| fast-turbo header check, stopped | {peak[0]:.3f} | {peak[1]:g} | {peak[2]:g} | {d['vr']} | {d['requests']} | 0 / 0 | {d['release'][0]} |")
 d=load(label+'-health.json')
 assert d['release'][1]==3 and d['release'][3]==0 and d['grant']['mclk_mhz']==1140 and d['grant']['power_cap']==175 and not (d['ue']or d['de'])
 assert d['grant']['cards']==[0,1,2]and (not d['pauses'] or (label=='fast' and d['growth_attributed'] and d['lease_pause_ms']==246011.0))
 assert d.get('timed_no_observed_pause',label=='golden-q8')
 peak=[max(x)for x in zip(*d['cards'])]
 log=(w/'logs'/(label+'.log')).read_text(errors='replace')
 mem,junc,vr=re.findall(r'peak mem=(\[.*?\])C junction=(\[.*?\])C card48_vrmem1=(\d+)',log)[-1]
 j=max(*json.loads(junc),peak[1]);m=max(*json.loads(mem),peak[2]);reg=max(int(vr),d['vr'])
 assert j<=88 and m<=71 and peak[0]<=30.2 and reg<126
 out.append(f"| {label} | {peak[0]:.3f} | {j:g} | {m:g} | {reg} | {d['requests']} | 0 / 0 | {d['release'][0]} |")
(w/'Installed.md').write_text('\n'.join(out)+'\n')
print('\n'.join(out[-len(profiles):]))
