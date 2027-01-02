"""Write the Track 4 scoreboard from verified output, with capped answers identified."""
import json,statistics as st,collections as cc
from pathlib import Path
w=Path(__file__).absolute().parent
def read(n):return json.loads((w/(n+'.json')).read_text())
turns=read('turns');health=read('health');q=read('quality');gate=read('promotion');par=read('parity')
out=['# Track 4 on 3 × MI50, 175 W and 1140 MHz','',
'MEASURED in one warm three-card load. The ten private slots have copies of one 249,984-token document. Responses use distinct English tasks. The 8K supplement uses 8,160 tokens from that same document. The control restores the original packed kernels at a 32,768-block pitch. The teacher uses 640 forced tokens with the complete 262,144-token vocabulary.','',
'## Direct answers','',
'Wall rates include host and suffix work during decode. Each chat must write 256 visible tokens. Only 255 tokens contribute to the rate because the first is excluded. Each cell gives median / slowest per-chat tok/s. The aggregate is the harmonic mean of the three median rates. An incomplete workload has no rate.','',
'Profile | Cached | C | Prose | Code | Edit | Aggregate','---|---:|---:|---:|---:|---:|---:']
names=dict(base='Golden Q8',turbo0='Golden Turbo',q8='Staged Q8',turbo='Staged Turbo',max='Staged Max')
direct={}
for t in turns:
 if t['op']=='direct' and t['k']:direct[t['arm'],t['prefix'],t['c'],t['label']]=t
rates=[]
for p in (249984,8160):
 for c in (8,10):
  for a in ('base','q8','turbo0','turbo','max'):
   if (a,p,c,'prose')not in direct:continue
   triple=[direct[a,p,c,n] for n in ('prose','code','edit')]
   cells=[f"{t['vtps']:.1f} / {t['min']:.1f}" if t['all256'] else 'short'for t in triple]
   h=st.harmonic_mean(t['vtps']for t in triple)if all(t['all256']for t in triple)else None
   out.append(f"{names[a]} | {p} | {c} | "+' | '.join(cells)+' | '+(f'{h:.2f}'if h else '—'))
   rates.append(dict(arm=a,p=p,c=c,harmonic=h,wall=[t['vtps']if t['all256']else None for t in triple],minimum=[t['min']if t['all256']else None for t in triple]))
out+=['','## Default and explicit opt-in reasoning','',
'MEASURED. Coding and edit requests have a 732-token budget. Completed answers require EOS and nonempty visible output. The first pair counts all completions. Time-to-Answer is the mean wall time through EOS only for prompts completed by both, including the cached cohort prefill. Capped pairs have no exact completion time. Thought and visible throughput columns include all submitted requests through EOS or the cap. The speed figure uses each request’s visible count divided by that same duration.','',
'Profile | Cached | C | Completed off → on | Pairs | Thought IDs off → on | First visible ms paired | Time-to-Answer ms paired | Visible/s off → on','---|---:|---:|---:|---:|---:|---:|---:|---:']
def fmt(vals,precision=1):return ' → '.join(f'{v:.{precision}f}'for v in vals)
for a in ('q8','turbo','max'):
 for p in (249984,8160):
  for c in (8,10):
   d=gate[a]['concise'][f'{p}-C{c}']
   first,total=[fmt(d['paired'][k],0)if d['pairs']else '—' for k in ('first','full')]
   out.append(f"{names[a]} | {p} | {c} | {d['complete_0']} → {d['complete_85']} | {d['pairs']} | {fmt(d['all']['hidden'])} | {first} | {total} | {fmt(d['all']['effective'])}")
out+=['','## Target and transport checks','',
'The parity column counts exact IDs against the same target without drafting. Q8 and Turbo use C10 prose at both lengths. Max uses all direct workloads, the .85 reasoning tasks and both C10 recall runs. The C8 facts are also compared with the first eight C10 raw replies. The native historical prompts have no raw pairs in this run.','',
'Profile | Top-1 / 640 | KL | Widths | Recall off / on (C8 and C10) | Exact IDs | Failed checks','---|---:|---:|---|---|---|---']
for a in names:
 z=q[a]
 recall={(x[1],x[3]):v for x,v in par['recall'] if x[0]==a and x[2]==2}
 if recall:
  facts=', '.join(f'{recall[c,0]}/{recall[c,.85]} of {3*c}'for c in (8,10))
  exact=f"{par['exact'].get(a,0)} / {par['checked'][a]}"
  width='M10=M20=M30' if all(b[0]for b in z['widths'].values())else 'differs'
 else:
  width='Reproduced original' if z['reproduces']else 'differs'
  facts=exact='—'
 failed=', '.join(k for k,v in gate[a]['checks'].items()if not v)or 'None'
 out.append(f"{names[a]} | {z['hits']} | {z['kl']:.8f} | {width} | {facts} | {exact} | {failed}")
out+=['','## Original historical prompt','',
'Median generated tok/s per chat including hidden IDs. The two repeated runs show the host-inclusive decode rate and the device-only rate. This metric cannot be substituted for visible speed. One early stop invalidates an entire historical cohort.','',
'Profile | Chats | Wall first / repeat | Device first / repeat | Shortest output | Visible IDs (median first / repeat)','---|---:|---:|---:|---:|---:']
for a in names:
 for c in (8,10):
  old=[t for t in turns if t['arm']==a and t['c']==c and t['op']=='native']
  shortest=min(q['tokens']for t in old for q in t['responses'])
  item=lambda k:' / '.join(f"{t[k]:.1f}"for t in old)
  out.append(f"{names[a]} | {c} | "+(f"{item('tps')} | {item('device')}"if shortest==256 else '— | —')+f" | {shortest} | {item('visible')}")
import re
thermal=(w/'live.log').read_text()
hot=max(float(i)for i in re.findall(r'^thermal pause_ms=[0-9.]+ peak_j=([0-9.]+)',thermal,re.M))
records=re.findall(r'^peak mem=\[([0-9, ]+)\]C junction=\[([0-9, ]+)\]C card48_vrmem1=(\d+)',thermal,re.M)
assert len(records)==1
hbm=max(map(int,records[0][0].split(',')))
assert hot<88 and hbm<71 and int(records[0][2])<122
out+=['','## Hardware and decision','',
f"The engine and heat guard recorded a maximum junction of {hot:.0f} °C, HBM of {hbm} °C and VrMem1 of {records[0][2]}. The per-rank monitor samples independently.",'',
f"Peak VRAM, junction and HBM on ranks 0–2 were "+', '.join(f"{v:.3f} GiB and {int(j)}/{int(m)} °C" for v,j,m in health['cards'])+f". VrMem1 peaked at {health['vr']}. Between-turn cooling took {health['cool_ms']/1000:.2f} s. Mid-turn pauses took {health['paused_ms']:.0f} ms. RAS zero = {health['ras']}. Release took {health['release'][0][0]} ms.",'',
'Keep the golden Q8 and Turbo paths unchanged. Both staged profiles lost visible throughput at 8×250K. Max missed the 100 visible tok/s target. The original maximum-depth comparison is deliberately ineligible when a native request ends early. The protected golden hash set stays authoritative.','',
'## Step costs for direct answers','',
'Profile | Prefix | C | Task | IDs/round | Verify ms | Draft ms | Host ms | Required IDs/round for 100 tok/s','---|---:|---:|---|---:|---:|---:|---:|---:']
for (a,p,c,n),t in direct.items():
 rate=st.median(r['wall']/r['rounds']for r in t['responses'])
 out.append(f"{names[a]} | {p} | {c} | {n} | {t['tp_round']:.3f} | {t['verify']:.3f} | {t['draft']:.3f} | {t['host']:.3f} | {rate/10:.3f}")
(w/'Scoreboard.md').write_text('\n'.join(out)+'\n')
(w/'visible.json').write_text(json.dumps(rates,indent=2))
