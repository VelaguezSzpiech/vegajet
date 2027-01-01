from pathlib import Path
import json
d=Path(__file__).absolute().parent
def read(n):return json.loads((d/(n+'.json')).read_text())
assert (d/'decision.signed').is_file()
h=read('health')
t=read('turns');r=read('parity');q=read('quality');z=read('promotion')
assert h['ok'] and all(not z[a]['eligible']for a in ('q8','turbo','max'))
new=[]
def triple(v):return '·'.join(f'{x:.1f}'for x in v)
for a in ('base','turbo0','q8','turbo','max'):
 x=[b for b in read('visible') if b['p']==249984 and b['arm']==a]
 assert len(x)==2
 vals=[triple(b['wall'])+' min '+triple(b['minimum'])for b in x]
 steps=[k for k in t if k['op']=='direct'and k['arm']==a and k['c']==10 and k['prefix']==249984 and k['k']]
 steps=sorted(steps,key=lambda k:['prose','code','edit'].index(k['label']))
 print('C10',a,[s['all256']for s in steps])
 def col(k):return '·'.join(f'{s[k]:.3f}'for s in steps)
 v,j,m=[max(i)for i in zip(*h['cards'])]
 assert 'maximum junction of 78 °C, HBM of 68 °C' in (d/'Scoreboard.md').read_text()
 j,m=max(j,78),max(m,68)
 parity=(f", 30/30 off/on, {r['exact'][a]}/{r['checked'][a]} paired IDs" if a in r['checked'] else ', golden logits matched')
 new.append(f"| Track 4 MEASURED | {a}, 250K | — | C8 {vals[0]} | C10 {vals[1]} | M10/20/30 "+'/'.join(f"{k['step']:.3f}"for k in sorted([b for b in t if b['arm']==a and b['op']=='step'],key=lambda t:t['k']))+f" ms | {col('tp_round')} | {col('draft')} | {v:.3f} | {j:.0f}/{m:.0f} VrMem1 {h['vr']} | {q[a]['hits']}/640 {q[a]['kl']:.7f}"+parity+" | "+('KEEP golden'if a in ('base','turbo0') else 'STAGE ONLY')+" |")
(d/'WAVES.rows').write_text('\n'.join(new)+'\n')
