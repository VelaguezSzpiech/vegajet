from pathlib import Path
import sys,json
d=Path(__file__).parent/'results'
for name in sys.argv[1:]:
 a=[json.loads(l)for l in (d/(name+'.jsonl')).read_text().splitlines()]
 peak=max(max(r[1]) for r in a)
 raw=max(r[3]for r in a)
 temp=[max(x[i] for r in a for x in r[2].values())for i in [0,1]]
 print(name,'samples',len(a),'seconds',round(a[-1][0]-a[0][0],2),'VRAM',round(peak,3),'J/HBM',temp,'VrMem1',raw)
 assert peak<=30.2 and temp[0]<88 and temp[1]<71 and raw<124
