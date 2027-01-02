from pathlib import Path
import json,re,os
w=Path(os.environ['W'])
for n in 'step0 q8 repeat turbo whole idxwave merit sparse7 lex8 map9 live/final'.split():
 s=(w/(n+'.log')).read_text();p=(w/(n+'.jsonl'))
 a=[json.loads(line) for line in p.open() if line.endswith(']\n')]
 j=json.JSONDecoder().raw_decode(s)[0]['job'];assert j['cards']==[0,1,2] and j['power_cap']==175 and j['mclk_mhz']==1140
 v=max(max(x[1]) for x in a)
 t,h=[max(max(u[i] for u in x[2].values())for x in a) for i in [0,1]]
 pauses=re.findall(r'(?:thermal pause_ms=|FINISH paused | paused=|heat_pause_ms":)([\d.]+)',s)
 t=max([t]+list(map(float,re.findall(r'(?:peak_j=|FINISH paused [\d.]+ junc |peak_junction_c":)([\d.]+)',s))))
 release=re.search(r'cards released .*3 queues, \d+ blocks, 0 errors',s)
 print(n,j['id'],len(a),round(v,5),t,h,'pauses',max(map(float,pauses),default=None),'duration',round(a[-1][0]-a[0][0],1),'released',bool(release))
 assert (release and pauses and max(map(float,pauses))==0 or n=='live/final') and t<88 and h<71 and v<=30.2
