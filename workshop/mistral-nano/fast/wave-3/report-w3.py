from pathlib import Path
import json,statistics as st,sys,re
w=Path(__file__).resolve().parent
proof=w/'proof/fast'
tel=w.parent/'production/telemetry/fast-57623031.jsonl'
data=[json.loads(line) for line in tel.read_text().splitlines()]
vrs=[(float(s),int(r)) for s,r in (l.split() for l in Path(str(tel)+'.vr').read_text().splitlines())]
def peaks(lo=0,hi=1e12):
    subset=[d for d in data if lo<=d[0]<=hi]
    return [round(max(x[1][i] for x in subset),4)for i in range(3)],[max(pair[z] for x in subset for pair in x[2].values()) for z in range(2)],max(r for t,r in vrs if lo<=t<=hi)
print('MEASURED entire lease incl prefill, peak GiB J/HBM raw',*peaks())
for name,n,c in [('independent',1047552,1),('independent',1047552,2),('four',249984,4)]:
    for turn in (1,2):
        metrics=json.loads((proof/name/f'pi-{n}-{c}-{turn}.json').read_text())['metrics']
        assert len(metrics)==c and len({r['lane']for r in metrics})==c
        assert all(r['generated']==256 and r['cached']>=n for r in metrics)
        reads=[r['prefill_ms'] for r in metrics]
        print('MEASURED',n,c,turn,'prefill med, max',st.median(reads),max(reads),'visible',[r['visible']for r in metrics],'cached',[r['cached']for r in metrics])
for name in ['stories','long2','four','half']:
    r=[json.loads(l)for l in (proof/name/'log.jsonl').read_text().splitlines() if '"op": "recall"' in l]
    assert r and all(q['all_correct'] and q['expected']==q['found'] for q in r)
    print('MEASURED recall',name, [len(q['expected'])for q in r])
for c,sec in [(1,60),(2,60),(4,60),(4,300)]:
    m=json.loads((proof/f'soak1/soak-{c}-{sec}-summary.json').read_text())
    rss=m['RSS_KiB']
    ram,temp,raw=peaks(m['start'],m['end'])
    print('MEASURED soak',c,sec,'turns',m['cohorts'],'generated',m['tokens'],'first/last',round(m['first'],2),round(m['last'],2),'RSS delta KiB',max(rss)-min(rss),'pauses',len(m['pauses']),'pre-turn guard s',round(sum(m['preguard_s']),2),'GiB J/HBM raw',ram,temp,raw)
    assert m['elapsed']>=sec and not m['pauses'] and raw<124 and temp[0]<88 and temp[1]<71 and max(ram)<=30.2
