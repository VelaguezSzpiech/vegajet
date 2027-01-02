#!/usr/bin/env python3
"""Read the fixed hill-p8-r3 integration criteria; input is a completed card log."""
import json, re, statistics, sys
from pathlib import Path

def read(text):
    errors=[]; notices=[]; result=[]
    raw={}
    for m,p,a,vals in re.findall(r'^RAW ARM m=(\d+) pos=(\d+) arm=(\d+) opt=\S+([\d. ]+)$',text,re.M):
        raw[int(p),int(m),int(a)]=list(map(float,vals.split()))
    verdict={(int(p),int(m),int(a)):v for a,m,p,v in re.findall(r'VERDICT arm=(\d+) against arm=0 m=(\d+) pos=(\d+): (PASS|FAIL)',text)}
    positions=sorted({p for p,m,a in raw})
    if len(positions)!=2 or positions[0]!=1200 or positions[-1]<1000000:
        errors.append(f'Incomplete context coverage: {positions}')
    if re.search(r'\bFAIL\b|\bFATAL\b',text): errors.append('Failure reported in card log')
    for card in range(3):
        if not re.search(rf'CSAROWS active card={card}\b',text): errors.append(f'Missing activation on card {card}')
    if 'comparison PASS' not in text: errors.append('Missing final comparison PASS')
    for p in positions:
        records=[]
        for m in range(1,7):
            arrays=[raw.get((p,m,a),[]) for a in range(2)]
            if any(verdict.get((p,m,a))!='PASS' for a in range(2)): errors.append(f'Incomplete exactness: {p=} {m=}')
            if min(map(len,arrays))<5 or len(arrays[0])!=len(arrays[1]):
                errors.append(f'Incomplete paired measurements: {p=} {m=}');continue
            delta=[a-b for a,b in zip(*arrays)]
            d=statistics.median(delta)
            item={'rows':m,'before_ms':statistics.median(arrays[0]),'after_ms':statistics.median(arrays[1]),'paired_saved_ms':d,'pair_range_ms':[min(delta),max(delta)],'pairs':len(delta)}
            records.append(item)
            if m in (1,6):
                if abs(d)>.3: errors.append(f'Duplicate control drift: {p=} {m=} {d=}')
                diffs=re.findall(rf'^ARM LAUNCHES m={m} pos={p} arm=1 .*first>this:(.*)$',text,re.M)
                if not diffs: errors.append(f'Missing launch comparison: {p=} {m=}')
                for diff in diffs:
                    if not diff.strip(): continue
                    k=re.fullmatch(r' ?kfd_memcpy_u32:(\d+)>(\d+)',diff)
                    if k and int(k[1])==int(k[2])+1: notices.append(f'First-arm cache-fill copy: {p=} {m=}')
                    else: errors.append(f'Duplicate control launch change: {p=} {m=} {diff}')
            else:
                if d<=0: errors.append(f'No median paired gain: {p=} {m=}')
                if min(delta)<=0: errors.append(f'Paired range includes zero: {p=} {m=}')
                if m==3 and d < (.4 if p==1200 else 1.12): errors.append(f'Below three-row acceptance: {p=} {d=}')
                if not re.search(rf'^ARM LAUNCHES m={m} pos={p} arm=1 .*csa_rows',text,re.M): errors.append(f'Missing changed attention launch: {p=} {m=}')
        if len(records)==6:
            weights={2:9,3:20,4:12,5:8,6:4}
            # Include measured duplicate control in before/after, give it zero gain credit.
            mix=sum(weights.get(x['rows'],0)*(x['paired_saved_ms'] if x['rows'] in range(2,6) else 0) for x in records)/53
            before=sum(weights.get(x['rows'],0)*x['before_ms'] for x in records)/53
            after=sum(weights.get(x['rows'],0)*x['after_ms'] for x in records)/53
            if p>=1000000 and mix<1: errors.append(f'Far draft mix below1ms: {mix}')
            result.append({'position':p,'rows':records,'derived_mix_saved_ms':mix,'derived_mix_before_ms':before,'derived_mix_after_ms':after})
    return {'pass':not errors,'errors':errors,'notices':notices,'contexts':result,'basis':'MEASURED paired full-model times; weighted mix DERIVED. Single-copy p8 in both arms. Long KV repeats real rows; no quality claim.'}

if __name__=='__main__':
    result=read(Path(sys.argv[1]).read_text(errors='replace'))
    print(json.dumps(result,indent=2));sys.exit(not result['pass'])
