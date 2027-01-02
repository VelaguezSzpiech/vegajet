#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Retain every capacity row, including refused shapes. Do not equate admission with residency."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

INPUTS={
    'slots/admission/capacity.csv':'5970174d005f841bd9b7d650fb3c5528c17cd203b3403c3d9b728ad32814bb7c',
    'slots/admission/replay.out':'5fbc2648501285c6b8337ece18cca2c4ff782de11087b8655dfc6e94959014d6',
    'slots/admission/sweep.csv':'1f8ecdc058516a528a609ff7b79b0b69c67dd533377fd8cf4a964f827193be78',
    'depth2.jsonl':'6a9f4d8943fb4f6273315da109ac9c3c21ab908a9fcd6e03431d8ff841e11b9d',
    'slots/stripes-room1/room.log':'35495ee8c64738bebf31ba9cfed6c30542f9711386e753b49186ea5d84dd8648',
    'slots/cpu-room-v2c/room.log':'6edd4654784f92102826c3415b64ba234ca14cec469bd43cec2b79b787a22422',
}
DESIGN='61a9d466fe9c9b0e54b928a5165119f1640ea65a7d5438b1921e7c5917e1ca9a'

def check(ok,why):
    if not ok:raise ValueError(why)

def get(file,pin):
    raw=file.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==pin,'integrity mismatch '+str(file))
    return raw.decode().splitlines()

def key(row):
    return tuple(int(row[n]) for n in ('active_slots','context_per_slot','prefix_shared_pct'))

def private_room(text,width):
    """The host room planner rounds printed MiB. Use the larger exact upper bounds."""
    header,=[x for x in text if x.startswith('BOUNDED_ROOM ')]
    m=re.fullmatch(r'BOUNDED_ROOM slots=(\d+) context=262144 bytes=(\d+) reserve=209715200',header)
    check(m and int(m[1])==width,'incorrect room plan')
    ranks=[re.fullmatch(r'CPU rank=(\d+) sum=(\d+) expected=(\d+)',x)
           for x in text if x.startswith('CPU rank=')]
    check(len(ranks)==3 and all(m and int(m[1])==i and int(m[3])>=int(m[2])>0
                                for i,m in enumerate(ranks)),'incorrect rank totals')
    free=min(int(m[2])-int(r[3])-209715200 for r in ranks)
    return f'{free/2**20:.3f}'

def capacity(base,plan):
    inputs={k:get(base/k,pin) for k,pin in INPUTS.items()}
    design=list(csv.DictReader(get(plan/'capacity.csv',DESIGN)))
    ledger=list(csv.DictReader(inputs['slots/admission/capacity.csv']))
    screen={key(r):r for r in ledger}
    check(len(design)==len(ledger)==len(screen)==30 and set(map(key,design))==set(screen),'wrong shape inventory')
    check(len(inputs['slots/admission/sweep.csv'])==727 and len(inputs['slots/admission/replay.out'])==730,
          'missing page or admission replay')
    fixtures={}
    for line in inputs['depth2.jsonl']:
        r=json.loads(line)
        slots=r['slots']
        share=100*r['shared_ids']//r['input_ids']
        # Stored prefixes truncate fractional token counts.
        share=min((0,50,95),key=lambda p:abs(p-share))
        k=(len(slots),r['context'],share)
        check(k in screen and r['shared_ids']==share*r['input_ids']//100
              and r['input_ids']+r['reserve']==r['context'] and r['reserve']==4096,
              'wrong prompt or reserve')
        check(r['scope']=='prompt construction' and
              len({s['sha256'] for s in slots})==len(slots) and
              all(s['slot']==i and re.fullmatch('[a-f0-9]{64}',s['sha256']) and len(s['expected'])==9
              and s['expected'][-1]==f"{r['seed']}-{i}" and s['expected'][7]==s['expected'][1]
              and len(set(s['expected'][:7]))==7 for i,s in enumerate(slots)),
              'changed or non-independent prompt')
        fixtures.setdefault(k,[]).append(r['seed'])
    limits={2:private_room(inputs['slots/cpu-room-v2c/room.log'],2),
            4:private_room(inputs['slots/stripes-room1/room.log'],4)}
    for number,d in enumerate(design,1):
        k=key(d)
        n,c,p=k
        row=screen[k]
        check(fixtures.get(k)==[1229,3509,34019] and int(d['prompt_per_slot'])==c-4096
              and all(d[f]==row[f] for f in ('prompt_per_slot','output_reserve','serial_cache')),
              'missing fixture or different design')
        margins={}
        for layout in ('replicated','striped','screen'):
            worst=min(int(row[f'{layout}_r{i}_margin_B']) for i in range(3))
            field=layout+'_margin_MiB'
            check(float(row[field])==round(worst/2**20,3),'rank margin discrepancy')
            margins[field]=row[field]
        viable=float(margins['screen_margin_MiB'])>=0
        check(row['device']==('unverified' if viable else 'over_budget'),'inconsistent decision')
        bounded=(n in limits and c==262144 and p==0)
        if not viable:
            why='Fails worst-rank reserve even with striped far storage'
            if n==8:why+=' and exceeds four native rows'
        elif n==1:why='Requires the full requested input and output reserve on the device'
        elif bounded:why='Bounded private host needs simultaneous full-depth proof'
        elif p:why='Requires device-resident shared-prefix pages and private writes at this width'
        else:why='Requires a compatible striped cache and real allocation at this depth'
        yield dict(row=number,slots=n,context=c,prefix_pct=p,prompt=c-4096,reserve=4096,
            cache=d['serial_cache'],priority=d['priority'],geometry=row['geometry'],
            prompt_sets=len(fixtures[k]),private_prompts=n*len(fixtures[k]),**margins,
            bounded_host_margin_MiB=limits[n] if bounded else '',
            cpu_admission='PROJECTED_FIT' if viable else 'REFUSED',occupied_proof='NONE',
            reason=why,source='slots/admission/capacity.csv depth2.jsonl')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('plan',type=Path)
    args=parser.parse_args()
    rows=list(capacity(args.base,args.plan))
    check(Counter(r['cpu_admission'] for r in rows)=={'PROJECTED_FIT':18,'REFUSED':12},'screen counts')
    out=csv.DictWriter(sys.stdout,rows[0].keys(),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)

if __name__=='__main__':main()
