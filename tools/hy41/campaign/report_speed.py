#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compare complete raw/draft controls with original scenario rows. Diagnostic rates only."""
import argparse
import csv
from pathlib import Path
import re
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import measure_serial as serial
import measure_coding as coding
from live import require,sha,attest

FROZEN_FORECAST='3e9453170e0c06942cafd59b4b71b00b80c279664927d1d8d0ce7eb6538a969c'
CELLS={('coding',8192):'8K',('coding',65536):'64K',('coding',200000):'200K',
       ('coding',258048):'262K interpolated first',('coding',520192):'512K interpolated first',
       ('repeat',8192):'8K repetitive only'}

def pauses(path,pin):
    """Use published heat frame intervals. Never subtract samples from a timed rate."""
    r=serial.data(path/'live.json')
    body=(path/'server.log').read_text()
    require(sha(path/'live.json')==pin and sha(path/'server.log')==r['server_sha256'],'changed evidence')
    events=[tuple(map(int,attest.PULSE.fullmatch(line).groups())) for line in body.splitlines()
            if 'HY41PULSE' in line]
    require(len(events)==r['pulses']['count'] and sum(e[-1] for e in events)==r['pulses']['pause_frames']
            and [e[0] for e in events]==list(range(len(events))),'pulse count disagreement')
    flags=[]
    for t in r['attempts'][3:]:
        # Include the last sample preceding the request and a conservative
        # publication boundary at its end. A future adapter may timestamp the
        # decode boundary directly. Here we only group whole requests.
        start=int(t['start']*1e9)
        end=round((t['start']+t['wall'])*1e9)
        window=[cur for cur,nxt in zip(events,events[1:]) if cur[1]<=end and nxt[2]>=start]
        require(window and window[0][1]<=start<end<=events[-1][2],'incomplete pulse window')
        flags.append(any(e[-1] for e in window))
    return flags

def rate(rows):
    require(rows and all(r['visible']==512 and r['finish']=='length' for r in rows),
            'short or unobserved completions')
    return sum(r['visible']-1 for r in rows)*1000/sum(r['decode_ms'] for r in rows)

def cell(paths):
    blocks=[]
    clear=[]
    events=[]
    for path,pin in paths:
        b=coding.block(path,pin)
        require(b['exact'] and b['rank_bits'] and b['ids'],'drifting comparison cannot enter forecast')
        data=serial.load(path,pin)[3:]
        hit=pauses(path,pin)
        require(len(data)==len(hit)==3 and all(not row['reused'] and row['stock'] for row in data),
                'uncontrolled cache or weights')
        drafts=[r for r in data if r['drafted']]
        require(abs(rate(drafts)-b['draft_tps'])<1e-8,'rate drift')
        if not any(paused for r,paused in zip(data,hit) if r['drafted']):
            clear.append(b['draft_tps'])
        blocks.append(b)
        for row,paused in zip(data,hit,strict=True):
            if row['drafted']:events.append((row,paused))
    summary=coding.report(blocks)
    b=blocks[0]
    target=CELLS.get((b['corpus'],b['prompt']))
    require(target,'no comparable scenario for this corpus')
    a=summary['paired']
    v=a['draft_tps']
    lo,hi=v.get('bootstrap_95',('',''))
    clean=[r for r,p in events if not p]
    return (target,1),dict(scenario_match='prompt-depth proxy',blocks=len(blocks),prompt=b['prompt'],
        cache='Q'+str(b['kv']),output=512,median_raw=a['raw_tps']['median'],
        median_draft=v['median'],draft_ci_lo=lo,draft_ci_hi=hi,
        median_draft_request_tps=a['draft_request_tps']['median'],n_draft=len(events),
        n_without_pause=len(clean),draft_block_count_without_pause=len(clear),
        median_unpaused_draft_blocks=median(clear) if clear else '',
        n_rounds=sum(r['rounds'] for r,_ in events),
        per_round=sum(r['committed']-1 for r,_ in events)/sum(r['rounds'] for r,_ in events),
        offered=sum(r['offered'] for r,_ in events),accepted=sum(r['taken'] for r,_ in events),
        rejected=sum(r['rejected'] for r,_ in events),
        evidence=' '.join(b['folder'] for b in blocks))

def table(forecast,groups):
    require(sha(forecast)==FROZEN_FORECAST,'forecast changed')
    ref=list(csv.DictReader(forecast.read_text().splitlines()))
    require(len(ref)==15,'incomplete scenarios')
    values={}
    jobs=set()
    for group in groups:
        key,row=cell(group)
        require(key not in values and not jobs.intersection(row['evidence'].split()),'duplicate cell or lease')
        jobs.update(row['evidence'].split())
        values[key]=row
    keys=set()
    for r in ref:
        key=r['case'],int(r['active'])
        require(key not in keys,'duplicate forecast')
        keys.add(key)
        m=values.get(key,{})
        v=m.get('median_draft')
        first=next(iter(values.values()))
        fields={k:m.get(k,'') for k in first}
        if v:
            low,high=map(float,(r['aggregate_low'],r['aggregate_high']))
            delta_lo=v-low
            delta_hi=v-high
            note='Diagnostic median includes pauses. Scenario excludes pauses. No speed or solve credit.'
        else:
            delta_lo=delta_hi=''
            note='No comparable bracket'
        row=dict(**r,**fields,delta_from_low=delta_lo,delta_from_high=delta_hi,note=note)
        yield {k:f'{x:.5f}' if type(x) is float else x for k,x in row.items()}
    require(values.keys()<=keys,'scenario mismatch')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('plan',type=Path)
    parser.add_argument('--series',action='append',nargs='+',required=True)
    a=parser.parse_args()
    def parse(arg):
        name,pin=arg.split('=')
        require(re.fullmatch('[a-z0-9][a-z0-9_-]{1,63}',name) and re.fullmatch('[a-f0-9]{64}',pin),
                'invalid archive reference')
        return a.base/name,pin
    rows=list(table(a.plan/'forecast.csv',[[parse(i) for i in grp] for grp in a.series]))
    writer=csv.DictWriter(sys.stdout,rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)

if __name__=='__main__':main()
