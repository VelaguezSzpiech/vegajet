#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Descriptive stock raw/drafted brackets only. No release or task credit."""
import argparse
import json
import random
from pathlib import Path
from statistics import median,mean
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import measure_serial as ms
import coding_block as code
from live import require,sha,compare
from postboot import PAIRED_SEAL

def summarize(x):
    require(x,'missing samples')
    return dict(n=len(x),median=median(x),minimum=min(x),maximum=max(x))

def paired(b):
    def summary(key):
        x=[v[key] for v in b]
        stats=summarize(x)
        if len(x)>=3:
            seed=random.Random(1229)
            draws=sorted(median(seed.choices(x,k=len(x))) for i in range(10000))
            stats['bootstrap_95']=[draws[249],draws[9749]]
        return stats
    return {k:summary(k) for k in ('decode_cost_reduction_pct','request_cost_reduction_pct',
             'raw_tps','draft_tps','raw_request_tps','draft_request_tps')}

def block(path,pin):
    x=ms.load(path,pin)
    r=ms.data(path/'live.json')
    design=r['bracket']
    number=design['block']
    wanted,turns=code.turns(design['stage'],design['n'],number)
    wanted['cases']=[t.identity() for t in turns]
    require(ms.same(wanted,design) and len(x)==6 and r['stage']==design['stage']
            and r['pack'] in (PAIRED_SEAL,code.RAW_R) and r['trace']==1 and r['stock'] and
            r['context'] in (262144,1048576) and r['reset'],'unmatched stock bracket')
    require(sha(path/'prompt.u32')==design['cases'][-1]['sha256']==r['evidence_sha256']['prompt.u32'],
            'changed frozen prompt bytes')
    for t,expected in zip(r['attempts'],design['cases'],strict=True):
        require(ms.same({k:t[k] for k in expected},expected) and t['finish']=='length' and
                len(t['ids'])==expected['budget'] and t['timings']['prefix_source']=='miss' and
                not t['timings']['reused_tokens'],'different input or partial run')
    info,events=ms.crosscheck.load(path)
    require(info['receipt']==pin,'late change')
    sample=x[3:]
    parity=[compare(events[i],events[j]) for i,j in [(0,1),(0,2),(1,2),(3,4),(3,5),(4,5)]]
    require(all(p['diagnostic_match'] for p in parity[:3]),'warmup drift')
    # Average the cost of the repeated outer arm; each whole lease carries
    # one vote. No request-level resampling of dependent measurements.
    def cost(arm):
        rows=[row for row in sample if row['drafted']==arm]
        n=sum(row['visible'] for row in rows)
        return (sum(row['decode_ms'] for row in rows)/(1000*(n-len(rows))),
                sum(row['request_s'] for row in rows)/n)
    raw,raw_request=cost(False)
    draft,draft_request=cost(True)
    valid=all(p['diagnostic_match'] for p in parity)
    require(r['status']==('COLLECTED' if valid else 'HOLD_DRIFT'),'inconsistent parity disposition')
    return dict(folder=path.name,pin=pin,pack=r['pack'],job=r['job'],block=number,order=design['order'],
                corpus=design['stage'],seed=design['seed'],prompt_sha256=sample[0]['prompt_sha256'],
                prompt=design['n'],context=r['context'],kv=sample[0]['kv'],budget=512,
                exact=valid,ids=all(p['ids_equal'] for p in parity),
                rank_bits=all(p['bits_equal'] for p in parity),
                raw_tps=1/raw,draft_tps=1/draft,raw_request_tps=1/raw_request,draft_request_tps=1/draft_request,
                decode_cost_reduction_pct=100*(1-draft/raw),request_cost_reduction_pct=100*(1-draft_request/raw_request),
                cold_ready_s=r['ready_seconds'],lease_s=r['wall'],peaks=r['peaks'],
                pause_frames=r['pulses']['pause_frames'],comparisons=parity,measurements=sample)

def report(blocks):
    require(blocks and all(v.get('pack') in (PAIRED_SEAL,code.RAW_R) for v in blocks)
            and len({v['pack'] for v in blocks})==1,'unknown or mixed measurement inventories')
    require(blocks and len(set(v['job'] for v in blocks))==len(blocks) and
            len(set((v['context'],v['prompt'],v['corpus']) for v in blocks))==1 and
            [v['block'] for v in blocks]==list(range(len(blocks))),'duplicate, reordered or omitted block')
    exact=all(v['exact'] for v in blocks)
    return dict(n=len(blocks),pack=blocks[0]['pack'],paired=paired(blocks),all_exact=exact,
                timing_credit=False,screen_blocks_complete=len(blocks)>=3,
                five_blocks_complete=len(blocks)>=5,p95=None,
                estimate='paired, one vote per complete bracket',blocks=blocks)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('receipts',nargs='+')
    a=parser.parse_args()
    blocks=[]
    for entry in a.receipts:
        name,pin=entry.split('=')
        require(ms.re.fullmatch('[a-z0-9][a-z0-9_-]{1,63}',name),'invalid folder')
        blocks.append(block(a.base/name,pin))
    print(json.dumps(report(blocks),allow_nan=False,indent=2))

if __name__=='__main__':main()
