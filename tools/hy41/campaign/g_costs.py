#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Descriptive restore and capture costs from a completed, externally sealed G series."""
import argparse
import json
from pathlib import Path
from statistics import median
import paired_clock as clock
from live import require,sha
from drain import strict_json

def analyze(root,gatefile,pin):
    require(sha(gatefile)==pin,'wrong verified source')
    gate=strict_json(gatefile.read_bytes())
    require(gate['scope']=='both-orders' and gate['result']=='SCOPED_MATCH'
            and gate['synthetic_fixture'] is False and gate['audit']['all_replicas_match'] is True
            and gate['audit']['all_compared_pairs_match'] is True,'G incomplete')
    out=[]
    leases=[]
    names=set()
    for i,(job,observed) in enumerate(zip(gate['jobs'],gate['audit']['observed'],strict=True)):
        name=observed['job']
        witness=clock.regrade(root,name)
        raw=root/name/'live.json'
        require(sha(raw)==witness['live_sha256']==job['live_sha256'] and
                witness['job']==observed['job_id'] and name not in names,'unbound G series')
        r=strict_json(raw.read_bytes())
        names.add(name)
        require(len(r['pairs'])==job['pair_count'] and len(r['attempts'])==job['turns']
                and r['status']=='COLLECTED' and r['pack']==gate['pin']
                and r['g_drafts'] is gate['drafts'] and job['reverse'] is (i==2),'unbound G stage')
        stage=('probe','forward','reverse')[i]
        leases.append(dict(stage=stage,receipt=job['live_sha256'],seconds=r['wall'],peaks=r['peaks'],
                      comparisons=len(r['pairs']),pulses=witness['pulses'],
                      pause_coverage_ns=witness['pause_coverage_ns'],restored_rows=observed['restored_rows']))
        for t,interval in zip(r['attempts'],witness['request_coverage_ns'],strict=True):
            tm=t['timings']
            load=t['load'] or {}
            out.append(dict(stage=stage,arm=t['mode'],tag=t['tag'],prompt=t['prompt'],tokens=len(t['ids']),
                    restored=tm['reused_tokens'],prefill_ms=tm['prompt_ms'],decode_ms=tm['decode_ms'],
                    ttft_ms=tm['first_token_ms'],total_s=t['wall'],load_bytes=load.get('bytes',0),
                    load_us=load.get('us',0),write_bytes=sum(x['bytes'] for x in t['saves']),
                    write_us=sum(x['us'] for x in t['saves']),captures=len(t['saves']),
                    pause_coverage_ns=interval))
        require(sha(raw)==job['live_sha256'],'late receipt change')
    require(len(leases)==3 and len(out)==58 and sha(gatefile)==pin,'incomplete G replay')
    totals={}
    for mode in ('off','multi','forced'):
        rows=[x for x in out if x['stage']!='probe' and x['arm']==mode]
        require(len(rows)==18,'missing real order or mode')
        totals[mode]=dict(turns=len(rows),hits=sum(x['restored']>0 for x in rows),
               median_prefill_ms=median(x['prefill_ms'] for x in rows),
               **{k:sum(x[k] for x in rows) for k in ('restored','prefill_ms','decode_ms','total_s',
                      'load_bytes','load_us','write_bytes','write_us','captures')})
    return dict(status='SCOPED_MATCH',source_sha256=pin,context=gate['context'],drafts=gate['drafts'],
                leases=leases,orders_only=totals,turns=out,promotion=False,
                scope='Ordered parity controls, includes pauses. These are not randomized brackets.')

if __name__=='__main__':
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('gate',type=Path)
    p.add_argument('pin')
    a=p.parse_args()
    print(json.dumps(analyze(a.gate.parent,a.gate,a.pin),indent=2,allow_nan=False))
