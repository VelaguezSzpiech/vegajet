#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Export diagnostics from pinned serial HY41 leases. No advancement of a release gate."""
import argparse
import csv
from pathlib import Path
import math
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosscheck
from adapter_timing import timing_records
from live import require,sha,attest,drain,proposals
from transcript import same

def data(p):
    return drain.strict_json(p.read_bytes())

def turn(row,t,trace,logged,src):
    """Align the service's reported rate with committed, client-visible tokens."""
    tm=t['timings']
    ids=t['ids']
    n=t['prompt']
    m=len(ids)
    eos=t.get('eos')
    native=ids+([eos] if eos is not None else [])
    begin,end=trace['begin'],trace['end']
    require(same(logged,dict(prompt_tokens=n,completion_tokens=m,**tm)),'adapter timing drift')
    require([v['id'] for v in trace['rows']]==native and
            begin['input']==t['input'] and begin['prompt']==n and begin['budget']==t['budget'] and
            begin['context']==row['context'] and begin['kv']==row['kv'] and
            begin['source']==tm['prefix_source'] and begin['reused']==tm['reused_tokens'] and
            begin['reset']==int(row['reset']) and begin['detail']==int(row['trace']==2)
            and begin['drafts']==int(t['drafts']) and begin['cache']==t['cache'] and
            end['count']==len(native) and end['reason']==t.get('native_stop',t['finish']) and
            end['offered']==tm['drafts_offered'] and end['taken']==tm['drafts_taken'],'native disagreement')
    require(same(t['usage'],dict(prompt_tokens=n,completion_tokens=m,total_tokens=n+m,
            prompt_tokens_details=dict(cached_tokens=tm['reused_tokens']))),'usage drift')
    for x in ('prompt_ms','decode_ms','first_token_ms','queue_ms'):
        require(type(tm[x]) in (int,float) and math.isfinite(tm[x]) and tm[x]>=0,'invalid time '+x)
    wall=t['wall']
    require(type(wall) in (float,int) and math.isfinite(wall) and 0<wall<=row['lease_s']
            and tm['prompt_ms']<=tm['first_token_ms']+1 and tm['queue_ms']<=tm['first_token_ms']+1
            and tm['first_token_ms']+tm['decode_ms']<=1000*wall+2,'request time disagreement')
    rounds=tm['rounds']
    offered=tm['drafts_offered']
    taken=tm['drafts_taken']
    require(rounds+taken==len(native)-1 and 0<=taken<=offered and
            src['case']==t['native_case'] and src['model_offered']+src['copy_offered']==offered and
            src['model_taken']+src['copy_taken']==taken,'speculative accounting mismatch')
    rate=tm.get('tokens_per_second')
    if m>1:
        require(tm['decode_ms']>0 and rate==round(1000*(m-1)/tm['decode_ms'],1),'decode rate mismatch')
    else:
        require(rate is None,'rate for one or fewer visible tokens')
    return dict(row,case=t['native_case'],label=t['label'],prompt_sha256=t['sha256'],
                prompt=n,limit=t['budget'],visible=m,committed=len(native),finish=t['finish'],
                eos=eos,drafted=t['drafts'],cache=t['cache'],queue_ms=tm['queue_ms'],
                ttft_ms=tm['first_token_ms'],read_ms=tm['prompt_ms'],reused=tm['reused_tokens'],
                source=tm['prefix_source'],decode_ms=tm['decode_ms'],decode_tps=rate,
                request_s=wall,request_tps=m/wall,rounds=rounds,
                commits_per_round=(len(native)-1)/rounds if rounds else None,
                offered=offered,taken=taken,rejected=offered-taken,
                copy_offered=src['copy_offered'],copy_taken=src['copy_taken'],
                neural_offered=src['model_offered'],neural_taken=src['model_taken'])

def load(path,pin):
    info,events=crosscheck.load(path)
    require(re.fullmatch('[a-f0-9]{64}',pin) and pin==info['receipt'],'untrusted receipt')
    r=data(path/'live.json')
    text=(path/'server.log').read_text()
    require(r['job']==info['job'] and r['stock']==info['stock'] and
            r['server_sha256']==info['server'] and sha(path/'live.json')==pin,'changed source')
    require(drain.belongs(r['ledger_row'],r['job'],int(r['command'][2])) and
            same(data(path/'job.json'),r['ledger_row']),'missing broker closure')
    attest.published(r)
    require(r['guard_sha256'] in attest.TIMED_GUARDS and r['child_launch'] and
            r['launch']['host'] and r['context'] in (262144,524288,1048576),'untimed launch')
    require(r['reset'] and r['trace'] in (1,2) and r['expected_turns']==len(events)==r['native_count'],
            'missing reset, trace or turn')
    adapter=timing_records(text)
    require(len(adapter)==len(events),'adapter count')
    sources={x['case']:x for x in r['draft_sources']}
    require(len(sources)==len(r['draft_sources']) and
            list(sources)==[t['native_case'] for t,e in zip(r['attempts'],events,strict=True) if e['end']['count']>1],
            'missing or duplicated draft sources')
    copies=proposals.parse(text)
    require({k:v['sha256'] for k,v in copies.items()}==r['proposal_sha256'],'proposal drift')
    row=dict(folder=path.name,job=r['job'],receipt=pin,stage=r.get('fixture',{}).get('stage',r['stage']),
             status=r['status'],pack=r['pack'],host=r['launch']['host'],selector=r.get('selector'),
             stock=r['stock'],weight_kind=info['weight_kind'],
             context=r['context'],kv=8 if r['context']==262144 else 5,
             trace=r['trace'],reset=r['reset'],lease_s=r['wall'],ready_s=r['ready_seconds'],
             peak_hbm=r['peaks'][0],peak_junction=r['peaks'][1],peak_vrmem=r['peaks'][2],
             paused_frames=r['pulses']['pause_frames'])
    out=[]
    for i,(t,e,(x,split)) in enumerate(zip(r['attempts'],events,adapter,strict=True)):
        file=f'turn-{i:03}.json'
        require(same(t,data(path/file)) and r['evidence_sha256'][file]==sha(path/file),'turn drift')
        src=sources.get(t['native_case'])
        if src is None:
            require(e['end']['count']==1,'missing draft summary')
            src=dict(case=t['native_case'],copy_offered=0,copy_taken=0,model_offered=0,model_taken=0)
        out.append(turn(dict(row,turn_in_lease=i,split_engram_log=split),t,e,x,src))
    require(sha(path/'live.json')==pin and sha(path/'server.log')==info['server'],'late change')
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('receipts',nargs='+',help='name=sha256 of retained live.json')
    a=parser.parse_args()
    jobs=set()
    rows=[]
    for entry in a.receipts:
        name,pin=entry.split('=')
        require(re.fullmatch(r'[a-z0-9][a-z0-9_-]{1,63}',name),'bad folder')
        batch=load(a.base/name,pin)
        require(batch and batch[0]['job'] not in jobs,'duplicate or empty lease')
        jobs.add(batch[0]['job'])
        rows.extend(batch)
    writer=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__=='__main__':main()
