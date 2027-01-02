#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-lease committed traces. Keep cold, repeated and cache-hit diagnostics distinct."""
import argparse
import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).absolute().parent))
import live
import postboot as p
from live import require,sha,read_trace,compare
from transcript import digest_trace, weight_health, weight_launch, same, one, readiness, snapshot, DECODE_SEALS, Q08_SEALS, Q08_ARCHIVES, REPLAY_PIN

CONTROL={
    'r2633b':'c63afe8dffea8892b1973c9c2dd868a08ccdc76de68132fd13c96bf4cf6e0bb3',
    'r3497b':'c02df5fb58449d2abe9bff593f9649859ff50e8160552e5fa7f3adeda41ccd87'
}
CONTROL_RECEIPTS={
    'r2633b':'2b258f281a8d27fd367be2af8f53fe0f1e57b9678de97c5bc3d8c105ed39367b',
    'r3497b':'b3b907e5e88955d08daaa1a07e09f7cfc3e0bb0dfea6ca7eac966f96c4ac3d97'}
INVENTORIES={
    p.SEAL:'live5-readonly',p.PULSE_SEAL:'live6-readonly',p.CHANNEL_SEAL:'live6j-readonly',
    p.TIMED_SEAL:'live6k-readonly',p.SPLIT_SEAL:'live6l-readonly',p.PAIRED_SEAL:'live6n-readonly',
    REPLAY_PIN:'raw/boot1511/channels5-a/replay',
    '83c7d6e29dd660937c52ecf6b2ae4bf8ce1495c814b4a79f5783d09b31b25377':'raw/boot1511/channels5-a/cancel',
    '33a994aa1301012249f5ae65c1efca5c43a785c6622e52cf68905bcd0eedfea1':'tools/boot1511/num3-a/baseline',
    'e87958e59cc0ed527e4507eb914f8e1c968a391b9a776a01c0f20370ab0d2bf7':'tools/boot1511/num3-a/cancel',
    'd6f15984b240019dfa5300b7af6e8593879ed376c61d75a98711fa350ef5bbc9':'ras-builds/num7r-a',
    '0bce1171b63ce2ac4fe5dde56b0a45199650e2bd5be3ceab15af8814e263abcf':'ras-builds/raw6r-a',
    **Q08_ARCHIVES,
    **{seal:'dseal6/'+spec[0]+'-candidate' for seal,spec in DECODE_SEALS.items()},
}

def verify_identity(root,r,log):
    """Reconstruct both actual commands and weight selection from an archived inventory."""
    need={'plan.json','ready.json','job.json','server.log','ready.frame','prequeue.json'}
    require(need<=r['evidence_sha256'].keys(),'missing admission evidence')
    frozen={key:d for key,d in r['evidence_sha256'].items() if key not in ('server.log','job.json')}
    require(same(frozen,r['receipt_sha256']) and r['server_sha256']==r['evidence_sha256']['server.log'],
            'altered collection commitment')
    require([d for name,d in r['input_hashes'].items() if Path(name).parts[-4:]==
            ('tools','hy41','campaign','live.py')]==[r['source_sha256']],
            'missing or substituted collector commitment')
    read=lambda file:live.drain.strict_json((root/file).read_bytes())
    plan,ready=read('plan.json'),read('ready.json')
    for k in ('pack','stock','stage','source_sha256','command','context','trace','reset','input_hashes'):
        require(same(plan[k],r[k]),'plan discrepancy '+k)
    for k in ('expected_turns','require_pairs'):
        require(same(plan.get(k),r.get(k)),'plan discrepancy '+k)
    pin=r['pack']
    require(pin in INVENTORIES,'unrecognized comparison pack')
    pack=p.ROOT/INVENTORIES[pin]
    require(sha(pack/'live.sha256')==pin,'wrong comparison inventory')
    contents={name:d for d,name in (s.split(maxsplit=1) for s in (pack/'live.sha256').read_text().splitlines())}
    for name in ('live.sha256','server.py','serve.sh','vegajet-run','assets.json','build/engines/hy41/runtime.sha256'):
        require(r['input_hashes'][str(live.PACK/name)]==sha(pack/name)==
                (pin if name=='live.sha256' else contents[name]),'missing immutable launch input '+name)
    guard=contents['build/engines/hy41/guarded.py']
    require((pin==p.SEAL and 'guard_sha256' not in r) or r.get('guard_sha256')==guard,
            'wrong guard for archived inventory')
    if pin in Q08_SEALS:
        require(guard==r['guard_sha256']==live.attest.PAIRED_GUARD and
                r['launch'].get('channels')==1,'full overlay demands the paired supervisor')
    rows=[live.drain.strict_json(x[len('HY41 live '):]) for x in log.splitlines() if x.startswith('HY41 live ')]
    require(len(rows)==1 and same(rows[0],ready['launch']) and same(rows[0],r['launch'])
            and r['job']==rows[0]['job'] and rows[0]['host']==contents['build/engines/hy41/hy41_flash'],
            'inconsistent logged launch')
    out=r['command']
    require(len(out)>=8 and re.fullmatch('[1-9][0-9]{0,4}',out[6]) and int(out[6])<=65535,
            'incorrect launch port')
    job=read('job.json')
    require(same(r['ledger_row'],job) and live.drain.belongs(job,r['job'],int(out[2])),'wrong drained job')
    model=live.drain.strict_json((pack/'assets.json').read_bytes())['model']
    outer=[str(live.PROJECT/'card.sh'),'live',str(job['max_sec']),'30','--',str(live.PACK/'serve.sh'),
           out[6],str(r['context'])]
    inner=['/usr/bin/python3','-IB',str(live.PACK/'vegajet-run'),'serve','hy41','--model',model,
           '--port',out[6],'--ctx',str(r['context'])]
    if r['stock']:
        outer+=['--stock']
        inner+=['--stock']
    tracing=['--trace-committed',str(r['trace'])]
    reset=['--reset-far-padding'] if r['reset'] else []
    extra=['--prefix-ram'] if '--prefix-ram' in out else []
    if pin in DECODE_SEALS:extra+=['--hy41-decode',r['selector']]
    require(out==outer+reset+tracing+extra and rows[0]['command']==inner+tracing+reset+extra,
            'inconsistent model view or argv')
    if pin!=p.SEAL:
        # Replay the collector's lifecycle, READY, arena address-check,
        # supervisor and immutable-launch checks without trusting current
        # working-tree or currently deployed binary identities.
        args=SimpleNamespace(out=root,ctx=r['context'],pin=pin,seconds=job['max_sec'],
            overlay=not r['stock'],trace=r['trace'],reset=r['reset'],prefix_ram='--prefix-ram' in out,
            stage=r['stage'],hy41_decode=r.get('selector'))
        holder=SimpleNamespace(report=copy.deepcopy(r),a=args,port=int(out[6]),frozen_files=frozen,
            _source_sha=r['source_sha256'],started_ns=r.get('client_started_ns'),
            started_epoch_ns=r.get('client_started_epoch_ns'))
        snapshot(holder,log,pack,live.HERE)
        require(same(holder.report,r),'changed archived lifecycle')
    kind=weight_launch(r)
    weight_health(ready['health'],pin,r['stock'])
    readiness(ready['health'],ready['models'],r['context'],not r['stock'])
    declaration=one(log,r'^ready on.*$')
    label='stock' if r['stock'] else 'uncensored'
    require(declaration[0]==f"ready on http://127.0.0.1:{out[6]}, context {r['context']}, {label} weights"
            and log.count('ready on ')==1,'wrong ready marker')
    launched=one(log,r'^HY41 live .*$')
    shutdown=one(log,r'^HY41 shutdown.*$')
    ended=one(log,r'^engine ended.*$')
    require(shutdown[0]==f"HY41 shutdown {r['job']} requested" and ended[0]=='engine ended with 0'
            and launched.start()<declaration.start()<shutdown.start()<ended.start()
            and not re.search(r'^(?:HY41V2|HY41DECODE|HY41ROUND|MEASURED |ROWS entry )',
                              log[:declaration.start()]+log[shutdown.start():],re.M),
            'unexpected service order or traffic')
    require(('weight_kind' in r)==('weight_kind' in plan) and
            (pin not in Q08_SEALS or 'weight_kind' in r) and
            r.get('weight_kind',kind)==plan.get('weight_kind',kind)==kind,
            'weight classification mismatch')
    if kind=='hybrid-first-plane':
        require(pin in (p.PULSE_SEAL,p.PAIRED_SEAL),'unregistered hybrid pack')
        if pin==p.PULSE_SEAL:
            require(sha(root/'live.json')=='f3a74feadbbb44e57aeed696e0a122336f157fd616ad510a88a634772d4f7b61'
                    and r['server_sha256']=='224652821ad3c6071cc35c1fcafacf308e90f2322064c29d1c5ce7acf9b98da2',
                    'unregistered historical hybrid observation')
    overlay=[line.encode() for line in log.splitlines() if 'OVERLAY' in line]
    require(overlay==list(live.attest.OVERLAYS.get(kind,())),'weight coverage or order mismatch')
    return kind

def bind_turns(root,r,traces):
    require(type(r['trace']) is int and r['trace'] in (1,2) and type(r['reset']) is bool
            and type(r['native_count']) is int and type(r['expected_turns']) is int and
            r['expected_turns']==r['native_count']==len(r['attempts'])==len(traces),
            'incomplete raw trace')
    expected={f'turn-{i:03}.json' for i in range(len(traces))}
    require({k for k in r['receipt_sha256'] if k.startswith('turn-')}==expected,
            'different turn file set')
    groups={}
    comparisons=[]
    for i,(name,entry) in enumerate(traces.items()):
        record=r['attempts'][i]
        path=f'turn-{i:03}.json'
        require(path in r['receipt_sha256'] and same(record,live.drain.strict_json((root/path).read_bytes()))
                and name==record['native_case'],'unbound HTTP turn')
        t=record['timings']
        ids=record['ids']+([record['eos']] if record.get('eos') is not None else [])
        require(record['finish']==entry['end']['reason'] and
                (record['finish']=='stop')==(record.get('eos') is not None) and
                (record.get('eos') is None or record['eos'] in (120000,120025)) and
                not set(record['ids']).intersection((120000,120025)),
                'different wire and native stop or unexpected EOS')
        # A reader omission in a detail-1 trace still loses an independent
        # set of rank winners even when the visible response is unchanged.
        used=t['reused_tokens']
        reader=(record['prompt']>=512 and
                (r['pack']==REPLAY_PIN or record['prompt']-used>=512))
        require((entry['reader'] is not None)==reader,'wrong prompt reader coverage')
        require(type(record['drafts']) is bool and same(entry['begin'],dict(
                    input=record['input'],prompt=record['prompt'],budget=record['budget'],
                    context=r['context'],kv=8 if r['context']==262144 else 5,
                    drafts=int(record['drafts']),cache=record['cache'],source=t['prefix_source'],
                    reused=t['reused_tokens'],detail=int(r['trace']==2),reset=int(r['reset']))) and
                same(entry['end'],dict(count=len(ids),reason=record.get('native_stop',record['finish']),
                    offered=t['drafts_offered'],taken=t['drafts_taken'])) and
                same(ids,[row['id'] for row in entry['rows']]),'turn policy or completion drift')
        group=record['sha256'],record['budget']
        if group in groups:
            left,base=groups[group]
            row=compare(base,entry)
            row.update(control=left,label=record['label'],n=record['prompt'],commits_required=True)
            comparisons.append(row)
        else:groups[group]=(record['label'],entry)
    if r['stage']!='protocol':
        require(type(r['require_pairs']) is bool and (not r['require_pairs'] or comparisons)
                and same(comparisons,r['pairs']),'unreproducible raw comparisons')
        status=('HOLD_DRIFT' if any(not t['commits_match'] for t in comparisons) else
                'HOLD_STATE' if any(not t['diagnostic_match'] for t in comparisons) else
                'COLLECTED' if comparisons else 'OBSERVATION_ONLY')
        require(status==r['status'],'incorrect comparison verdict')

def load(root):
    legacy=root.name in CONTROL
    path=root/('result.json' if legacy else 'live.json')
    receipt=sha(path)
    r=live.drain.strict_json(path.read_bytes())
    log=root/'server.log'
    digest=sha(log)
    require(r['server_sha256']==digest,'changed server transcript')
    if legacy:
        require(digest==CONTROL[root.name] and receipt==CONTROL_RECEIPTS[root.name],
                'historical control substitution')
        kind='stock'
    else:
        require(r.get('status') in ('COLLECTED','OBSERVATION_ONLY','HOLD_DRIFT','HOLD_STATE')
                and r['drained'] is True and r['server_rc']==0 and 'error' not in r and
                not r.get('shutdown_errors'),'incomplete input')
        for k,v in r['evidence_sha256'].items():
            require(Path(k).name==k and sha(root/k)==v,'changed receipt '+k)
        raw=log.read_text()
        kind=verify_identity(root,r,raw)
        observed=copy.deepcopy(r)
        live.attest.telemetry(observed,raw)
        if r['pack']==p.SEAL:
            require(receipt in ('9eaec98c8d15f5490b5654559d8c00bbe48e116600b21d46e767514dc109d95a',
                                '3a96db1acb9a98ca4fc27dac37a57670baf5ff8f0aad33d30cdbe3ca2cb57d07'),
                    'unregistered pre-channel measurement')
            # Only these two pinned pilot reports predate the interval summary.
            del observed['hardware_interval_ns']
        require(same(observed,r),'inconsistent saved telemetry summaries')
        if 'observer_channels' in r:
            for k,v in r['observer_channels'].items():
                f=live.ROOT/'prod'/(k+'.'+r['job']+'.log')
                require(v['sha256']==sha(f) and v['bytes']==f.stat().st_size,'missing observer source')
    with log.open() as stream:traces=read_trace(stream)
    if not legacy:
        bind_turns(root,r,traces)
        require([s['native_case'] for s in r['attempts']]==list(traces)
                and {k:digest_trace(v) for k,v in traces.items()}==r['event_sha256'],
                'unbound native evidence')
    require(sha(path)==receipt and sha(log)==digest,'late archive change')
    return dict(job=r['job'],receipt=receipt,stock=legacy or r['stock'],weight_kind=kind,
                server=digest),list(traces.values())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('left',type=Path)
    parser.add_argument('right',type=Path)
    parser.add_argument('--raw-only',action='store_true')
    parser.add_argument('--all-right',action='store_true')
    a=parser.parse_args()
    left,x=load(a.left)
    right,y=load(a.right)
    require(left['job']!=right['job'],'same lease')
    require(left['weight_kind']==right['weight_kind'],'cross-weight comparisons are quality-only')
    entries=[]
    def key(t):
        return tuple(t['begin'][k] for k in ('input','prompt','budget','context','kv','detail'))
    for i,base in enumerate(x):
        for j,candidate in enumerate(y):
            if key(base)!=key(candidate):continue
            if a.raw_only and any(t['begin']['drafts'] or t['begin']['cache']!='off'
                                  for t in (base,candidate)):continue
            verdict=compare(base,candidate,raw_off=a.raw_only)
            entries.append(dict(left_turn=i,right_turn=j,prompt=base['begin']['prompt'],**verdict))
    require(entries,'no aligned comparisons')
    if a.all_right:require(len({v['right_turn'] for v in entries})==len(y),'unpaired target')
    ok=all(v['diagnostic_match'] for v in entries)
    print(json.dumps(dict(source=left,target=right,aligned=entries,complete=ok),indent=2))
    return int(not ok)

if __name__=='__main__':sys.exit(main())
