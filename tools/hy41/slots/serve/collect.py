#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Collect private raw HTTP overlap on the project-approved TP3 launcher.

Default mode reads an immutable build and serial transcript offline. A live
sample requires an explicit --live plus the standard queue and thermal gates.
These short controls cannot yield a capacity or performance certification.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import os
import sys
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
SLOTS=HERE.parent
CAMPAIGN=SLOTS.parent/'campaign'
sys.path[:0]=[str(HERE),str(CAMPAIGN),str(SLOTS)]
import live
from live import require,sha,write
from drain import strict_json
import slot_policy
import stripe_results as stripe
import ledger
import bind_http as http
import cohort
import outer
from transcript import same
BASE=live.ROOT/'cert-1229-1229'
OFFLINE=BASE/'slots/serve/sealed-tag-a4'
HERE_SHA=sha(Path(__file__))

def cases(width):
    controls=tuple(stripe.serial.controls())
    return (controls[:width], tuple(reversed(controls[-width:])))

def parse_body(home):
    p=home/'build/engines/hy41/hy41_text.py'
    spec=importlib.util.spec_from_file_location('hy41_control_text',p)
    source=importlib.util.module_from_spec(spec)
    sys.path.insert(0,str(p.parent))
    try:spec.loader.exec_module(source)
    finally:sys.path.pop(0)
    tokenizer=source.Tokenizer()
    return lambda ids,reason:http.emitted(source.Parser,tokenizer,ids,reason)

def setup(a,home):
    w=slot_policy.width_of(a)
    require(a.pin==slot_policy.PIN and 340<=a.seconds<=900,'short private probes only')
    slot_policy.inventory(a,home)
    from placement import PINS, ROOMS
    inventory=BASE/('slots/'+ROOMS[w][0]+'/room.log')
    require(sha(inventory)==ROOMS[w][1],'unbound admission reference')
    references=stripe.references(BASE)
    batches=cases(w)
    require(len(references)==4 and all(len(q)==2 for q in references.values()),
            'need two real serial references per prompt')
    paths={Path(__file__).resolve(),HERE/'bind_http.py',HERE/'placement.py',HERE/'ledger.py',HERE/'outer.py',
           HERE/'cohort.py',SLOTS/'stripe_results.py',
           ledger.STRICT, SLOTS/'compare_slots.py',SLOTS/'canary_slots.py', SLOTS/'stripe_watch.py',
           CAMPAIGN/'slot_policy.py',CAMPAIGN/'stripe_serial.py',CAMPAIGN/'crosscheck.py',
           CAMPAIGN/'postboot.py',BASE/'serialfour1a/live.json',inventory,*PINS}
    require(HERE_SHA==sha(Path(__file__)),'collector changed during setup')
    a.sources=sorted(paths)
    plan=dict(slot_width=w, reference_receipt=stripe.SERIAL_PIN, reference_job=stripe.SERIAL_JOB,
              private_inventory=slot_policy.SEALS.copy(),
              batches=[[q.identity() for q in group] for group in batches],
              expected_turns=len(batches), quality_claim=False, speed_claim=False, capacity_claim=False)
    return batches,references,parse_body(home),plan

def execute(c,index,batch):
    start,end,frame,results=cohort.run(c,index,batch)
    entry=dict(batch=index,temperature=frame,start_ns=start,end_ns=end,
               start=start/1e9,wall=(end-start)/1e9,keys=[http.identity(r['body']) for r in results])
    filename=f'wave-{index}.json'
    write(c.a.out/filename,dict(summary=entry,turns=results))
    c.bind(filename)
    c.report['attempts'].append(entry)
    print('batch',index,'native requests',entry['keys'],'elapsed',round(entry['wall'],3),flush=True)

def streams(log,r):
    raw=log.encode()
    tags=list(live.attest.CHANNEL.finditer(raw))
    require(len(tags)==2 and len(r['observer_channels'])==2,'missing split observer stream')
    original=raw[:tags[0].start()]
    stderr=raw[tags[1].end():tags[1].end()+int(tags[1][3])]
    require(hashlib.sha256(stderr).hexdigest()==r['observer_channels']['stderr']['sha256']
            and not any(m in stderr for m in (b'HY41SLOT',b'PRIVATE_MODE',b'STRIPED_')),
            'contaminated private stderr')
    require(original.count(b'HY41 shutdown ')==1 and
            original.index(b'HY41SLOT READY ')<original.index(b'ready on http://')<
            original.index(b'HY41SLOT ACCEPT ')<original.rindex(b'HY41SLOT END ')<
            original.index(b'HY41 shutdown ')<original.index(b'HY41SLOT DRAIN ')<
            original.index(b'address check:')<original.index(b'engine ended with 0'),
            'incorrect native startup or normal EOF order')
    return original,stderr

def postflight(c, log, batches, refs, text, policy):
    from placement import verify_admission
    r=c.report
    w=slot_policy.width_of(c.a)
    plan=strict_json((c.a.out/'plan.json').read_bytes())
    require(all(same(plan[k],v) and same(r[k],v) for k,v in policy.items()),
            'mutated private plan')
    require(c.a.pin==r['pack']==slot_policy.PIN and r['guard_sha256']==slot_policy.GUARD and
            r['server_rc']==0 and r['drained'] is True,'missing clean private shutdown')
    # This very short overlap control has no per-launch temperature witness.
    # Keep any interrupted run as a diagnostic only, never infer its overlap.
    require(same(r['pulses']['pause_frames'],0),'inconclusive paused short overlap probe')
    require({p.name for p in c.a.out.glob('wave-*')}=={f'wave-{i}.json' for i in range(len(batches))},
            'different batch artifact set')
    rows, requests, responses={}, {}, set()
    for i,(batch,group) in enumerate(zip(batches,r['attempts'],strict=True)):
        filename=f'wave-{i}.json'
        receipt=strict_json((c.a.out/filename).read_bytes())
        require(sha(c.a.out/filename)==c.frozen_files[filename] and
                same(group,receipt['summary']) and set(receipt)=={'summary','turns'} and
                set(group)=={'batch','temperature','start_ns','end_ns','start','wall','keys'} and
                same(i,group['batch']) and same(group['start'],group['start_ns']/1e9)
                and same(group['wall'],(group['end_ns']-group['start_ns'])/1e9),
                'misbound private interval')
        require(same(group['keys'],[http.identity(t['body']) for t in receipt['turns']]),
                'response key mismatch')
        cohort.check_wave(c,i,batch,group,receipt['turns'])
        for q, key, turn in zip(batch,group['keys'],receipt['turns'],strict=True):
            require(same(turn['case'],q.identity()) and same(turn['request'],q.request()) and
                    turn['body']['id'] not in responses and key not in rows,
                    'wrong private caller, request or duplicate response')
            rows[key]=turn
            # The adapter stamps int(time.time()) before it submits the
            # request. Use the same epoch uncertainty as attest.clocks.
            origin=r['client_started_epoch_ns']-r['client_started_ns']
            require((origin+turn['start_ns']-100_000_000)//10**9<=turn['body']['created']
                    <=(origin+turn['end_ns']+100_000_000)//10**9,'wrong HTTP creation second')
            responses.add(turn['body']['id'])
            requests[key]=ledger.Request(q.prompt,q.budget,'length',refs[q.label][i])
    def bind(key,tr):
        item=rows[key]
        require(http.bind_reply(item['body'],proof['requests'][str(key)],tr,text,
                                item['start_ns'],item['end_ns'])==12,'short raw response')
    stdout,stderr=streams(log,r)
    published={}
    for line in stderr.decode().split('\n'):
        pulse=live.attest.PULSE.fullmatch(line)
        if pulse:
            _,t,end,h,j,v,state=map(int,pulse.groups())
            require(t not in published,'repeated publication')
            published[t]=([h,j,v,state,t],end)
    cohort.check_status(r,strict_json((c.a.out/'ready.json').read_bytes()),published)
    for group in r['attempts']:
        for key in group['keys']:
            cohort.current(published,group['temperature'],rows[key]['start_ns'])
            cohort.current(published,group['temperature'],rows[key]['outbound']['call_ns'])
    traces={}
    proof=ledger.read_ledger(stdout.splitlines(True),requests,w,on_trace=lambda k,t:traces.update({k:t}))
    require(proof['all_exact'] is True and proof['cpu_fixture'] is False
            and set(traces)==set(rows) and proof['distinct_prompts']==4,'private/serial parity failure')
    for key in rows:
        require(rows[key]['body']['created']*10**9<=origin+100_000_000+
                proof['requests'][str(key)]['accepted_ns'],'HTTP key created after native acceptance')
        bind(key,traces[key])
    placement=verify_admission(stdout,stderr,w,proof)
    observed=outer.verify(placement['server'],r,*outer.parse_hardware(log))
    sup=placement['supervisor']
    require(same(sup['child_launch'],r['child_launch']) and
            r['child_launch']['before_ns']<proof['ready_ns']<=r['status_reads'][0]['start_ns'] and
            r['collection_interval_ns'][1]<=proof['drain_ns']<=r['hardware_interval_ns'][1] and
            sup['earliest_supervisor_exit_ns']<=r['hardware_interval_ns'][1],
            'unbound native service clocks')
    groups=http.overlaps(r['attempts'],rows,proof,w)
    http.handler_delivery(r,cohort.handler_windows(rows,proof),proof)
    r['private_overlap']=dict(native=proof,placement=placement,groups=groups,outer=observed,
                              exact_calls=len(rows),full_context_measured=False)
    return len(rows)

def options():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--live',action='store_true')
    p.add_argument('--pin',required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--slot-width',choices=(2,4),type=int,required=True)
    p.add_argument('--seconds',type=int,default=540)
    a=p.parse_args()
    require(bool(a.out)==a.live,'only live measurements use an output directory')
    return SimpleNamespace(**vars(a),trace=2,ctx=262144,prefix_ram=False,reset=True,
                           overlay=False,process=None,stage='protocol')

def main():
    a=options()
    batches,refs,text,policy=setup(a,live.PACK if a.live else OFFLINE)
    if not a.live:
        print(json.dumps(policy,sort_keys=True))
        return 0
    require(getattr(live,'slot_policy',None) is slot_policy,
            'shared collector does not recognize this slot policy')
    c=live.initialize(a)
    c.status_reader=cohort.status
    c.report.update(policy)
    c.final_check=lambda log:postflight(c,log,batches,refs,text,policy)
    with c.opened():
        for i,batch in enumerate(batches):execute(c,i,batch)
    require(c.report['status']=='OBSERVATION_ONLY' and
            c.report['private_overlap']['exact_calls']==a.slot_width*len(batches),
            'incomplete raw concurrency probe')
    print('PASS short raw group only',json.dumps(c.report['private_overlap']['groups']))
    return 0

if __name__=='__main__':
    os.umask(0o077)
    sys.exit(main())
