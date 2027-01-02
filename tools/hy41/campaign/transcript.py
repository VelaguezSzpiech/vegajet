# SPDX-License-Identifier: AGPL-3.0-only
"""Bind a complete native trace to each contemporaneous HTTP response and evidence file."""
import hashlib
import json
from pathlib import Path
import re
from compare import compare, require, read_trace
from canary import sha
from drain import belongs, strict_json
import proposals
import slot_policy

def canonical(x):
    return json.dumps(x,allow_nan=False,sort_keys=True,separators=(',',':'))

def same(a,b):
    return canonical(a)==canonical(b)

REPLAY_PIN='335c6adaadcbc4c1212abefca4beb7d3b2e04f11eaef92e6b67d27a6280a22de'
REPLAY_HOST='b1e361a4925b1e59ca42e39d6ce2f173240ef40e80e26a10f3239be0045c3351'

def prefix_series():
    from cases import Case,boundary
    target=boundary(2633)
    return (Case('prefix','off',target),
            Case('prefix','ram-save',target,False,'ram',12,'p1',True),
            Case('prefix','displace',boundary(1024,1229)),
            Case('prefix','ram-hit',target,False,'ram',12,'p1'),
            Case('prefix','live-hit',target,False,'live',12,'p1'))

def prefix_scope(a,report=None):
    if getattr(a,'pin',None)!=REPLAY_PIN:
        require(report is None or report.get('pack')!=REPLAY_PIN,'changed pack identity')
        return False
    if report is not None:require(report['pack']==a.pin,'changed pack identity')
    require(a.stage=='prefix' and type(a.ctx) is int and a.ctx==262144 and
            type(a.trace) is int and a.trace==2 and a.prefix_ram is True and
            a.reset is True and a.overlay is False and getattr(a,'process',None) is None
            and getattr(a,'hy41_decode',None) is None and getattr(a,'g_replay',False) is False,
            'only the raw aligned prefix diagnostic is ready')
    if report is not None:
        require(all(same(report.get(k),v) for k,v in dict(stage='prefix',context=262144,
                trace=2,stock=True,reset=True,expected_turns=5,require_pairs=True).items()),
                'different prefix run manifest')
    return True

def prefix_record(i,s,t):
    ident=prefix_series()[i].identity()
    require(same({k:s[k] for k in ident},ident) and s['finish']=='length' and
            len(s['ids'])==12 and s.get('eos') is None,'unexpected prefix case')
    source,reused=(('miss',0),('miss',0),('miss',0),('ram',2560),('snapshot',2560))[i]
    # The 1024-token displacement has no far verifier or sparse selection.
    # Its 126 reader checks and all committed ranks are still mandatory.
    shapes=({'reader':126},{}) if i==2 else (
            {'reader':126,'verify':126},{'reader':3,'verify':3})
    for field,want in zip(('tiles','selections'),shapes):
        require(len(t[field])==sum(want.values()) and all(
                sum(k[0]==phase for k in t[field])==n for phase,n in want.items()),
                'missing prefix phase or unexpected coverage')
    require(same([s['timings']['prefix_source'],s['timings']['reused_tokens']],[source,reused])
            and t['reader'] and t['reader']['at']==ident['prompt'],'wrong prefix frontier')

# Live raw controls and the separate numeric quality experiment use the same
# verified overlay. Keep the two original sealed observers for offline replay.
Q08_RAW='51eac13eee0ad28732507a6608156f6ba012c1ff228225d36a636487f7fea18a'
Q08_NUM='25bdd0b6c7e4eba198b753e417da28efd2415ab819040e959a83f23a0f9c7c8f'
Q08_ARCHIVES={
    Q08_RAW:'ras-builds/q08-raw-a',
    Q08_NUM:'ras-builds/q08-num-a',
    '6e6f6cc8a4eb57eb059993814cce929b55d0f87067eae3a58ef793a1046f6735':'q08-eval/qa-a2/raw',
    '8051723e2ca87d1ab70b4106d194a428316b48b2081f43de3a664be10862b6ea':'q08-eval/qa-a2/numeric',
}
Q08_SEALS=frozenset(Q08_ARCHIVES)
Q08_PAYLOAD='c7902111b18717391e24a12bea873b00955570f2307922900895f3eb9a1789a2'

def weight_kind(pack,stock):
    require(type(stock) is bool,'invalid stock flag')
    return 'stock' if stock else ('q08-full' if pack in Q08_SEALS else 'hybrid-first-plane')

def weight_health(h,pin,stock):
    require(h['weights']==('stock' if stock else 'uncensored'),'wrong weights at readiness')
    if pin in Q08_SEALS:
        require('overlay_sha256' in h and h['overlay_sha256']==(None if stock else Q08_PAYLOAD),
                'wrong Q08 overlay identity')
    else:
        require('overlay_sha256' not in h,'unrecognized overlay identity')

def weight_launch(r):
    kind=weight_kind(r['pack'],r['stock'])
    for args in (r['command'],r['launch']['command']):
        require(type(args) is list and all(type(x) is str for x in args) and
                [v for v in args if v.startswith('--stock')]==(['--stock'] if r['stock'] else [])
                and not any(v.startswith('--overlay') for v in args),'different stock switches')
    return kind

# Each entry is the independently sealed inventory and host, not a label
# supplied by a report. A D01-only pack has no extra code object. Combined
# packs may leave D02 unloaded when explicitly running a different arm.
DECODE_SEALS={
    '544964c7351e226b995c236390d33e55dffa95af266a0444b625394090beab19':
        ('D01','35aa696625d59b00d8e09b809bb1faf2148c188fa8809f98f332d816c4d5b6cd'),
    '704be174d26573f2cb720f1a90517250fa15e67d1591599ad12f3c4453c098ea':
        ('D02','6bb18ae1435e380f0c266a13e26218a449bfda02c9728f73cad2a1f0d69a7472'),
    'e8ee430b57a6991f64fc0b91cdcfce72b483664b4afb5cb17b8e508752fe7815':
        ('D01_D02','2fcb72f8af3ffce37c3905e1a55d997a70e076a686d9a5fd327f469353eff860'),
    'b1d841bd8a8e34e0f5b11e294f142559034440e84432e1b24b1941aba842ffbc':
        ('D01_D02_AUDIT','0992f84f80bcd15bab5505ebd705150aab6f0691162220c2e19a903e4f6833be'),
}

def decode_profile(report):
    """Reconcile both launch commands, the report and the sealed pack."""
    spec=DECODE_SEALS.get(report.get('pack'))
    launch=report.get('launch',{})
    selector=report.get('selector')
    flag='--hy41-decode'
    for args in (report.get('command',[]),launch.get('command',[])):
        require(type(args) is list and all(type(arg) is str for arg in args),
                'malformed decode argv')
        flags=[arg for arg in args if arg.startswith(flag)]
        require((spec is None and not flags) or
                (spec is not None and flags==[flag] and args[-2:]==[flag,selector]),
                'inconsistent decode launch option')
    if spec is None:
        require(selector is None and report.get('decode_tag') is None,
                'unapproved decode selector or host')
        return None
    tag,host=spec
    require(launch.get('host')==host and report.get('decode_tag')==tag and
            report.get('stage')=='protocol' and report.get('stock') is True and
            report.get('context')==1048576 and report.get('trace')==2 and report.get('reset') is True and
            selector in ('control','D01','D02','D01_D02') and
            (selector=='control' or set(selector.split('_'))<=set(tag.split('_'))),
            'unsupported sealed decode arm')
    return selector

def readiness(health,models,ctx,overlay,width=1):
    """Same typed conditions at collection and at receipt verification."""
    slot_policy.health(health,width)
    for k,v in dict(status='ok',model='hy4.1-flash',waiting=0,context=ctx,active_slots=width,
                    weights='uncensored' if overlay else 'stock').items():
        require(type(health) is dict and same(health.get(k),v),'invalid READY '+k)
    require(type(models) is dict and type(models.get('data')) is list
            and len(models['data'])==1 and type(models['data'][0]) is dict
            and same(models['data'][0].get('max_model_len'),ctx),'invalid READY models')

def clear_queue(state):
    return type(state) is dict and all(same(state.get(k),v) for k,v in dict(
        mode='managed',result='preflight_passed',blocked_by=[],jobs=[],
        queue_clear_cards=[0,1,2],requested=[0,1,2],grants_ownership=False).items())

def admission_frame(frame):
    m=re.fullmatch(rb'([1-9]\d*) ([1-9]\d*) ([1-9]\d*) 0 ([1-9]\d*)\n',frame)
    require(m and int(m[1])<=56 and int(m[2])<78 and int(m[3])<=116,
            'invalid prequeue admission or chronology')
    return int(m[4])

def digest_trace(case):
    simple=dict(case)
    for k in ('tiles','selections'):
        simple[k]=sorted(case[k].items())
    return hashlib.sha256(canonical(simple).encode()).hexdigest()

def one(log,pattern):
    matches=list(re.finditer(pattern,log,re.MULTILINE))
    require(len(matches)==1,'missing or duplicate record '+pattern[:44])
    return matches[0]

def snapshot(c,log,pack,here):
    r=c.report
    a=c.a
    read=lambda p: strict_json((a.out/p).read_bytes())
    for name,pin in c.frozen_files.items():
        require(sha(a.out/name)==pin,'evidence changed '+name)
    require(set(['ready.frame','prequeue.json','plan.json','ready.json'])<=set(c.frozen_files),
            'missing mandatory evidence hashes')
    plan=read('plan.json')
    for k in ('source_sha256','stage','command','input_hashes','trace','pack','stock','context','reset'):
        require(same(plan[k],r[k]),'plan mismatch '+k)
    require(r['source_sha256']==c._source_sha==r['input_hashes'][str(here/'live.py')],
            'collector identity mismatch')
    ready=read('ready.json')
    # Offline replays supply an archived inventory instead of live CLI options.
    # Bind the actual manifest even for a historical, stock-only checkpoint.
    seal=sha(pack/'live.sha256')
    require(r['pack']==seal==getattr(a,'pin',seal) and r['stock'] is (not a.overlay),
            'mismatched availability of overlay')
    weight_health(ready['health'],r['pack'],r['stock'])
    kind=weight_launch(r)
    require(('weight_kind' in r)==('weight_kind' in plan) and
            (seal not in Q08_SEALS or 'weight_kind' in r) and
            r.get('weight_kind',kind)==plan.get('weight_kind',kind)==kind,
            'contradictory loaded weights')
    r['guard_sha256']=sha(pack/'build/engines/hy41/guarded.py')
    r['ready_temperature']=ready['health']['temperature']
    r['ready_monotonic_ns']=r['ready_temperature'][4]
    width=slot_policy.width_of(a)
    slot_policy.check_launch(a,r,plan,c.port)
    slot_policy.health(ready['health'],width)
    require(ready['health']['context']==a.ctx and ready['health']['active_slots']==width and
            ready['health']['weights']==('uncensored' if a.overlay else 'stock'),'wrong ready receipt')
    rows=read('job.json')
    require(belongs(rows,r['job'],a.seconds) and same(rows,r['ledger_row']),'ledger mismatch')
    tag=one(log,r'^HY41 live (.*)$')
    launch=strict_json(tag[1])
    require(same(ready['launch'],launch) and same(launch,r['launch']) and launch['job']==r['job'],
            'server launch receipt mismatch')
    multipath=b'HY41 channel ' in (pack/'server.py').read_bytes()
    require(multipath==('channels' in launch),'observer pack mismatch')
    if multipath:
        require(clear_queue(read('prequeue.json')),'missing managed TP3 preflight')
        readiness(ready['health'],ready['models'],a.ctx,a.overlay,width)
        start_keys=('client_started_ns','client_started_epoch_ns','client_started_s')
        keys=(*start_keys,'ready_ns','ready_epoch_ns','ready_seconds')
        if 'health_observed_ns' in r or 'health_observed_ns' in ready['clock']:
            keys+=('health_observed_ns',)
        if 'submitted_ns' in r or 'submitted_ns' in ready['clock']:
            keys+=('submitted_ns',)
        require(same(ready['clock'],{k:r[k] for k in keys}) and
                all(same(plan[k],r[k]) for k in start_keys) and
                (r['client_started_ns'],r['client_started_epoch_ns'])==(c.started_ns,c.started_epoch_ns),
                'different client start or READY receipt')
        sample=admission_frame((a.out/'ready.frame').read_bytes())
        submitted=r.get('submitted_ns',c.started_ns)
        require(type(submitted) is int and sample<c.started_ns<=submitted<=sample+750000000,
                'invalid prequeue admission or chronology')
    root=Path(plan['command'][5]).parent
    require(root==Path('/srv/dev-bulk/builds/hy41/prod/live'),'unexpected certification launcher')
    cli=launch['command']
    require(Path(cli[0]).resolve()==Path('/usr/bin/python3').resolve(),'interpreter changed')
    expected=[cli[0],'-IB',str(root/'vegajet-run'),'serve','hy41','--model',
              strict_json((pack/'assets.json').read_text())['model'],'--port',str(c.port),'--ctx',str(a.ctx)]
    if width!=1:expected+=['--chats',str(width),'--slot-width',str(width)]
    if not a.overlay:expected+=['--stock']
    if a.trace:expected+=['--trace-committed',str(a.trace)]
    if a.reset:expected+=['--reset-far-padding']
    if a.prefix_ram:expected+=['--prefix-ram']
    if getattr(a,'g_replay',False):expected+=['--session-mib','768','--session-slots','8']
    if getattr(a,'hy41_decode',None):expected+=['--hy41-decode',a.hy41_decode]
    require(cli==expected and launch['host']==sha(pack/'build/engines/hy41/hy41_flash'),'server argv or host drift')
    require(decode_profile(r)==getattr(a,'hy41_decode',None),'decode selector mismatch')
    if getattr(a,'hy41_decode',None):
        trial=pack/'build/engines/hy41'
        extra=trial/'mod/d02/vj_hy41_d02.hsaco'
        require(sha(pack/'live.sha256')==r['pack'] and
                (trial/'decode-trial').read_text().strip()==r['decode_tag'] and
                (sha(extra)=='e2d41201f29f20fb53fb5cb765c428e232e6bcd47442523e3977e2f81cb49778'
                 if 'D02' in r['decode_tag'] else not extra.exists()),'wrong sealed decode inventory')
    name='uncensored' if a.overlay else 'stock'
    readyline=one(log,r'^ready on.*$')
    require(readyline[0]==f'ready on http://127.0.0.1:{c.port}, context {a.ctx}, {name} weights',
            'wrong ready marker')
    stop=one(log,r'^HY41 shutdown.*$')
    require(stop[0]==f"HY41 shutdown {r['job']} requested",'wrong cancellation reason')
    ex=one(log,r'^engine ended.*$')
    require(ex[0]=='engine ended with 0','unclean service exit')
    addr=one(log,r'^address check:(?! of these ).*$')
    count=re.fullmatch(r'address check: ([1-9][0-9]*) launches PASS',addr[0])
    require(count,'no unique successful launch check')
    details=list(re.finditer(r'^address check: of these .+$',log,re.M))
    require(len(details)<=1,'duplicate launch details')
    for d in details:
        detail=re.fullmatch(r'address check: of these (\d+) @walk launches with 16 rows a sending group, (\d+) with 8, each as its arm asks',d[0])
        arm=(pack/'build/engines/hy41/arm.txt').read_text().strip()
        require(detail and addr.end()<d.start()<ex.start() and 0<int(detail[1])<=int(count[1])
                and int(detail[2])==0 and '@walk@' in arm,'invalid launch details')
    peak=one(log,r'^peak HBM, junction, VrMem1 raw (\[[0-9, ]+\])$')
    final=one(log,r'^HY41 final (.*)$')
    require(tag.start()<readyline.start()<stop.start()<addr.start()<ex.start()<peak.start()<final.start(),
            'invalid service lifecycle order')
    require(not log[final.end():].strip() or not any(m in log[final.end():] for m in ['HY41','MEASURED','engine ended']),
            'trailing service traffic')
    outside=log[:readyline.start()]+log[stop.start():]
    require(not re.search(r'^(?:HY41V2|HY41DECODE|HY41ROUND|MEASURED |ROWS entry )',outside,re.M),
            'native traffic outside lease window')
    r['receipt_sha256']=dict(c.frozen_files)

def replay(c,log,pack):
    a=c.a
    r=c.report
    aligned=prefix_scope(a,r)
    if aligned:
        require(c.prefix_sent==len(r['attempts'])==5 and r['launch']['host']==REPLAY_HOST
                and sha(pack/'live.sha256')==REPLAY_PIN,'incomplete prefix replay or wrong host')
    g=getattr(a,'g_replay',False)
    if g:
        from driver import read_g_trace
        records=read_g_trace(log)
    else:
        records=read_trace(log.splitlines(True))
    names=[s['native_case'] for s in r['attempts']]
    require(list(records)==names==list(c.frozen_events) and len(names)==c.trace_count and names,
            'native request count or order')
    turns={f'turn-{i:03}.json' for i in range(len(names))}
    require({p.name for p in a.out.glob('turn-*.json')}==turns,'unexpected or missing turn artifacts')
    if not g:
        copies=proposals.parse(log)
        expected=[key for key,t in records.items() if t['end']['count']>1]
        require(list(copies)==expected and same(copies,c.frozen_copy),'proposal receipts changed')
        arm=(pack/'build/engines/hy41/arm.txt').read_text().strip()
        r['proposal_sha256']={k:v['sha256'] for k,v in copies.items()}
    grouped={}
    pairs=[]
    sources=[]
    for i,s in enumerate(r['attempts']):
        key=names[i]
        t=records[key]
        if aligned:prefix_record(i,s,t)
        file=f'turn-{i:03}.json'
        require(file in c.frozen_files,'missing turn digest')
        require(same(strict_json((a.out/file).read_bytes()),s),'turn file changed')
        require(digest_trace(t)==c.frozen_events[key],'native trace changed '+key)
        ids=list(s['ids'])+([s['eos']] if s.get('eos') is not None else [])
        require([row['id'] for row in t['rows']]==ids and all(type(v) is int for v in ids),'final native IDs disagree')
        b=t['begin']
        tm=s['timings']
        e=t['end']
        require(b['input']==s['input'] and b['prompt']==s['prompt'] and b['context']==a.ctx
                and b['kv']==(8 if a.ctx==262144 else 5) and b['reset']==int(a.reset)
                and b['detail']==int(a.trace==2) and b['source']==tm['prefix_source']
                and b['reused']==tm['reused_tokens'],'final BEGIN mismatch')
        require(e['reason']==s.get('native_stop',s['finish']) and e['count']==len(ids)
                and e['offered']==tm['drafts_offered'] and e['taken']==tm['drafts_taken'],'final END mismatch')
        if not g:
            require(b['budget']==s['budget'] and b['cache']==s['cache'] and b['drafts']==int(s['drafts']),
                    'wrong policy')
            require((t['reader'] is not None)==(b['prompt']>=512 and
                    (b['reused']==0 or b['prompt']-b['reused']>=512)) or b['reused']>0,
                    'prompt reader missing')
            breakdown=proposals.validate(t,tm,copies.get(key),arm,
                                         neural_required=a.stage=='dfly' and b['drafts'])
            if a.stage=='dfly' and b['drafts']:
                from cases import fingerprint
                require(c.dfly_prompt and fingerprint(c.dfly_prompt)==(s['sha256'],b['input'])
                        and b['budget']==64 and e['reason']=='length' and not b['reused']
                        and b['cache']=='off','unbound positional DFly canary')
                proposals.dfly_path(c.dfly_prompt,ids,copies[key])
            if breakdown:sources.append(breakdown)
        group=s['sha256'] if g else (s['sha256'],s['budget'])
        if group in grouped:
            base,left=grouped[group]
            v=compare(left,t)
            v.update(control=base['label'],label=s['label'],n=s['prompt'],commits_required=True)
            if g:v['wire_match']=all(base[k]==s[k] for k in ('ids','finish','eos','tool_sha256'))
            pairs.append(v)
        else:grouped[group]=(s,t)
    require(same(pairs,r['pairs']),'paired comparisons changed')
    r.update(pairs=pairs,native_count=len(records),event_sha256=c.frozen_events,draft_sources=sources)
