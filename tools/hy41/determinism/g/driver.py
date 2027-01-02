# SPDX-License-Identifier: AGPL-3.0-only
"""G certification turns for the sealed campaign.live.Client, no server startup."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from turns import prepare, SECTIONS
from compare import compare, parse_line, read_trace, require
from canary import write, sha
sys.path.insert(0,str(HERE.parents[1]/'campaign'))
import proposals


def read_g_trace(text):
    """Reuse the frozen row parser. Validate G provenance before mapping the
    two extra RAM labels to its existing RAM validation path, then restore
    their exact original values in memory. Never edit the original log.
    """
    originals = {}
    lines = []
    for line in text.splitlines(True):
        if line.startswith('HY41V2 BEGIN '):
            _,b = parse_line(line)
            if b['cache']=='multi':
                require(b['source'] in ('miss','session-ram') and b['reset']==1 and
                        (b['reused']==0 or b['reused']>=512 and b['reused']%128==0),
                        'invalid G source or alignment')
                originals[b['case']] = b['source']
                line = line.replace('cache=multi','cache=ram').replace('source=session-ram','source=ram')
        lines.append(line)
    traces = read_trace(lines)
    for name,source in originals.items():
        traces[name]['begin'].update(cache='multi',source=source)
    return traces


def image_bytes(n,kv):
    # The historical prompts are all in the mirrored region, before striping.
    if not n:
        return 0
    require(n%128==0 and 512<=n<=3456 and kv in (5,8),'unknown cut')
    packed=max(0,n-2048)//4*(2376 if kv==8 else 1608)
    return 3*(30*1024*1152 + 12*(64*512+2048*1152+packed+n//4*(512+144)))


@lru_cache(maxsize=32)
def page_lengths(n,kv):
    """All historical cuts precede striping. Each part is a single <4 MiB page.

    The store keeps the IDs and either one shared frame or three private
    frames per page, including a one-byte ownership mask on each frame.
    Split the bounded subset sums in two to avoid enumerating every layout.
    """
    size=image_bytes(n,kv)
    parts=[(1024*1152,30),(64*512,12),(2048*1152,12),(128*n,12),(36*n,12)]
    if n>2048:
        parts.append(((n-2048)//4*(2376 if kv==8 else 1608),12))
    require(3*sum(b*c for b,c in parts)==size and max(b for b,_ in parts)<4<<20,
            'unexpected checkpoint geometry')
    minimum=n*4+sum((b+1)*c for b,c in parts)
    def sums(rows):
        sizes={0}
        for b,c in rows:
            sizes={s+2*(b+1)*i for s in sizes for i in range(c+1)}
        return frozenset(sizes)
    return minimum,sums(parts[:3]),sums(parts[3:])


class Occupancy:
    """Replay the serial store's MRU order without retaining any disk keys."""
    LIMIT=768<<20
    SLOTS=8

    def __init__(self):
        self.images=[]

    def check(self,turn,rows,kv):
        if turn.mode=='off':
            return
        private=turn.q['cache_session']
        group=turn.q.get('cache_group')
        # Pick the longest proper prefix and preserve MRU order on ties.
        n,index=0,None
        for i,(scope,ids,_) in enumerate(self.images):
            eligible=scope==private or (group and scope==group and len(ids)<=turn.shared)
            if eligible and n<len(ids)<len(turn.ids) and ids==turn.ids[:len(ids)]:
                n,index=len(ids),i
        require(n==turn.expect,'restore impossible for resident images')
        if index is not None:
            self.images.insert(0,self.images.pop(index))
        for row in rows:
            count=row['entries']-1
            require(0<=count<=len(self.images) and count<self.SLOTS,'impossible resident count')
            size=row['resident']-sum(x[2] for x in self.images[:count])
            cut=row['cut']
            minimum,left,right=page_lengths(cut,kv)
            require(size>=minimum and any(size-minimum-b in left for b in right),
                    'impossible deduplicated image size')
            while len(self.images)>=self.SLOTS or sum(x[2] for x in self.images)+size>self.LIMIT:
                require(self.images,'unrepresentable RAM image')
                self.images.pop()
            require(len(self.images)==count,'impossible checkpoint eviction')
            scope=group if row['kind']=='group' else private
            require(scope,'missing save scope')
            self.images.insert(0,(scope,turn.ids[:cut],size))


def events(text,ctx):
    loads,saves={},defaultdict(list)
    ready = []
    active=pending=None
    capturing=False
    for line in text.splitlines():
        if line.startswith('HY41V2 '):
            event,fields=parse_line(line)
            if event=='BEGIN':
                key=fields['case']
                require(ready and active is None and
                        pending==(key if fields['cache']=='multi' else None),'G restore out of order')
                active,pending,capturing=key,None,True
            else:
                require(active==fields['case'],'unrelated native frame')
                capturing=False
                if event=='END':active=None
            continue
        if 'GSESSION' not in line:
            continue
        if line.startswith('GSESSION READY '):
            ready.append(line)
            continue
        m=re.fullmatch(r'GSESSION LOAD case=(ask-[0-9a-f]{12}) cut=(\d+) source=(miss|session-ram) bytes=(\d+) us=(\d+)',line)
        if m:
            name,cut,source,n,us=m.groups()
            require(ready and active is None and pending is None and name not in loads,
                    'duplicate or misordered G restore')
            pending=name
            loads[name]=dict(cut=int(cut),source=source,bytes=int(n),us=int(us))
            continue
        m=re.fullmatch(r'GSESSION SAVE case=(ask-[0-9a-f]{12}) cut=(\d+) kind=(group|private) kept=([01]) bytes=(\d+) us=(\d+) entries=(\d+) resident=(\d+)',line)
        require(m,'malformed G event')
        name,cut,kind,kept,n,us,count,resident=m.groups()
        require(name==active and capturing and name in loads,'misordered G capture')
        require(kept=='1' and 0<int(count)<=8 and 0<int(resident)<=768*1048576,
                'skipped or over-budget G checkpoint')
        saves[name].append(dict(cut=int(cut),kind=kind,bytes=int(n),us=int(us),
                                entries=int(count),resident=int(resident)))
    require(pending is None and active is None and
            ready==[f'GSESSION READY slots=8 mib=768 context={ctx}'],'wrong G host identity')
    return loads,saves


def check_events(name,turn,loads,saves,kv):
    if turn.mode=='off':
        require(name not in loads and name not in saves,'G work on off request')
        return dict(load=None,saves=[])
    load=loads[name]
    source='session-ram' if turn.expect else 'miss'
    require(load['cut']==turn.expect and load['source']==source and
            load['bytes']==image_bytes(turn.expect,kv),'G restore accounting mismatch')
    cuts={((len(turn.ids)-1)//128)*128:'private'}
    if turn.shared:
        cuts[turn.shared//128*128]='group'
    rows=saves.get(name,[])
    require([(r['cut'],r['kind']) for r in rows]==[(n,cuts[n]) for n in sorted(cuts) if n>turn.expect],
            'missing or unexpected capture')
    require(all(r['bytes']==image_bytes(r['cut'],kv) for r in rows),'wrong G capture byte count')
    return dict(load=load,saves=rows)


def canonical_tools(choice):
    def unique(pairs):
        obj={}
        for k,v in pairs:
            require(k not in obj,'duplicate tool argument')
            obj[k]=v
        return obj
    calls=[]
    ids=set()
    message=choice['message']
    if 'tool_calls' in message:
        require(type(message['tool_calls']) is list and message['tool_calls'],'empty tool field')
    for call in message.get('tool_calls',[]):
        require(set(call)=={'id','type','function'} and
                re.fullmatch('call_[0-9a-f]{24}',call['id']) and call['id'] not in ids,
                'bad tool transport ID or shape')
        ids.add(call['id'])
        f=call['function']
        require(set(f)=={'name','arguments'} and type(f['arguments']) is str,'bad tool encoding')
        args=json.loads(f['arguments'],object_pairs_hook=unique)
        require(call['type']=='function' and isinstance(f['name'],str) and
                isinstance(args,dict),'invalid delivered tool')
        calls.append([f['name'],args])
    require(bool(calls)==(choice['finish_reason']=='tool_calls'),'inconsistent tool terminal')
    return hashlib.sha256(json.dumps(calls,sort_keys=True,allow_nan=False).encode()).hexdigest()


def replay_choice(turn,ids,reason):
    """Reconstruct the native response independently. Retain no transcript text."""
    parser=turn.parser()
    out={'reasoning':'','content':''}
    for token in ids:
        for kind,piece in parser.feed(token):
            require(kind in out,'tool exposed before terminal')
            out[kind]+=piece
    for kind,piece in parser.end(reason):
        if kind!='tool':
            out[kind]+=piece
    m=dict(role='assistant',content=out['content'] or (None if parser.calls else ''))
    if out['reasoning']:m['reasoning_content']=out['reasoning']
    if parser.calls:
        require(reason=='stop','tool calls cannot terminate on length')
        m['tool_calls']=[{k:v for k,v in c.items() if k!='index'} for c in parser.calls]
    return dict(index=0,finish_reason='tool_calls' if parser.calls else reason,message=m)


def wire(choice):
    require(set(choice)=={'index','finish_reason','message'} and type(choice['index']) is int
            and choice['index']==0,'wrong choice index')
    text={k:v for k,v in choice['message'].items() if k!='tool_calls'}
    digest=hashlib.sha256(json.dumps(text,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return dict(finish=choice['finish_reason'],tool_sha256=canonical_tools(choice),message_sha256=digest)


def counter(tr,tm,receipt,arm):
    proposals.validate(tr,tm,receipt,arm)
    if not tr['begin']['drafts']:
        require(tm['rounds']==tr['end']['count']-1 and not tm['drafts_taken'] and
                not tm['drafts_offered'],'nonzero draft traffic in G raw control')
    return receipt['sha256'] if receipt else None


def validate(turn,case,reply,ctx,detail):
    ident=turn.identity()
    n=len(turn.ids)
    kv=8 if ctx==262144 else 5
    source='session-ram' if turn.expect else 'miss'
    require(case['begin']==dict(prompt=n,input=ident['input'],context=ctx,kv=kv,budget=8,
            drafts=int(ident['drafts']),cache=ident['cache'],source=source,reused=turn.expect,
            reset=1,detail=int(detail)), 'trace identity or reuse mismatch')
    require(case['reader'] is not None,'reader was bypassed after a hit')
    e=case['end']
    proposed=[x['id'] for x in case['rows']]
    eos=e['reason']=='stop'
    require((proposed[-1] in turn.stops)==eos and not set(proposed[:-1]).intersection(turn.stops),
            'invalid EOS sequence')
    ids=reply['token_ids']
    require(isinstance(ids,list) and all(type(t) is int for t in ids) and
            ids==(proposed[:-1] if eos else proposed),'native and returned IDs differ')
    choice, = reply['choices']
    expected=wire(replay_choice(turn,ids,e['reason']))
    require(wire(choice)==expected,'wire/native message, tools or stop mismatch')
    tm=reply['timings']
    require(tm['prefix_source']==source and tm['reused_tokens']==turn.expect and
            tm['drafts_offered']==e['offered'] and tm['drafts_taken']==e['taken'] and
            tm['rounds']+e['taken']==len(proposed)-1, 'draft or reuse accounting mismatch')
    usage=reply['usage']
    require(usage['prompt_tokens']==n and usage['completion_tokens']==len(ids) and
            usage['total_tokens']==n+len(ids) and
            usage['prompt_tokens_details']['cached_tokens']==turn.expect,'wrong usage')
    return dict(ids=ids,usage=usage,timings=tm,**expected,
                native_stop=e['reason'],eos=proposed[-1] if eos else None)


def run_turns(client,project,build,section='all',drafts=False,reverse=False):
    """Use only the already opened campaign client and its own lease deadline."""
    a=client.a
    require(section in SECTIONS and not (reverse and section=='probe'),'invalid G order')
    require(a.ctx in (262144,1048576) and a.trace in (1,2) and a.reset and not a.overlay,
            'G requires a stock, corrected, traced native profile')
    require(not client.report['attempts'] and not client.report['pairs'],'G needs a fresh process')
    health=client.request('/health')
    require(health.get('g_session_mib')==768 and health.get('g_session_slots')==8 and
            health.get('context')==a.ctx and health.get('weights')=='stock' and
            health.get('active_slots')==1,'wrong G session configuration')
    build=Path(build).resolve()
    require((build/'g-ram').read_text().strip()=='1','missing staged G marker')
    inputs=prepare(Path(project).resolve(),build,section,drafts,reverse)
    arm=(build/'arm.txt').read_text().strip()
    report=client.report
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    require(re.fullmatch(r'[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}',boot),
            'missing common boot identity')
    report.update(g_section=section,g_reverse=reverse,g_drafts=drafts,
                  g_boot_sha256=hashlib.sha256(boot.encode()).hexdigest(),
                  g_source_sha256={p.name:sha(p) for p in (Path(__file__),HERE/'turns.py',
                        HERE.parent/'compare.py',build/'runtime.sha256')})
    baselines={}
    storage=Occupancy()
    names=[]
    for turn in inputs:
        frame=client.cool()
        require(client.end-time.monotonic() > len(turn.ids)/110+8/30+4,
                'insufficient guarded lease time for G turn')
        index=len(report['attempts'])
        record=dict(**turn.identity(),temperature=frame,start=time.monotonic())
        report['attempts'].append(record)
        try:
            reply=client.request('/v1/chat/completions',turn.q)
        except Exception:
            # Never include an untrusted error body, tool text or capability.
            record['failed']=True
            raise ValueError(f'G request failed at {record["label"]}') from None
        record['wall']=time.monotonic()-record['start']
        text=client.log.read_text(errors='replace')
        traces=read_g_trace(text)
        require(len(traces)==index+1 and list(traces)[:-1]==names,'missing trace or unrelated traffic')
        name=next(reversed(traces))
        names.append(name)
        client.trace_count=len(names)
        case=traces[name]
        record['native_case']=name
        record.update(validate(turn,case,reply,a.ctx,a.trace==2))
        loads,saves=events(text,a.ctx)
        require(set(loads)=={s['native_case'] for s in report['attempts'] if s['mode']!='off'} and
                set(saves)<=set(loads),'orphaned checkpoint or missing restore')
        record.update(check_events(name,turn,loads,saves,case['begin']['kv']))
        storage.check(turn,record['saves'],case['begin']['kv'])
        client.remember(name,case)
        if name not in client.frozen_copy:
            proposals.capture(client,name,case)
        record['proposal_sha256']=counter(case,record['timings'],client.frozen_copy.get(name),arm)
        write(a.out/f'turn-{index:03}.json',record)
        client.bind(f'turn-{index:03}.json')
        group=record['sha256']
        if group in baselines:
            base,left=baselines[group]
            v=compare(left,case)
            v.update(control=base['label'],label=record['label'],n=len(turn.ids),commits_required=True,
                     wire_match=all(base[k]==record[k] for k in ('ids','finish','eos','tool_sha256')))
            report['pairs'].append(v)
        else:
            baselines[group]=(record,case)
        print('G turn',record['label'],'input',record['prompt'],'restored',turn.expect,
              'captures',len(record['saves']),flush=True)
    require(len(report['attempts'])==len(inputs),'incomplete G batch')
    require(client.frozen_copy==proposals.parse(client.log.read_text()),'proposal receipt changed')
    report['g_scope']='paired' if section in ('probe','paired','all') else 'single-mode'
    if any(not v['diagnostic_match'] or not v['wire_match'] for v in report['pairs']):
        report['g_verdict']='HOLD_DRIFT'
        raise ValueError('G comparison has a diagnostic, committed or wire mismatch')
    report['g_verdict']='OBSERVED_MATCH' if report['g_scope']=='paired' else 'SINGLE_MODE'
