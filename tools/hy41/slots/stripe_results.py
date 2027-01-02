#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Validate native four-slot mode, allocation receipts, event order and trace alignment."""
from collections import Counter
import math
from pathlib import Path
import re
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'campaign')]
from compare_slots import parse_line,require,read_trace,compare,SUMMARY,STEP,RESULT
import canary_slots as probe
import stripe_serial as serial
import crosscheck
from transcript import same

SERIAL_PIN='dbd3845fa4b390c7a2ae3d6ab18ca47378533b0c8b28c81f90dde224ed4de284'
SERIAL_JOB='ed0c32abeb394fe49b5f7306940c3277'
MODE='PRIVATE_MODE slots=4 replicated=0 draft_loaded=1 speculation=0 serving=0'
LAYERS=(0,*range(1,42,4))
WIDTH=4
TOKENS=12
SLOTS={c.label:c for c in serial.controls()}
NAMES=tuple(SLOTS)
LOCAL_EXTRA=1458456576
PUBLIC=1853964288
BO_SIZE=PUBLIC//len(LAYERS)
CAP=32264765440
RESERVE=209715200
BOUND=f'BOUNDED_ROOM slots=4 context=262144 bytes={CAP} reserve={RESERVE}'
LOCAL=tuple(base+LOCAL_EXTRA for base in probe.BASE)
TOTAL=tuple(n+PUBLIC for n in LOCAL)
# r2633b archived loader counts. Public BOs are separate from this slab.
BEHIND=tuple(n+LOCAL_EXTRA for n in (3450465280,3450251776,3440585216))
LOCK='ORDER of the weights: decode, 477 + 477 + 477 places held'
DRAFT='draft weights on the cards: Q8_0 only'
CHECKS=('address check: 17571 launches PASS',
        'address check: of these 123 @walk launches with 16 rows a sending group, 0 with 8, each as its arm asks')

def allocations():
    for m in range(1,WIDTH):
        for ordinal,layer in enumerate(LAYERS):
            owner=(ordinal+m-1)%3
            yield f'STRIPED_BO slot={m} layer={layer} owner={owner} bytes={BO_SIZE}'

def taken():
    for rank,n in enumerate(LOCAL):
        yield f'STRIPED_TAKEN rank={rank} local={n} public={PUBLIC} total={TOTAL[rank]}'

def references(root):
    d=root/'serialfour1a'
    require(probe.sha(d/'live.json')==SERIAL_PIN,'wrong serial receipt')
    r=crosscheck.live.drain.strict_json((d/'live.json').read_bytes())
    serial.verify(r)
    info,events=crosscheck.load(d)
    require(info['job']==SERIAL_JOB and info['weight_kind']=='stock' and info['receipt']==SERIAL_PIN
            and len(events)==8,'foreign serial controls')
    groups={name:[] for name in NAMES}
    for ref,case,t in zip(events,serial.order(),r['attempts'],strict=True):
        ident=case.identity()
        require(same({k:t[k] for k in ident},ident) and
                probe.sha(d/(case.label+'.ids'))==ident['sha256'] and
                ref['begin']==dict(input=ident['input'],prompt=ident['prompt'],context=262144,
                    budget=12,kv=8,drafts=0,reused=0,source='miss',cache='off',reset=1,detail=1) and
                len(ref['tiles'])==252 and len(ref['selections'])==6 and ref['reader'] and
                ref['end']==dict(count=12,reason='length',offered=0,taken=0) and
                [v['id'] for v in ref['rows']]==t['ids'],'misaligned raw reference')
        groups[case.label].append(ref)
    for pair in groups.values():
        require(len(pair)==2 and compare(*pair,raw_off=True)['diagnostic_match'],
                'reference pair drift')
    return groups

def lifecycle(lines):
    """The host creates three peer groups, commits all ranks, then waits idle and releases."""
    striped=[line.rstrip('\n') for line in lines if 'STRIPED_' in line and not
             re.fullmatch(r'STRIPED_RAS_(?:START \d+|END \d+ \d+)\n',line)]
    expect=[*allocations(),*taken(),'STRIPED_RELEASE count=36']
    require(striped==expect,'missing, duplicated, reordered or incorrect peer layer')
    # Validate stdout as one timeline. KFD START arrives through a different
    # descriptor. arena_start compares it without assuming interleaving.
    tags=('STRIPED_BO','STRIPED_RELEASE','STRIPED_TAKEN','BOUNDED_ROOM','PRIVATE_MODE',
          'PRIVATE_RESULT','HY41V2 BEGIN','HY41V2 END','address check:', 'START address',
          'ROOM card ', 'context ', 'striped context ', 'draft weights on ', 'ORDER of the weights:')
    material=[s.rstrip('\n') for s in lines if s.lstrip().startswith(tags)]
    local=[line for i,rec in enumerate(taken()) for line in
           (f'ROOM card {i}: {LOCAL[i]} bytes taken of the arena',rec)]
    middle=[*allocations(),DRAFT,LOCK,
            *(f'ROOM card {i}: {n} bytes behind the weights before the prefill' for i,n in enumerate(BEHIND)),
            *local]
    a=7+len(middle)
    require(len(material)==a+WIDTH*3+3 and material[0]==MODE and material[1].startswith('context 262144:')
            and all(material[i+2].startswith(f'ROOM card {i}: weights ') for i in range(3))
            and material[5]==BOUND and probe.batch_monitor.NATIVE_START.fullmatch(material[6])
            and material[7:a]==middle and all(s.startswith('HY41V2 BEGIN ') for s in material[a:a+WIDTH])
            and all(material[a+WIDTH+2*i].startswith('HY41V2 END ') and
                    material[a+WIDTH+2*i+1].startswith('PRIVATE_RESULT ') for i in range(WIDTH))
            and material[-3:]==[*CHECKS,expect[-1]],'inconsistent peer ownership lifetime')
    return dict(count=36,bytes_each=BO_SIZE,rank_public_bytes=[PUBLIC]*3,
                releases=36,owners=[(m,l,(i+m-1)%3) for m in range(1,4) for i,l in enumerate(LAYERS)])

def arena(body,room):
    """Account for the public allocations independently of the local VRAM slab."""
    pattern=re.compile(r'^(?:PRIVATE_MODE |context |striped context |ROOM card [0-2]: weights |BOUNDED_ROOM ).*$',re.M)
    required=pattern.findall(room)
    require(len(required)==6 and required[0]==MODE and required[-1]==BOUND and pattern.findall(body)==required,
            'room differs from checked four-way planner')
    lifecycle(body.splitlines(True))
    marked=re.findall(r'^ROOM card (\d+): (\d+) bytes taken of the arena$',body,re.M)
    require(marked==[(str(c),str(n)) for c,n in enumerate(LOCAL)],'wrong local slab consumption')
    base,slide,size=probe.batch_monitor.arena_start(body,CAP-PUBLIC)
    require(size==f'{(CAP-PUBLIC)/2**30:.3f}','mismatched local arena')
    require(min(CAP-n for n in TOTAL)>=RESERVE,'insufficient physical reserve')
    checks,=re.findall(r'^address check: ([1-9]\d*) launches PASS$',body,re.M)
    require('ORDER of the weights: decode, 477 + 477 + 477 places held' in body and
            'draft weights on the cards: Q8_0 only' in body,'unexpected weight order or type')
    return dict(checked_launches=int(checks),base=base,slide=int(slide),local=list(LOCAL),
                public=[PUBLIC]*3,bytes=list(TOTAL),spare_after_reserve=[CAP-n-RESERVE for n in TOTAL])


def audit(lines,refs,report):
    lines=list(lines)
    require(tuple(refs)==NAMES,'wrong independent control identity')
    probe.check_diagnostics(lines)
    report['allocation']=lifecycle(lines)
    retained=iter([line for line in lines if 'HY41V2' in line or 'PRIVATE_' in line])
    streams={n:[] for n in NAMES}
    def event():
        line=next(retained,None)
        require(line and line.endswith('\n'),'missing or truncated event')
        return line[:-1]
    def trace(n,kind,**expected):
        line=event()
        key,row=parse_line(line)
        require(key==kind and row['case']==n and all(row[k]==v for k,v in expected.items()),
                f'wrong stripe event {n} {kind}')
        streams[n].append(line+'\n')
    def detail(n,phase):
        for rank in range(3):
            for layer in range(42):trace(n,'TILE',rank=rank,layer=layer,phase=phase)
            for offset in range(0,512,32):trace(n,'SELECT',rank=rank,offset=offset,phase=phase)
    require(event()==MODE,'wrong native replication mode')
    for n in NAMES:trace(n,'BEGIN')
    prompt_us={}
    for m in reversed(range(WIDTH)):
        n=NAMES[m]
        trace(n,'READER')
        detail(n,'reader')
        pattern=rf'PRIVATE_PREFILL row={m} tokens={len(SLOTS[n].prompt)} prompt_us=([1-9][0-9]*) copied={int(m!=0)}'
        match=re.fullmatch(pattern,event())
        require(match,'wrong private prefill, copy policy or order')
        prompt_us[n]=int(match[1])
    for step in range(TOKENS):
        for n in NAMES:
            trace(n,'ROW',at=len(SLOTS[n].prompt)+step)
            if step==0:detail(n,'verify')
    summary=SUMMARY.fullmatch(event())
    require(summary and summary.groups()[:5]==('4','262144','0','1','12'),'invalid four-way target summary')
    first,last=map(float,summary.groups()[-2:])
    timeline=[]
    for i in range(TOKENS):
        m=STEP.fullmatch(event())
        require(m and m[1]==str(i) and m[2]=='4','missing or wrong common step')
        a,b=float(m[3]),float(m[4])
        require(math.isfinite(b) and b>a>0 and (not timeline or timeline[-1][1]<=a),
                'invalid or overlapping target step')
        timeline.append((a,b))
    require(first==timeline[0][1] and last==timeline[-1][1] and
            last<145_000_000 and timeline[0][0]+4>=sum(prompt_us.values()),
            'different or impossible native time boundaries')
    rows={}
    emitted=set()
    ok=True
    for m,n in enumerate(NAMES):
        trace(n,'END')
        match=RESULT.fullmatch(event())
        require(match and match.groups()[:4]==(n,str(m),str(len(SLOTS[n].prompt)),str(TOKENS)),
                'missing or incorrect slot result')
        ids=tuple(map(int,match[5].split(',')))
        entry=read_trace(streams[n])[n]
        require(ids==tuple(x['id'] for x in entry['rows']) and len(ids)==TOKENS
                and ids not in emitted,'unbound result or duplicate stream')
        emitted.add(ids)
        pair=refs[n]
        require(len(pair)==2 and all(entry['begin']==t['begin'] and entry['end']==t['end']
                and entry['tiles'].keys()==t['tiles'].keys() and entry['selections'].keys()==t['selections'].keys()
                for t in pair),'different prompt, mode, budget or coverage')
        verdicts=[compare(t,entry,raw_off=True) for t in pair]
        rows[n]=dict(first=verdicts[0],reverse=verdicts[1],candidate=probe.boundary_bits(entry),
                     control=probe.boundary_bits(pair[0]),same_diagnostic_coverage=True)
        ok &= all(v['diagnostic_match'] for v in verdicts)
    require(next(retained,None) is None,'unaccounted private traffic')
    report.update(comparisons=rows,comparison_summary=dict(
        slots=WIDTH,common_steps=TOKENS,completed_rows=WIDTH*TOKENS,
        serial_reference=SERIAL_PIN,aligned_rank_bits=all(
            row[k]['bits_equal'] for row in rows.values() for k in ('first','reverse')),
        diagnostic_timing=True,device_certification=False,prefill_us=prompt_us,
        steps_us=timeline,logged_interval_us=last-timeline[0][0],first_us=first,last_us=last))
    return ok
