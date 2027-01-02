#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""In-memory schedule replay only. Never write a generated hardware receipt."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stripe_results as v

def stream(root,refs):
    raw=(root/'serialfour1a/server.log').read_text()
    cases=[]
    for line in raw.splitlines():
        if not line.startswith('HY41V2 '):continue
        kind,fields=v.parse_line(line)
        if kind=='BEGIN':
            if len(cases)==4:break
            cases.append([])
        cases[-1].append(line.replace('case='+fields['case']+' ','case='+v.NAMES[len(cases)-1]+' '))
    room=(root/'slots/stripes-room1/room.log').read_text()
    lines=[x for x in room.splitlines() if x.startswith(('PRIVATE_MODE','context ','ROOM card','BOUNDED_ROOM'))]
    n=(v.CAP-v.PUBLIC)/2**30
    # The serial and pair print the same addresses relative to their
    # respective cache deltas. Intersect both rounding intervals before
    # adding the four-row local allocation. Each result rounds uniquely.
    before=[25.445,25.383,25.363,26.193,26.131,26.102]
    paired=[27.624,27.562,27.542,28.372,28.310,28.281]
    used=[]
    for a,b in zip(before,paired,strict=True):
        baseline=b-2340096000/2**30
        lo=max(a,baseline)-.0005+v.LOCAL_EXTRA/2**30
        hi=min(a,baseline)+.0005+v.LOCAL_EXTRA/2**30
        assert lo<=hi and f'{lo:.3f}'==f'{hi:.3f}'
        used.append(f'{lo:.3f}')
    lines+=[f'START address 0x181000000000, context 262144, arena {n:.3f} GiB',
            f'[vegajet::kfd] START address 0x181000000000 slide=48 arena={n:.3f} GiB',*v.allocations(),
            'STAGE 14.6 s: cards, code and queues ready, weights begin',
            'experts gate/up packed in tiles of 64 rows (gu64)',
            'experts down packed in tiles of 64 rows (down64, downsl)',
            'loaded 68.79 GiB in 29.6 s',
            *(f'card {c}: arena {used[c]} of {n:.3f} GiB used' for c in range(3)),
            'STAGE 47.6 s: step buffers ready',
            *(f'card {c} with draft model: arena {used[3+c]} of {n:.3f} GiB used' for c in range(3)),
            'draft weights on the cards: Q8_0 only',
            'STAGE 49.3 s: draft model loaded, if there is one',
            'ENGRAM rows of layer 1 in RAM for arms with @ram, 8.30 GiB, 0.0 s',
            'STAGE 49.3 s: table ready',
            'q8s weights packed in place in 0.056 s',
            'ORDER of the weights: decode, 477 + 477 + 477 places held']
    for i,base in enumerate((3450465280,3450251776,3440585216)):
        lines.append(f'ROOM card {i}: {base+1458456576} bytes behind the weights before the prefill')
    for i,receipt in enumerate(v.taken()):
        lines.extend([f'ROOM card {i}: {v.LOCAL[i]} bytes taken of the arena',receipt])
    for case in cases:lines.append(case.pop(0))
    def take(m):
        case=cases[m]
        lines.append(case.pop(0))
        while case[0].startswith(('HY41V2 TILE ','HY41V2 SELECT ')):lines.append(case.pop(0))
    for m in reversed(range(4)):
        take(m)
        lines.append(f'PRIVATE_PREFILL row={m} tokens={len(v.SLOTS[v.NAMES[m]].prompt)} prompt_us=100 copied={int(m!=0)}')
    for _ in range(12):
        for m in range(4):take(m)
    lines.append('PRIVATE_BATCH slots=4 context=262144 format=0 target_only=1 prefill_serial=1 common_steps=12 first_us=520.000 last_us=740.000')
    for i in range(12):
        lines.append(f'PRIVATE_STEP i={i} slots=4 start_us={505+20*i}.000 end_us={520+20*i}.000')
    for i,n in enumerate(v.NAMES):
        (end,)=cases[i]
        ids=','.join(str(r['id']) for r in refs[n][0]['rows'])
        lines.extend([end,f'PRIVATE_RESULT case={n} slot={i} prompt={len(v.SLOTS[n].prompt)} count=12 ids={ids}'])
    lines.extend(['address check: 17571 launches PASS',
                  'address check: of these 123 @walk launches with 16 rows a sending group, 0 with 8, each as its arm asks',
                  'STRIPED_RELEASE count=36'])
    return '\n'.join(lines)+'\n',room

def main(root):
    refs=v.references(root)
    body,room=stream(root,refs)
    report={}
    assert v.audit(body.splitlines(True),refs,report)
    assert report['comparison_summary']['completed_rows']==48
    assert min(v.arena(body,room)['spare_after_reserve'])==188492800
    count=0
    def reject(data,op='audit',drift=False):
        nonlocal count
        assert data!=body
        try:
            if op=='arena':v.arena(data,room)
            elif op=='life':v.lifecycle(data.splitlines(True))
            else:
                matched=v.audit(data.splitlines(True),refs,{})
                if drift and not matched:
                    count+=1
                    return
        except ValueError:
            if drift:raise
            count+=1
            return
        raise AssertionError('unrejected mutation')
    for record in [*v.allocations(),*v.taken(),'STRIPED_RELEASE count=36']:
        for replace in ('',record+'\n'+record,record+'x'):
            reject(body.replace(record,replace,1),'life')
    for i,line in enumerate(v.allocations()):
        reject(body.replace(line,line.replace('owner=','owner=7'),1),'life')
    for before,after in [('replicated=0','replicated=1'),('common_steps=12','common_steps=11'),
                          ('prefill_serial=1','prefill_serial=0'),('tokens=2177','tokens=2178'),
                          ('end_us=740','end_us=741'),('start_us=505','start_us=305'),
                          ('row=2 tokens=2177 prompt_us=100 copied=1','row=2 tokens=2177 prompt_us=100 copied=0'),
                          ('address check: 17571','address check: 0'),('count=12 ids=17,','count=12 ids=19,'),
                          ('PRIVATE_RESULT case=c2177 slot=2','PRIVATE_RESULT case=c2177 slot=1'),
                          ('HY41V2 ROW case=a2633','HY41V2 ROW case=b3497'),('reset=1','reset=0')]:
        reject(body.replace(before,after,1))
    for before,after in [('slide=48','slide=0'),('ORDER of','bad order of'),('private local KV','other KV'),
                         ('Q8_0 only','Q6'),('context 262144','context 2')]:
        reject(body.replace(before,after,1),'arena')
    for n in v.LOCAL:reject(body.replace(str(n)+' bytes taken',str(n+1)+' bytes taken'),'arena')
    for x in (0x200000,0x100000000000000000,2**64-0x200000,0x1000000100):
        reject(body.replace('0x181000000000',hex(x)).replace('slide=48',f'slide={x>>39}'),'arena')
    reject('START address 0x200000, context 128, arena 0.000 GiB\n'+body,'arena')
    for line in body.splitlines():
        if line.startswith(('START address','draft weights','ORDER of the','ROOM card ','address check:')):
            reject(body.replace(line+'\n','',1)+line+'\n','life')
    for old,new in (('17571 launches','501 launches'),('123 @walk','122 @walk')):
        reject(body.replace(old,new),'life')
    for name in v.NAMES:
        for phase in ('ROW','READER'):
            for rank in range(3):
                pattern=rf'(HY41V2 {phase} case={name} [^\n]* r{rank}=[0-9a-f]{{7}})([0-9a-f])'
                reject(re.sub(pattern,lambda m:m[1]+('0' if m[2]!='0' else '1'),body,count=1),drift=True)
        for phase in ('reader','verify'):
            pattern=rf'(HY41V2 TILE case={name} phase={phase} [^\n]* data=)([0-9a-f])'
            reject(re.sub(pattern,lambda m:m[1]+('0' if m[2]!='0' else '1'),body,count=1),drift=True)
    print(f'PASS 4 genuine serial controls replayed in a synthetic schedule, {count} corruptions rejected. No hardware batch.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    main(Path(sys.argv[1]))
