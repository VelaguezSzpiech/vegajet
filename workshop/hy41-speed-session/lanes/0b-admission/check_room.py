#!/usr/bin/env python3
"""Run only the extracted CLI/plan, with real blocking pipe descriptors."""
import csv, os, re, subprocess as sp
from pathlib import Path
root=Path(__file__).resolve().parent
pack=Path('/srv/dev-bulk/builds/hy41/cert-1229-1229/slots/serve/full/fast/passive-1/A4/build/engines/hy41')
exe=root/'cpu/room'
for binary in (exe,root/'calc_admission'):
    assert not re.search(r'kfd::Device::(?!PackItem)|unused_main|kfd_ioctl',sp.check_output(['nm','-C',binary],text=True))
assets=[l.split(maxsplit=1)[1] for l in (pack/'models.size').read_text().splitlines()]
code=','.join(str(pack/(k+'.txt')) for k in ('one-base','k-attn','k-en3','k-walk','k-en3-rt','k-exp','k-one'))
env=dict(HY41_TRACE_COMMITTED='2',HY41_RESET_FAR_PADDING='1',VJ_HY41_FAR_QUERY='1',VJ_HY41_LOAD='fast')
cap=32266780672
floor=300<<20
calls=0

def run(width=3,ctx=262144,cache='q5',no_draft=False,checked=True,extra=None,flags=(),files=True,mode='--slot-width'):
    global calls
    calls+=1
    a,b=os.pipe(); c,d=os.pipe()
    try:
        args=[exe,mode,str(width),'--model',assets[0],'--table',assets[1],'--table-copy',assets[2],
              '--mod',pack/'mod','--prompt-mod',pack/'pmod','--prompt-way','31','--prompt-rows','128',
              '--router-bf16','--code-list',code,'--spec-conf','0.80','--arm',(pack/'arm.txt').read_text().strip(),
              '--serve',f'{a}:{d}','--context',str(ctx),'--cache',cache]
        if files: args.extend(['--draft',assets[3],'--draft-q8',assets[4]])
        if no_draft: args.append('--no-draft')
        if checked: args.append('--check-bounds')
        res=sp.run(args+list(flags),pass_fds=(a,d),capture_output=True,text=True,env={**env,**(extra or {})},timeout=20)
        with (root/'cpu/transcript.log').open('a') as log:
            print(' '.join(map(str,args+list(flags))),extra,res.returncode,res.stdout,res.stderr,file=log,sep='\n')
        return res
    finally:
        for fd in (a,b,c,d): os.close(fd)

def reject(r):
    assert r.returncode==1 and 'CPU REJECT ' in r.stderr and 'BOUNDED_ROOM' not in r.stdout,(r.stdout,r.stderr)

(root/'cpu/transcript.log').write_text('')
rows=list(csv.DictReader((root/'admission.csv').read_text().splitlines()))
assert len(rows)==19
bounds={}
for row in rows:
    w,n,draft=map(int,(row['width'],row['context'],row['draft']))
    cache=row['cache']; kind=row['case']
    taken=[int(row[f'taken{c}']) for c in range(3)]
    free=[cap-v for v in taken]
    assert free==[int(row[f'free{c}']) for c in range(3)] and min(free)==free[0]
    ok=min(free)>=floor
    assert ok==bool(int(row['pass']))
    if kind in ('max','next'): bounds.setdefault((w,cache,draft),{})[kind]=n
    r=run(w,n,cache,not draft and w!=4,files=bool(draft) or w==4)
    assert f'PRIVATE_MODE slots={w} replicated=1 draft_loaded={draft} speculation=0 serving=1' in r.stdout,(r.stdout,r.stderr)
    if ok:
        assert r.returncode==0 and f'BOUNDED_ROOM slots={w} context={n} bytes={cap} reserve={200<<20} headroom={100<<20}' in r.stdout,(r.stdout,r.stderr)
        actual=re.findall(r'CPU rank=(\d+) sum=(\d+) expected=(\d+)',r.stdout)
        assert actual==[(str(c),str(v-526080),str(v)) for c,v in enumerate(taken)],(actual,taken)
    else:
        reject(r)
        if kind in ('next','historical'):
            assert f'private room rank=0 taken={taken[0]} required_free={floor} capacity={cap}' in r.stderr,r.stderr
        else: assert 'room: card 0 needs' in r.stderr
    print(f"{kind:10} C={w} {cache} draft={draft} ctx={n} {'ACCEPT' if ok else 'REJECT'} free={free}")
assert len(bounds)==6 and all(b['max']+128==b['next'] for b in bounds.values())
for w in (2,3,4):
    for cache in ('q5','q8'):
        for off in (False,True):
            r=run(w,2176,cache,off,files=not off and w!=4)
            assert r.returncode==0 and f'draft_loaded={int(not off and w!=4)} speculation=0' in r.stdout,(r.stdout,r.stderr)
for kwargs in [dict(width=1),dict(width=5),dict(ctx=2048),dict(ctx=2177),dict(ctx=1048704),dict(ctx=1048576),
               dict(cache='q6'),dict(checked=False),dict(files=False),dict(files=False,flags=['--draft',assets[3]]),
               dict(flags=['--case','x:zeros=2049:1:']),dict(flags=['--arena','30.1']),dict(flags=['--no-draft']*2),
               dict(mode='--striped-raw'),dict(mode='--independent-raw')]:
    reject(run(**kwargs))
for name in ('ROOM_COUNT','HY41_BEST','HY41_OVERLAY_BASE','LD_PRELOAD','VJ_HY41_FAR_ONE','VJ_HY41_EARLY_CHECK','HY41_RESET_FAR_PADDING','HY41_TRACE_COMMITTED'):
    reject(run(extra={name:''}))
print(f'PASS {calls} CPU CLI checks: 6 exact maxima, 6 next-step rejections, 6 reference points, historical rejection, 12 minimum contexts, 23 negative controls')
