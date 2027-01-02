#!/usr/bin/env python3
"""Local-only MRI budget. Preserve raw evidence, normalize the code residence suffix only."""
import contextlib, io, runpy, sys
from collections import Counter
from pathlib import Path

TOOLS = Path('../../clmri/src/tools')
sys.path.insert(0, str(TOOLS.resolve()))
import vj_step_budget as budget
budget.GROUPS['dense'] += ('mixpair_',)  # includes the inseparable HC mix work
budget.GROUPS['state'] += ('flow_begin_',)


def intervals(q):
    spans = sorted((k.s,k.e) for k in q if k.s is not None)
    if not spans:
        raise ValueError('empty queue')
    end = spans[0][0]
    use = 0
    for a,b in spans:
        use += max(0,b-max(end,a))
        end = max(end,b)
    return use


def report(src, out, pos, legacy=False):
    clean = out / f'pos{pos}.tsv'
    counts = Counter()
    with src.open() as inp, clean.open('w') as dst:
        for line in inp:
            t = line.rstrip('\n').split('\t')
            if t[0]=='M' and t[3]=='begin':
                counts[int(t[1]),int(t[2])] += 1
            if t[0]=='P' and t[4]!='BARRIER':
                if t[4]=='?' or not t[4]:
                    raise ValueError('unresolved kernel')
                if not legacy and t[4].endswith('@vram') != (int(t[1])//1000 == 0):
                    raise ValueError(f'wrong code residence {t[:5]}')
                t[4]=t[4].removesuffix('@vram')
            print(*t,sep='\t',file=dst)
    expected = Counter((1000*a+s,m) for a in range(1 if legacy else 2) for s in range(8) for m in (1,6))
    if counts != expected:
        raise ValueError(f'bad steps: missing {expected-counts}, extra {counts-expected}')
    for m in (1,6):
        tool=TOOLS/'vj_step_crit.py'
        sys.argv=[str(tool),str(clean),str(m),'--arm','0','--top','1000','--pairs']
        log=io.StringIO()
        with contextlib.redirect_stdout(log):
            ns=runpy.run_path(str(tool), run_name='__main__')
        f=out/f'pos{pos}_m{m}.txt'
        f.write_text(log.getvalue())
        totals=budget.budget(f)
        grouped=Counter()
        for key,val in totals.items():
            grouped['overlap' if key.startswith('overlap:') else key]+=val
        print(pos,m,'exclusive us',dict((k,round(v,1)) for k,v in grouped.items()))
        for rank in range(3):
            avg=Counter()
            for (wall,_,_,_),_,_,Q in ns['res']:
                q=Q[rank]
                busy=intervals(q)
                waits=[k for k in q if k.n=='p2p_wait_m6']
                avg['dispatch union']+=busy
                avg['outside dispatch']+=wall-busy
                avg['explicit wait packet (included)']+=intervals(waits) if waits else 0
            print(f'rank {rank} us', {k:round(v/ns['N'],1) for k,v in avg.items()})


if __name__=='__main__':
    prefix=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(exist_ok=True)
    for p in (16,1200):
        report(Path(f'{prefix}.p{p}.tsv'),out,p)
