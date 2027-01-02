#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Acceptance and rejection checks for the cancellation-only parser."""
from pathlib import Path
import sys
import strict


def fail(fn,*args,**kwargs):
    try:
        fn(*args,**kwargs)
    except ValueError:
        return
    raise AssertionError('unexpected parser acceptance')


def read(lines,**kw):
    return strict.read_trace(lines.splitlines(True), **kw)


def main(native, archive):
    options=dict(prefill=True,cancelled=True)
    tape=Path(native).read_text()
    fail(read,tape)
    got=read(tape,**options)
    assert len(got)==2 and all(r['end']['reason']=='cancelled' for r in got.values())
    raw=Path(archive).read_text()
    assert read(raw)==read(raw,**options)
    lines=[x for x in raw.splitlines(True) if x.startswith('HY41V2 ')]
    case=lines[0].split('case=')[1].split()[0]
    lines=[x for x in lines if f'case={case} ' in x]
    start,finish=lines[0],lines[-1]
    assert 'count=12 reason=length' in finish
    partial=finish.replace('count=12 reason=length','count=1 reason=cancelled')
    prefix=''.join(x for x in lines[:-1] if not x.startswith('HY41V2 ROW '))
    first=next(x for x in lines if x.startswith('HY41V2 ROW '))
    interrupted=prefix+first+partial
    rows=read(interrupted,**options)[case]
    assert len(rows['rows'])==1 and rows['end']['reason']=='cancelled'
    fail(strict.compare,rows,rows)
    fail(read,interrupted)
    fail(read,interrupted,prefill=True)
    fail(read,interrupted.replace('count=1','count=0'),**options)
    fail(read,interrupted.replace('taken=0','taken=1'),**options)
    fail(read,interrupted.replace('offered=0','offered=1'),**options)
    fail(read,interrupted.replace('budget=12','budget=1'),**options)
    fail(read,interrupted.replace('phase=verify','phase=reader',1),**options)
    fail(read,interrupted+first,**options)
    assert read(interrupted.replace('drafts=0','drafts=1'),**options)[case]['begin']['drafts']
    zero=start+partial.replace('count=1','count=0')
    fail(read,zero,**options)
    fail(read,zero,synthetic_zero=True)
    fail(read,zero,**options,synthetic_zero=1)
    fail(read,prefix+partial.replace('count=1','count=0'),**options,synthetic_zero=True)
    fake=read(zero,**options,synthetic_zero=True)[case]
    assert fake['cancel']==dict(phase='synthetic',at=0)
    fail(strict.compare,fake,fake)
    print('PASS native prefill and positive committed parser controls, fixture-only zero, 15 rejection checks')


if __name__=='__main__':
    main(*sys.argv[1:])
