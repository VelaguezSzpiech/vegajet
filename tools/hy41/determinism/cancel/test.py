# SPDX-License-Identifier: AGPL-3.0-only
import copy
from pathlib import Path
import sys
from compare import read_trace, compare
from replay import exact, receipt, pair

negative = 0

def reject(fn, *args):
    global negative
    try:
        fn(*args)
    except ValueError:
        negative += 1
    else:
        raise AssertionError(f'accepted negative {negative + 1}')


def parse(text):
    return read_trace(text.splitlines(True), prefill=True)


native = Path(sys.argv[1]).read_text()
a, b = native.split('END read cancelled 0 0 0 0\n')
r = parse(native)
assert list(r) == ['ask-read','ask-groups']
for case, phase, block in [('ask-read','reader',a+'END read cancelled 0 0 0 0\n'),
                           ('ask-groups','groups',b)]:
    wire = [x for x in block.splitlines() if not x.startswith('HY41V2')]
    receipt(r[case], case, wire, phase)
    for wrong in ([], wire*2, ['START '+case]+wire, ['TOK '+case]+wire,
                  [wire[-1]+' 0'], ['END other cancelled 0 0 0 0']):
        reject(receipt,r[case],case,wrong,phase)
reject(receipt,r['ask-read'],'ask-read',['END read cancelled 0 0 0 0'],'reader')
reject(compare,r['ask-read'],r['ask-read'])
reject(read_trace,a.splitlines(True))
begin, mark, end = [x for x in a.splitlines(True) if x.startswith('HY41V2')]
for invalid in (begin+end, begin+mark, begin+mark*2+end, begin+mark+end*2,
                begin+mark+end.rstrip(), begin+mark+begin+end, begin+mark+b,
                mark+end, begin+mark+end+mark):
    reject(parse,invalid)
for old,new in [('at=128','at=0'),('at=128','at=129'),('at=128','at=2688'),
                ('phase=reader','phase=recompute'),('phase=reader','phase=bad'),
                ('count=0','count=1'),('offered=0','offered=1'),('taken=0','taken=1'),
                ('reason=cancelled','reason=stop'),('reason=cancelled','reason=length'),
                ('count=0','count=0 count=0'),('END case=ask-read','END case=x'),
                ('source=miss','source=live'),('at=128','at=128 x=0')]:
    assert old in a
    reject(parse,a.replace(old,new))

# Recorded stock rows, not generated model outputs. Reuse the real reader
# prefix as a parser fixture for cancellation before the far recompute.
log = Path(sys.argv[2]).read_text().splitlines(True)
old = read_trace(log)
assert old == read_trace(log,prefill=True)
left,right = old.values()
exact(left,right)
for field in ('begin','reader','rows','tiles','selections','end'):
    changed = copy.deepcopy(right)
    if field == 'begin': changed[field]['budget'] += 1
    elif field == 'rows': changed[field][0]['r1'] = None
    elif field == 'end': changed[field]['reason'] = 'stop'
    else: changed[field] = None
    reject(exact,left,changed)
case = next(iter(old))
trace = [x for x in log if x.startswith('HY41V2 ') and 'case='+case+' ' in x]
first = next(i for i,x in enumerate(trace) if x.startswith('HY41V2 ROW'))
pre = ''.join(trace[:first])
terminal = (mark.replace('reader','recompute').replace('128','2632')+end).replace('ask-read',case)
assert parse(pre+terminal)[case]['reader'] == left['reader']
for bad in (pre+trace[first]+terminal, pre+terminal.replace('2632','2631'),
            pre+terminal.replace('recompute','groups'), ''.join(trace[:first-1])+terminal,
            pre+terminal.replace('count=0','count=12'), pre.replace('phase=reader','phase=verify')+terminal):
    reject(parse,bad)
reject(pair,native.splitlines(True),trace,[],'reader')
print(f'PASS both native receipts; archived normal and far-reader parser controls; {negative} negatives')
