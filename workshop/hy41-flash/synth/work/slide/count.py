"""count.py: program starts and start-up faults since boot, with and without the slide (CARD-LOG.tsv + run logs). A fault = first wait of card 0 never finished: rank 0 rptr=0, wptr>0."""
import re, os
R = '/srv/dev/projects/hy41-flash/'; S = {0: [0, []], 1: [0, []]}
for l in open(R + 'CARD-LOG.tsv'):
    x = l.rstrip('\n').split('\t')
    if len(x) < 8 or not os.path.exists(x[7]): continue
    t = open(x[7], errors='replace').read()
    if 'vegajet::kfd' not in t or not re.search(r'queue|START|hsaco manifest ok', t): continue
    s = int('address slide: start' in t or bool(re.search(r'START address 0x\w+ slide=[1-9]', t))); S[s][0] += 1
    if x[4] != 'rc=0' and re.search(r'rank=\d rptr=0 wptr=[1-9]', t): S[s][1].append(' '.join(x[:3]))
for s, (n, f) in S.items(): print('with slide' if s else 'without', n, 'starts', len(f), 'faults', f)
