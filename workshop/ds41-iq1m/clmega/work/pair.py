#!/usr/bin/env python3
"""pair.py       arm list for VJ_IQ_SWEEP_OPTS: every switch on (without router1 and routerrow: fix 7595e7d4 of flow is not merged), none
pair.py LOG   medians with p25-p75 and the paired difference per round (95 % bootstrap interval); negative = all on is faster"""
import random, re, statistics as st, sys
sys.path.insert(0, '.')
ALL = ('nofence+kavram+engram+tap+rawsel+csanew+gu1s+gu1q+hybrid+m6z+head1+headpar+codevram+parcopy+unioncache'
       '+mix+posty+prep+idxfast+taskdirect+collapse+routerx+idxpar')
if len(sys.argv) < 2: print(ALL + ',none'); sys.exit()
raw, info, checks = {}, {}, {}
exact, control, early, replay = set(), {}, set(), {}
passed = False
rejected = False
for l in open(sys.argv[1], errors='replace'):
    m = re.match(r'RAW ARM m=(\d+) pos=(\d+) arm=(\d+) opt=\S+((?: [\d.]+)+)', l)
    if m: raw.setdefault((int(m[2]), int(m[1])), {})[int(m[3])] = [float(v) for v in m[4].split()]
    m = re.match(r'MEASURED ARM m=(\d+) pos=(\d+) arm=(\d+) .*equal (\d+)/(\d+).*tokens_differ=(\d+) \[(.*)\]', l)
    if m: info[int(m[2]), int(m[1]), int(m[3])] = m.groups()[3:]
    m = re.match(r'SELF m=(\d+) pos=(\d+) arm=(\d+) rep=\d+ cold=(\d+) first=(-?\d+) replay=(-?\d+)', l)
    if m: checks.setdefault((int(m[2]), int(m[1]), int(m[3])), []).append(tuple(map(int, m.groups()[3:])))
    m = re.match(r'PRECHECK EXACT m=(\d+) pos=(\d+) .* arm=(\d+) PASS$', l)
    if m: early.add((int(m[2]), int(m[1]), int(m[3])))
    m = re.match(r'COLD_REPLAY m=(\d+) pos=(\d+) arm=(\d+) equal=(\d+)', l)
    if m: replay[int(m[2]),int(m[1]),int(m[3])] = int(m[4])
    m = re.match(r'MEASURED EXACT m=(\d+) pos=(\d+) .* arm=(\d+) PASS$', l)
    if m: exact.add((int(m[2]), int(m[1]), int(m[3])))
    m = re.match(r'CONTROL m=(\d+) pos=(\d+) arm=(\d+) none=1 first=(\d+) replay=(\d+)', l)
    if m: control[int(m[2]), int(m[1]), int(m[3])] = (int(m[4]),int(m[5]))
    if re.search(r'\bFAIL\b|\bQUARANTINE\b', l): rejected = True
    if l.startswith('prefill comparison PASS'): passed = True
random.seed(1)
for (p, m), a in sorted(raw.items()):
    if 1 not in a or info[p,m,1][-1] != 'none': sys.exit('Missing none control')
    print(f'position {p}, M={m}; delta vs none; control bits first/replay; SELF cold/first/replay')
    for i, times in sorted(a.items()):
        count = len(times)
        if count not in (20,40) or count != len(a[1]): sys.exit('Incomplete arm')
        eq, n, flips, name = info[p,m,i]
        d = [1000 * (x-y) for x,y in zip(times,a[1])]
        b = sorted(st.median(random.choices(d, k=len(d))) for _ in range(4000))
        v = sorted(times)
        samples = checks.get((p,m,i), [])
        self_check = ' '.join(f'{c}/{f}/{r}' for c,f,r in samples) or 'not recorded'
        key = p,m,i
        bits = control.get(key,(-1,-1))
        stable = len(samples)>=5 and all(f==1 for _,f,_ in samples[1:]) and all(r==1 for _,_,r in samples[2:])
        if early: stable &= replay.get(key)==1 and key in early
        ok = key in exact and bits==(1,1) and stable
        rejected |= not ok
        print(f'{i} {name if i else "combined":12} {v[count//2]:.3f} [{v[count//4]:.3f},{v[3*count//4]:.3f}] ms {st.median(d):+.0f} [{b[100]:+.0f},{b[3899]:+.0f}] us exact={key in exact} bits={bits} stable={stable} {self_check}')
if not passed or not raw or rejected or set(info)!=exact or any({m for pos,m in raw if pos==p}!={1,6} for p,_ in raw):
    sys.exit('Rejected: missing checks, failed exact run, drift or unequal control bits')
