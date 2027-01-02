"""Audit all per-pair results and summarize isolated screening timings."""
import ast
import math
from pathlib import Path
import statistics
import sys

def need(ok, what):
    if not ok:
        raise ValueError(what)

def quantile(values, p):
    s = sorted(values)
    at = (len(s)-1)*p
    lo = int(at)
    return s[lo]+(at-lo)*(s[math.ceil(at)]-s[lo])

def read(path):
    tests, groups, summaries = set(), {}, {}
    thermal = released = peak = False
    for line in Path(path).read_text().splitlines():
        if line.startswith('MODULE trial='):
            tests.add(int(line.split()[1].split('=')[1]))
        if line.startswith('heat pause_ms='):
            thermal = float(line.split()[1].split('=')[1])==0
        if line.startswith('peak j/hbm/GiB '):
            j,h,v = ast.literal_eval(line.split('GiB ',1)[1])
            peak = 0 < j < 88 and 0 < h < 71 and 0 <= v <= 30.2
        if line.startswith('cards released in '):
            released = line.endswith(', 0 errors')
        if not line.startswith(('PAIR nh=','PASS nh=')):
            continue
        a = dict(item.split('=',1) for item in line.split()[1:])
        key = test,nh,m = tuple(int(a[k]) for k in ('trial','nh','M'))
        if line.startswith('PAIR '):
            group = groups.setdefault(key,[])
            n = len(group)
            need(n==int(a['n']) and a['order']==('BA' if n%2 else 'AB'),'pair order')
            group.append((float(a['base_us']),float(a['trial_us'])))
            need(all(v>0 and math.isfinite(v) for v in group[-1]),'invalid timing')
        else:
            need(int(a['pairs'])==36 and len(groups[key])==36,'missing timing pair')
            need(int(a['checked'])==74*m*16*nh*258*4,'missing output bytes')
            baseline,trial = zip(*groups[key])
            deltas = [u-v for u,v in groups[key]]
            values = [statistics.median(baseline),statistics.median(trial),statistics.median(deltas),
                      quantile(deltas,.1),quantile(deltas,.9)]
            for k,v in zip(('base_us','trial_us','save_us','p10','p90'),values):
                need(abs(float(a[k])-v)<.002, f'summary {key} {k} does not match raw pairs')
            need(key not in summaries,'duplicate summary')
            summaries[key]=values
    expected = {(c,h,m) for c in tests-{0} for h in (6,5) for m in (14,15,20,30)}
    need(0 in tests and expected and groups.keys()==summaries.keys()==expected,'missing trial or shape')
    need(thermal and released and peak,'missing thermal or shutdown evidence')
    print('trial nh M base_us trial_us paired_save_us p10 p90 projected_8_calls_ms')
    for key,v in sorted(summaries.items()):
        print(*key,*(round(i,3) for i in v),round(8*v[2]/1000,4))
    return summaries

if __name__=='__main__':
    read(sys.argv[1])

