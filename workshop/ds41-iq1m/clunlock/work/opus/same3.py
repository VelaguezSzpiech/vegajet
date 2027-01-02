# same3.py: from renew.log (joint probe, published simulator): one line per layer; PASS only if the new kernel's whole output equals the old one's
import re,hashlib,sys
from pathlib import Path
D=Path(__file__).parent; t=(D/'renew.log').read_text(); ver=re.search(r'^simulator (\w+)',t,re.M)[1]
assert t.rstrip().endswith('DONE') and 'FAIL' not in t and 'WARN' not in t
sha={k:hashlib.sha256((D/'card4mod'/k).read_bytes()).hexdigest() for k in [p.name for p in (D/'card4mod').glob('*.hsaco')]}
assert all(f'{v}  {k}' in t for k,v in sha.items())
old=None
for l in t.splitlines():
    m=re.match(r'(r_\w+) real=1: MEASURED L(\d+)\.bin (.*?) us=([\d.]+) .*bitEq=(\d)(.*)',l)
    if not m: continue
    tag,layer,what,us,eq,rest=m.groups()
    if 'saved' not in rest: old=(what,us,eq); continue
    print(f"{'PASS' if eq=='1'==old[2] else 'FAIL'} real=1 bitEq={eq} layer={layer} rows=6 old=[{old[0]}] {old[1]} new=[{what}] {us} us simulator={ver}")
for k,v in sorted(sha.items()): print(v[:12],k)
