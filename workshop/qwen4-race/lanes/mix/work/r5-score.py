# Weighted per-step estimates from the isolated screen, not whole-step times.
from pathlib import Path
import re
text=Path(__file__).with_name('card5.log').read_text()
assert text.strip().endswith('PASS') and 'FAIL' not in text
for m,arm in [(30,1),(30,2),(16,1)]:
    weights={256:40,2048:1,8192:1}
    if m==30:weights[512]=10
    found={}
    for r in re.finditer(rf'MEASURED M={m} rows=(\d+) arm={arm} old=([\d.]+) new=([\d.]+) saving_us=([-\d.]+).*bitEq=1',text):
        n=int(r[1]); assert n in weights and n not in found
        found[n]=tuple(float(x)*weights[n] for x in r.groups()[1:])
    assert found.keys()==weights.keys()
    print('DERIVED',m,arm,'old/new/saving_us',*[round(sum(x),3) for x in zip(*found.values())], 'saving_by_shape',{n:round(x[2],3) for n,x in found.items()})
