# cmp.py CARD.log SIM.log...: measured medians beside forecasts
import re,sys
def rd(f): return {m[1].strip():float(m[2]) for m in re.finditer(r'^MEASURED (.{40}.*?)\s+([\d.]+) us', open(f).read(), re.M)}
c,*s=[rd(f) for f in sys.argv[1:]]
for k,v in c.items():
    if any(k in x for x in s): print(f'{k:40s} card {v:8.2f}  sim '+' '.join(f'{x.get(k,float("nan")):8.2f}' for x in s))
