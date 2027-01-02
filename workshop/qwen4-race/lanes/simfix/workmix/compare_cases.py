import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
sim = os.path.abspath(sys.argv[1])
outp = sys.argv[2]
sys.path.insert(0, sim)
os.environ.setdefault('SIM_NOPAUSE', '1')
import card, cases
cs = cases.load()
files = sorted({f for c in cs for f in c[4]}, key=os.path.getsize)
t0 = time.time()
with ThreadPoolExecutor(int(os.environ.get('SIM_WORKERS', '3'))) as pool:
    r = dict(zip(files, pool.map(lambda f: card.Stored(f).play([{}])[0]['us'], files)))
out = {}
for n, fam, us, extra, tr in cs:
    out[n] = dict(family=fam, measured=us, extra=extra, forecast=sum(r[f] for f in tr) + extra)
json.dump(out, open(outp, 'w'), indent=1, sort_keys=True)
print(len(cs), 'cases', len(files), 'files', round(time.time() - t0, 1), 's')
