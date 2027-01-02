# Lines of hwlog.tsv on stdin -> clocks, cap and TMem per card: before, range while running, after.
import sys
r=[l.rstrip("\n").split("\t") for l in sys.stdin]; r=[x for x in r if len(x)==13]
if not r: print("HW no samples"); sys.exit()
for c in range(3):
    v=[x[1+4*c:5+4*c] for x in r]
    f=lambda x: f"sclk {x[0]} mclk {x[1]} cap {x[2]} W TMem {x[3]} C"
    print(f"HW card {c} before: {f(v[0])} | sclk seen {sorted({x[0] for x in v})} mclk seen {sorted({x[1] for x in v})} cap seen {sorted({x[2] for x in v})} TMem max {max(int(x[3]) for x in v)} | after: {f(v[-1])}")
