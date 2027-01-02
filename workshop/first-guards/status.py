"""One-line MI50 status from guard\\log.csv: latest sample, heartbeat age, trip state, peaks over the last N s."""
import os
import sys
import time

sys.path.insert(0, r"E:\LocalAI\mi50")
from guard import parse  # noqa: E402

G = r"E:\LocalAI\mi50\guard"
win = int(sys.argv[1]) if len(sys.argv) > 1 else 30
with open(os.path.join(G, "log.csv"), "rb") as f:
    f.seek(max(0, os.path.getsize(f.name) - 400 * (win + 2)))
    rows = [l for l in f.read().decode("utf-8", "ignore").splitlines()[1:] if l[:1].isdigit()]
now = time.time()
recent = [parse(l)[1] for l in rows if now - int(l.split(",", 1)[0]) <= win]
pm = parse(rows[-1])[1]
pk = lambda k: max((p.get(k, 0) for p in recent), default=0)
hb = now - float(open(os.path.join(G, "heartbeat")).read())
trip = open(os.path.join(G, "TRIPPED"), encoding="utf-8").read().strip() if os.path.exists(os.path.join(G, "TRIPPED")) else "no"
print(f"{time.strftime('%H:%M:%S')} hb {hb:.1f}s trip={trip} | now GFX {pm.get(1)} HBMclk {pm.get(2)} edge {pm.get(8)} "
      f"HBM {pm.get(9)} hot {pm.get(27)} C {pm.get(23)} W | last {win}s peak edge {pk(8)} HBM {pk(9)} hot {pk(27)} W {pk(23)}")
