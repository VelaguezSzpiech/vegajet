"""Summarize guard\\log.csv for a load window [t0, t1] plus the 60 s cooldown after t1."""
import sys

sys.path.insert(0, r"E:\LocalAI\mi50")
from guard import parse  # noqa: E402

t0, t1 = int(sys.argv[1]), int(sys.argv[2])
load, cool = [], []
for line in open(r"E:\LocalAI\mi50\guard\log.csv", encoding="utf-8"):
    if not line[:1].isdigit():
        continue
    ts = int(line.split(",", 1)[0])
    _, pm = parse(line.strip())
    if t0 <= ts <= t1:
        load.append(pm)
    elif t1 < ts <= t1 + 60:
        cool.append((ts - t1, pm))
busy = [p for p in load if p.get(23, 0) > 40]
mx = lambda k: max((p.get(k, 0) for p in load), default=0)
print(f"load samples {len(load)} (busy {len(busy)}); peak edge {mx(8)} C, HBM {mx(9)} C, hotspot {mx(27)} C, power {mx(23)} W")
if busy:
    print(f"busy: min GFX {min(p.get(1, 0) for p in busy)} MHz, min HBM clk {min(p.get(2, 0) for p in busy)} MHz, "
          f"mean edge {sum(p.get(8, 0) for p in busy) / len(busy):.1f} C, mean hotspot {sum(p.get(27, 0) for p in busy) / len(busy):.1f} C")
for s in (10, 30, 60):
    pts = [p for t, p in cool if t <= s]
    if pts:
        print(f"cooldown +{s:2d}s: edge {pts[-1].get(8)} C, HBM {pts[-1].get(9)} C, hotspot {pts[-1].get(27)} C")
