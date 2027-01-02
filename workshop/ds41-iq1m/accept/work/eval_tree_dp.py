import math, torch, numpy as np
from pathlib import Path

traces = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_traces.pt', weights_only=False)
rec = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_recycle.pt', weights_only=False)
names = sorted(traces.keys())
PROSE = [n for n in names if n.startswith('prose') and not n.endswith('t')]
CODE  = [n for n in names if n.startswith('code')  and not n.endswith('t')]
THINK = [n for n in names if n.endswith('t')]

# First inspect what keys are stored in all16_traces.pt and all16_recycle.pt
k0 = names[0]
print("Trace keys:", sorted(traces[k0].keys()))
print("Recycle keys:", sorted(rec[k0].keys()))
for k, v in traces[k0].items():
    if hasattr(v, 'shape'):
        print(f"  trace[{k}]: shape={tuple(v.shape)} dtype={v.dtype}")
    else:
        print(f"  trace[{k}]: type={type(v).__name__} len={len(v) if hasattr(v,'__len__') else v}")
