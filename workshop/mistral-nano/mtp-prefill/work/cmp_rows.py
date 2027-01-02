import sys, numpy as np
ref, got, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
names = ['embed'] + [f'b{b:02d}.{t}' for b in range(6) for t in ['mixer_in','mixer_out','ffn_in','moe_latent_sum','ffn_out','streams']] + ['final']
import os
for name in names:
    a, b = f'{ref}/{name}.npy', f'{got}/{name}.npy'
    if not (os.path.exists(a) and os.path.exists(b)): continue
    x, y = np.load(a)[:n].astype(np.float64), np.load(b)[:n].astype(np.float64)
    c = (x*y).sum(1)/np.maximum(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1),1e-30)
    bad = np.nonzero(c < 0.999)[0]
    print(f'{name:22s} min {c.min():.6f} bad_rows {bad[:12].tolist()} n={len(x)}/{len(y)}')
