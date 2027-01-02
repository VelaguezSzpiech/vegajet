"""Create minimal draft-body inputs (anchor, emb, ring) for a .cap without CPU body forward.
usage: mkin.py OUTDIR CAP N TEMPLATE_IN_DIR  (symlinks weights from template)."""
import sys, runpy, struct, json, numpy as np, torch
from pathlib import Path
sys.argv_save = list(sys.argv)
out = Path(sys.argv[1]); capf = sys.argv[2]; N = int(sys.argv[3]); tmpl = Path(sys.argv[4])
sys.path[:0] = ['/srv/dev/projects/ds41-iq1m/', '/srv/dev/projects/ornith-prefill-68222e/ornith-mi50-engine-68222e/engine/source/tools/dsv41']
sys.argv = ['score.py', 'dspark']
g = runpy.run_path('/srv/dev/projects/ds41-iq1m/draft/score.py', run_name='lib')
import dspark_ref as ref
out.mkdir(parents=True, exist_ok=True)
for f in tmpl.iterdir():
    if f.name[0].isdigit() and f.name[1] == '.':
        p = out / f.name
        if not p.exists(): p.symlink_to(f.resolve())
n, p, d = g['cap'](capf)
a = torch.arange(p, n - 5); a = a[torch.linspace(0, len(a) - 1, N).long()]
c = json.load(open('$MNT/e/models-test/deepseek-v4.1-flash-1214/config.json')); c = c.get('text_config', c)
DS = ref.Drafter(ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214')), dict(hidden_size=5120, hc_mult=4, rms_norm_eps=1e-20, hc_eps=1e-6, hc_sinkhorn_iters=20, num_attention_heads=64, head_dim=512, qk_rope_head_dim=64, o_groups=8, sliding_window=128, dspark_num_experts_per_tok=3, routed_scaling_factor=1.5, swiglu_limit=10, rope_theta=10000))
DS.ring = [{} for _ in range(3)]
DS.seed(0, d['taps'].flatten(1))
T = 5; A = len(a)
ids = torch.full((A, T), c['dspark_noise_token_id']); ids[:, 0] = d['ids'][a]
emb = g['E'](ids).view(A * T, 5120)
a.int().numpy().astype(np.int32).tofile(out / 'anchor.bin')
emb.contiguous().float().numpy().astype(np.float32).tofile(out / 'emb.bin')
for b in range(3):
    torch.stack([DS.ring[b][i] for i in range(n)]).contiguous().float().numpy().astype(np.float32).tofile(out / f'ring{b}.bin')
np.zeros((A * T * 5120,), np.float32).tofile(out / 'x.bin')
print('mkin', out, 'n', n, 'p', p, 'A', A, flush=True)
