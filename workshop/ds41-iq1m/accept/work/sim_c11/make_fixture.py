#!/usr/bin/env python3
"""Create real card-0 (43,094 rows) fixtures from real output.weight + DSpark pack + prose2/prose3
for simulating vj_ds41_dspark_chain_iv_m5 (base) vs vj_ds41_dspark_chain_iv_prune_m5 (new)
on /srv/dev/projects/irongate/sim/forecast (3d90b9a1ce3b)."""
import math, runpy, struct, sys
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(2)
torch.set_grad_enabled(False)

P = Path('/srv/dev/projects/ds41-iq1m')
OUT = P / 'accept/work/sim_c11'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(P / 'draft'))
sys.argv = ['score.py', 'dspark']
g = runpy.run_path(str(P / 'draft/score.py'), run_name='lib')
import dspark_ref as ref
W = g['W']
ck = ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214'))
normw = ck.get('mtp.2.norm.weight').float()
me_bf16 = ck.get('mtp.2.markov_head.embed.weight')  # bf16 [129280, 256]
mh_bf16 = ck.get('mtp.2.markov_head.head.weight')   # bf16 [129280, 256]
me_f32 = me_bf16.float()
mh_f32 = mh_bf16[:43094].float()

ROWS = 43094
btab0 = np.fromfile(P / 'dshead/work/tables/bias_card0.bin', dtype=np.uint16).reshape(129280, 256)
traces = torch.load(P / 'accept/work/cache/all16_traces.pt', weights_only=False)

# Take 24 anchors of prose2 (120 real rows) on card 0
t = traces['prose2']
N_ANCH = 24
x = torch.from_numpy(np.load(P / 'accept/work/cache/prose2_xraw.npy')[:N_ANCH]).float().reshape(-1, 5120)
hn = ref.rms(x, normw, 1e-20)
st = (hn.abs().max(1).values / 124.0).numpy()
xs = hn / torch.from_numpy(st[:, None])
qa = torch.round(xs).clamp(-127, 127)
qb = torch.round((xs - qa) * 128.0).clamp(-127, 127)
hn_a = (qa + qb / 128.0) * torch.from_numpy(st[:, None])

# Only need card 0 (rows 0..43093)! Fast (~12s)
approx = np.empty((len(hn), ROWS), dtype=np.float32)
c_row = np.empty(ROWS, dtype=np.float32)
for i in range(0, ROWS, 8192):
    m = min(8192, ROWS - i)
    Wc = W.read('output.weight', i, m).float()
    approx[:, i:i+m] = (hn_a @ Wc.T).numpy()
    c_row[i:i+m] = (torch.sqrt((Wc * Wc).sum(1)) * math.sqrt(5120.0)).numpy()

# Find real anchors whose chained tp_n=1 card-0 rows have fallbacks & passes!
# Note: in chain_iv_m5 with row_only=0, row r's prev token is the chosen token of row r-1!
# So we must chain row 0..4 from anchor!
a_ids = t['a'][:N_ANCH]
toks = t['ids']

def eval_anchor(ai):
    anc = int(toks[a_ids[ai]])
    prev = anc
    old_fbs = 0; new_fbs = 0
    rows_info = []
    for k in range(5):
        r = ai * 5 + k
        av = approx[r]
        eps = 0.0039453125 * c_row * float(st[r]) + 1e-4 * (1.0 + np.abs(av))
        lv = av - eps
        bi = (me_f32[prev] @ mh_f32.T).numpy()
        full = av + bi
        top2 = np.argpartition(full, -2)[-2:]
        top2 = top2[np.argsort(-full[top2])]
        tid = int(top2[0]); tmrg = float(full[top2[0]] - full[top2[1]])

        kth = float(np.partition(lv, ROWS - 256)[ROWS - 256])
        cand = np.nonzero(av + eps >= kth)[0].astype(np.uint32)
        bt = btab0[prev]
        blk_bmins = []
        for bid in range(32):
            tasks = [bid*4+w for w in range(4)] + [128+bid*4+w for w in range(4)]
            vals = [float(bi[bt[tk]]) for tk in tasks if bt[tk] < ROWS]
            blk_bmins.append(min(vals) if vals else 1e30)
        T_bug = kth + max(blk_bmins)
        T_fix = kth + min(blk_bmins)
        u = np.unique(np.concatenate([bt[bt < ROWS].astype(np.int64), cand.astype(np.int64)]))
        u_av, u_lv, u_bi = av[u], lv[u], bi[u]
        u_lo = (u_lv - 1e-5*(1+np.abs(u_av))) + u_bi
        u_hi = (u_av + np.maximum(0.0, u_av - u_lv) + 1e-5*(1+np.abs(u_av))) + u_bi
        u_sc = u_av + u_bi
        j_lo = int(np.argmax(u_lo)); lo_best = float(u_lo[j_lo]); lo_id = int(u[j_lo])
        t2h = np.argpartition(u_hi, -2)[-2:]; t2h = t2h[np.argsort(-u_hi[t2h])]
        other_h = float(u_hi[t2h[1]]) if int(u[t2h[0]]) == lo_id else float(u_hi[t2h[0]])
        old_pass = (lo_best > T_bug) and (lo_best > other_h)
        s1_best = float(u_sc.max())
        new_pass = (s1_best > T_fix)
        if not old_pass: old_fbs += 1
        if not new_pass: new_fbs += 1
        rows_info.append((av, lv, cand, kth, tid, tmrg, old_pass, new_pass))
        prev = tid
    return anc, old_fbs, new_fbs, rows_info

best_mix = None
best_hard = None
for ai in range(N_ANCH):
    anc, ofb, nfb, info = eval_anchor(ai)
    print(f"anchor {ai:2d} (tok={anc:6d}): old_fb={ofb}/5 new_fb={nfb}/5 | old={[int(not x[6]) for x in info]} new={[int(not x[7]) for x in info]}")
    if best_mix is None and ofb == 2 and nfb >= 1:
        best_mix = (ai, anc, ofb, nfb, info)
    if best_hard is None or ofb > best_hard[2]:
        best_hard = (ai, anc, ofb, nfb, info)

def save_fixture(path, anc, info):
    # Compact binary:
    # header: u32 rows(43094), u32 m(5), u32 anchor, u32 pad
    # ref_tok[5] u32, ref_mrg[5] f32, lthr[5] f32, counts[5] u32
    # approx[5*ROWS] f32, logits_L[5*ROWS] f32, cand_rows[5*ROWS] u32
    with open(path, 'wb') as f:
        f.write(struct.pack('<4I', ROWS, 5, anc, 0))
        f.write(np.array([x[4] for x in info], dtype=np.uint32).tobytes())
        f.write(np.array([x[5] for x in info], dtype=np.float32).tobytes())
        f.write(np.array([x[3] for x in info], dtype=np.float32).tobytes())
        f.write(np.array([len(x[2]) for x in info], dtype=np.uint32).tobytes())
        for x in info: f.write(x[0].astype(np.float32).tobytes())
        for x in info: f.write(x[1].astype(np.float32).tobytes())
        for x in info:
            buf = np.zeros(ROWS, dtype=np.uint32)
            buf[:len(x[2])] = x[2]
            f.write(buf.tobytes())
    print(f"Saved {path} (anc={anc}, old_fb={sum(not x[6] for x in info)}/5, new_fb={sum(not x[7] for x in info)}/5)")

# Also save shared real weights for card 0 (embed bf16 [129280,256], head bf16 [43094,256])
me_f32.to(torch.bfloat16).view(torch.uint16).numpy().tofile(OUT / 'embed_bf16.bin')
mh_f32.to(torch.bfloat16).view(torch.uint16).numpy().tofile(OUT / 'head_c0_bf16.bin')
print("Saved real embed_bf16.bin and head_c0_bf16.bin (bf16)")

if best_mix:
    save_fixture(OUT / 'prose2_mix.bin', best_mix[1], best_mix[4])
save_fixture(OUT / 'prose2_hard.bin', best_hard[1], best_hard[4])
