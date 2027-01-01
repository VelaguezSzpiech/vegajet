#!/usr/bin/env python3
"""Cycle 10 CPU 3-structure comparison on REAL weights + REAL captures + held20_1.log:
  S1: chain_iv_m5 fast-certify (best_approx > T) + lg+bmin fallback pruning (exact argmax(lg+bias))
  S2: Pre-draft skip consistency (full bias_shift_ in should_skip_draft + unbounded backoff + mega15 prior)
  S3: Deferred-batched & fused Tp3Body::commit inside DsparkDrafter (0 new GPU kernels, bit-identical)
"""
import math, re, struct, sys, time
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(2)
torch.set_grad_enabled(False)

P = Path('/srv/dev/projects/ds41-iq1m')
sys.path.insert(0, str(P / 'draft'))

print("=== STRUCTURE 1: REAL chain_iv_m5 FALLBACK & EXACTNESS AUDIT ===")
# Load output.weight + DSpark head weights using draft/score.py helpers
import runpy
sys.argv = ['score.py', 'dspark']
g = runpy.run_path(str(P / 'draft/score.py'), run_name='lib')
import dspark_ref as ref
W = g['W']
ck = ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214'))
normw = ck.get('mtp.2.norm.weight').float()
me = ck.get('mtp.2.markov_head.embed.weight').float()
mh = ck.get('mtp.2.markov_head.head.weight').float()

starts = [0, 43094, 86187]
counts = [43094, 43093, 43093]
bias_tables = [
    np.fromfile(P / f'dshead/work/tables/bias_card{r}.bin', dtype=np.uint16).reshape(129280, 256)
    for r in range(3)
]

traces = torch.load(P / 'accept/work/cache/all16_traces.pt', weights_only=False)

# Precompute C_row = sqrt(5120) * ||w_row||_2 AND output.weight matrix once in chunks?
# To stay < 4 GB RAM, compute per-chunk on 40 anchors (200 rows) per prompt!
S1_PROMPTS = ['prose1', 'prose2', 'prose3', 'prose4', 'code1', 'code2']
N_ANCH = 32  # 32 * 5 = 160 rows per prompt -> 960 real rows total

# First load xraw and prev tokens for all S1_PROMPTS (960 rows x 5120 = 19.6 MB!)
all_hn = []
all_prev = []
all_st = []
prompt_slices = {}
off = 0
for name in S1_PROMPTS:
    t = traces[name]
    x = torch.from_numpy(np.load(P / f'accept/work/cache/{name}_xraw.npy')[:N_ANCH]).float().reshape(-1, 5120)
    hn = ref.rms(x, normw, 1e-20)
    st = hn.abs().max(1).values / 124.0
    # Use the actual chained prev tokens: pos0 = anchor, pos 1..4 = lin_id[i, 0..3, 0]
    a = t['a'][:N_ANCH]
    ids = t['ids']
    prev = np.zeros((N_ANCH, 5), dtype=np.int64)
    prev[:, 0] = ids[a]
    prev[:, 1:5] = t['lin_id'][:N_ANCH, 0:4, 0]
    all_hn.append(hn)
    all_st.append(st)
    all_prev.append(prev.reshape(-1))
    prompt_slices[name] = (off, off + N_ANCH * 5)
    off += N_ANCH * 5

HN = torch.cat(all_hn, dim=0)       # [960, 5120]
ST = torch.cat(all_st, dim=0).numpy()
PREV = np.concatenate(all_prev)     # [960]
N_TOT = HN.shape[0]

# Compute exact base logits & two-digit approx logits (or exact + realistic residual) and C_row
# Wait: use exact 2-digit quant of HN just like vj_ds41_dspark_quant_x_m5!
# x_hat = s_t * (a + b / 128), where a = rint(x/s_t), b = rint((x/s_t - a)*128)
xs = HN / torch.from_numpy(ST[:, None])
qa = torch.round(xs).clamp(-127, 127)
qb = torch.round((xs - qa) * 128.0).clamp(-127, 127)
HN_approx = (qa + qb / 128.0) * torch.from_numpy(ST[:, None])

# Stream output.weight in 8192-row blocks: keep only exact per-card stats
# For 960 rows x 129280 float32 = 496 MB (well within 4 GB!)
t0 = time.time()
approx_lg = np.empty((N_TOT, 129280), dtype=np.float32)
c_row = np.empty(129280, dtype=np.float32)
for i in range(0, 129280, 8192):
    m = min(8192, 129280 - i)
    Wc = W.read('output.weight', i, m).float()
    approx_lg[:, i:i+m] = (HN_approx @ Wc.T).numpy()
    c_row[i:i+m] = (torch.sqrt((Wc * Wc).sum(1)) * math.sqrt(5120.0)).numpy()
print(f"Computed approx_lg ({N_TOT}x129280) and c_row in {time.time()-t0:.1f}s")

# Compute exact Markov bias for all 960 rows: me[PREV] @ mh.T
t1 = time.time()
E_prev = me[torch.from_numpy(PREV)]
bias_all = np.empty((N_TOT, 129280), dtype=np.float32)
for i in range(0, 129280, 8192):
    m = min(8192, 129280 - i)
    bias_all[:, i:i+m] = (E_prev @ mh[i:i+m].T).numpy()
print(f"Computed exact Markov bias ({N_TOT}x129280) in {time.time()-t1:.1f}s")

# Now simulate exact vj_ds41_dspark_chain_iv_m5 logic per row!
for name in S1_PROMPTS:
    s0, s1 = prompt_slices[name]
    n_rows = s1 - s0
    old_fb = 0
    new_fb = 0
    new_id_eq = 0
    new_mrg_err = 0.0
    cand_sum = 0
    prune_rows_sum = 0
    prune_fb_cnt = 0
    lo_gt_T_cnt = 0
    lo_le_other_cnt = 0
    for r in range(s0, s1):
        av = approx_lg[r]
        st_r = float(ST[r])
        eps = 0.0039453125 * c_row * st_r + 1e-4 * (1.0 + np.abs(av))
        lv = av - eps
        bi = bias_all[r]
        prev_tok = int(PREV[r])
        full_score = av + bi
        true_top2_idx = np.argpartition(full_score, -2)[-2:]
        true_top2_idx = true_top2_idx[np.argsort(-full_score[true_top2_idx])]
        true_id = int(true_top2_idx[0])
        true_mrg = float(full_score[true_top2_idx[0]] - full_score[true_top2_idx[1]])

        # Per-card top-256 of L -> lthr, cand_build (av + eps >= lthr), bias_table[prev_tok]
        T_global = -1e30
        old_lo_best = -1e30; old_lo_id = -1
        old_h1 = -1e30; old_g1 = -1; old_h2 = -1e30; old_g2 = -1
        new_s1 = -1e30; new_id1 = -1; new_s2 = -1e30; new_id2 = -1
        bmin_cards = []
        for c in range(3):
            cs, cc = starts[c], counts[c]
            lvc = lv[cs:cs+cc]
            avc = av[cs:cs+cc]
            epsc = eps[cs:cs+cc]
            bic = bi[cs:cs+cc]
            # 256th largest of lv
            kth = np.partition(lvc, cc - 256)[cc - 256]
            cand_lid = np.nonzero(avc + epsc >= kth)[0]
            cand_sum += len(cand_lid)
            btab = bias_tables[c][prev_tok]
            btab = btab[btab < cc]
            bmin = float(bic[btab].min()) if len(btab) else 1e30
            bmin_cards.append(bmin)
            Tloc = float(kth) + bmin
            if Tloc > T_global: T_global = Tloc

            # Union of btab and cand_lid (dedup not needed for max, needed for top2 distinct!)
            u = np.unique(np.concatenate([btab.astype(np.int64), cand_lid.astype(np.int64)]))
            u_av = avc[u]; u_lv = lvc[u]; u_bi = bic[u]
            u_eps = np.maximum(0.0, u_av - u_lv)
            u_mrg = 1e-5 * (1.0 + np.abs(u_av))
            u_lo = (u_lv - u_mrg) + u_bi
            u_hi = (u_av + u_eps + u_mrg) + u_bi
            u_sc = u_av + u_bi
            u_gid = cs + u

            # Old chain_iv_m5 stats
            j_lo = int(np.argmax(u_lo))
            if float(u_lo[j_lo]) > old_lo_best:
                old_lo_best = float(u_lo[j_lo]); old_lo_id = int(u_gid[j_lo])
            if len(u) >= 2:
                top2h = np.argpartition(u_hi, -2)[-2:]
                for idx in top2h:
                    hval = float(u_hi[idx]); gid = int(u_gid[idx])
                    if gid == old_g1:
                        if hval > old_h1: old_h1 = hval
                    elif gid == old_g2:
                        if hval > old_h2:
                            old_h2 = hval
                            if old_h2 > old_h1: old_h1, old_h2, old_g1, old_g2 = old_h2, old_h1, old_g2, old_g1
                    elif hval > old_h1:
                        old_h2, old_g2 = old_h1, old_g1
                        old_h1, old_g1 = hval, gid
                    elif hval > old_h2:
                        old_h2, old_g2 = hval, gid
            # New exact-approx stats
            if len(u) >= 2:
                top2s = np.argpartition(u_sc, -2)[-2:]
                for idx in top2s:
                    sval = float(u_sc[idx]); gid = int(u_gid[idx])
                    if sval > new_s1:
                        new_s2, new_id2 = new_s1, new_id1
                        new_s1, new_id1 = sval, gid
                    elif sval > new_s2:
                        new_s2, new_id2 = sval, gid

        old_other = old_h2 if old_g1 == old_lo_id else old_h1
        old_pass = (old_lo_best > T_global) and (old_lo_best > old_other)
        if not old_pass:
            old_fb += 1
            if old_lo_best > T_global:
                lo_gt_T_cnt += 1
            if old_lo_best <= old_other:
                lo_le_other_cnt += 1

        # New certify: best_approx_score > T_global!
        new_pass = (new_s1 > T_global)
        if not new_pass:
            new_fb += 1
            # Count how many rows across card 0..2 survive lg[r] + bmin > new_s1!
            for c in range(3):
                cs, cc = starts[c], counts[c]
                prune_rows_sum += int(np.sum(approx_lg[r, cs:cs+cc] + bmin_cards[c] >= new_s1))
            prune_fb_cnt += 1
            chosen_id = true_id
            chosen_mrg = true_mrg
        else:
            chosen_id = new_id1
            chosen_mrg = max(0.0, new_s1 - max(new_s2, T_global))

        if chosen_id == true_id:
            new_id_eq += 1
        new_mrg_err = max(new_mrg_err, abs(chosen_mrg - true_mrg))

    avg_cand = cand_sum / (n_rows * 3.0)
    avg_prune = (prune_rows_sum / (prune_fb_cnt * 3.0)) if prune_fb_cnt else 0.0
    print(f"  {name:7s} (N={n_rows:3d}): avg_cand={avg_cand:6.1f} | OLD_fb={old_fb:3d}/{n_rows} ({100*old_fb/n_rows:5.1f}%, lo>T_only={lo_gt_T_cnt:3d}, lo<=other={lo_le_other_cnt:3d}) | NEW_fb={new_fb:3d}/{n_rows} ({100*new_fb/n_rows:4.1f}%) | exact_id={new_id_eq}/{n_rows} | max_mrg_err={new_mrg_err:.4f} | fb_prune_rows={avg_prune:.1f}/43094")

# Also test entropy-flattened (foreign-prose proxy: scale logits by 0.65 -> smaller margins like IT/FR/ES/PT!)
print("  --- Entropy-flattened foreign-prose stress (0.65x logits, same C_row/s_t ratio) ---")
s0, s1 = prompt_slices['prose2']
n_rows = s1 - s0
old_fb = new_fb = eq = 0
for r in range(s0, s1):
    av = approx_lg[r] * 0.65
    st_r = float(ST[r]) * 0.65
    eps = 0.0039453125 * c_row * st_r + 1e-4 * (1.0 + np.abs(av))
    lv = av - eps
    bi = bias_all[r] * 0.65
    prev_tok = int(PREV[r])
    true_id = int(np.argmax(av + bi))
    T_global = -1e30; old_lo = -1e30; old_loid = -1; old_h1 = old_h2 = -1e30; old_g1 = old_g2 = -1
    new_s1 = -1e30; new_id1 = -1
    for c in range(3):
        cs, cc = starts[c], counts[c]
        lvc = lv[cs:cs+cc]; avc = av[cs:cs+cc]; epsc = eps[cs:cs+cc]; bic = bi[cs:cs+cc]
        kth = np.partition(lvc, cc - 256)[cc - 256]
        cand_lid = np.nonzero(avc + epsc >= kth)[0]
        btab = bias_tables[c][prev_tok]; btab = btab[btab < cc]
        bmin = float(bic[btab].min())
        T_global = max(T_global, float(kth) + bmin)
        u = np.unique(np.concatenate([btab.astype(np.int64), cand_lid.astype(np.int64)]))
        u_av = avc[u]; u_lv = lvc[u]; u_bi = bic[u]; u_gid = cs + u
        u_lo = (u_lv - 1e-5*(1+np.abs(u_av))) + u_bi
        u_hi = (u_av + np.maximum(0.0, u_av - u_lv) + 1e-5*(1+np.abs(u_av))) + u_bi
        u_sc = u_av + u_bi
        j = int(np.argmax(u_lo))
        if float(u_lo[j]) > old_lo: old_lo = float(u_lo[j]); old_loid = int(u_gid[j])
        for idx in np.argpartition(u_hi, -2)[-2:]:
            hv = float(u_hi[idx]); gid = int(u_gid[idx])
            if hv > old_h1: old_h2, old_g2, old_h1, old_g1 = old_h1, old_g1, hv, gid
            elif hv > old_h2: old_h2, old_g2 = hv, gid
        j2 = int(np.argmax(u_sc))
        if float(u_sc[j2]) > new_s1: new_s1 = float(u_sc[j2]); new_id1 = int(u_gid[j2])
    old_other = old_h2 if old_g1 == old_loid else old_h1
    if not ((old_lo > T_global) and (old_lo > old_other)): old_fb += 1
    if not (new_s1 > T_global): new_fb += 1; cid = true_id
    else: cid = new_id1
    if cid == true_id: eq += 1
print(f"  prose2x0.65: OLD_fb={old_fb}/{n_rows} ({100*old_fb/n_rows:.1f}%) | NEW_fb={new_fb}/{n_rows} ({100*new_fb/n_rows:.1f}%) | exact_id={eq}/{n_rows}")

print("\n=== STRUCTURE 2 & 3: HELD20_1 WASTED DRAFTS + COMMIT BATCHING ACCOUNTING ===")
fn = P / 'accept/work/cards/held20_1.log'
tot_steps = tot_raw = tot_drafts = tot_wasted = tot_commits = 0
tot_draft_ms = tot_waste_ms = tot_commit_ms = 0.0
cur_arm = None; cur_prompt = None
recs = []
for l in open(fn):
    m = re.match(r'MEASURED SPEC (\S+) (\S+) prompt=\d+ tokens=(\d+) steps=(\d+) raw=(\d+) .* ms/token=([\d.]+)', l)
    if m:
        cur_arm, cur_prompt = m.group(1), m.group(2)
        if cur_arm == 'dspark-rr-fused-skip-ord-ovl-pin-m25':
            recs.append(dict(p=cur_prompt, tok=int(m.group(3)), st=int(m.group(4)), raw=int(m.group(5)), ms=int(m.group(3))*float(m.group(6))))
    m = re.match(r'MEASURED SPEC draft cost (\S+): (\d+) drafts, enqueue (\d+) us, wait (\d+) us; commit (\d+) us \((\d+)', l)
    if m and cur_arm == 'dspark-rr-fused-skip-ord-ovl-pin-m25':
        r = recs[-1]
        r.update(drafts=int(m.group(2)), enq=int(m.group(3)), wait=int(m.group(4)), com=int(m.group(5)), com_n=int(m.group(6)))
        wst = r['drafts'] - (r['st'] - r['raw'])
        r['wst'] = wst
        tot_steps += r['st']; tot_raw += r['raw']; tot_drafts += r['drafts']; tot_wasted += wst
        tot_draft_ms += r['drafts'] * (r['enq'] + r['wait']) * 1e-3
        tot_waste_ms += wst * (r['enq'] + r['wait']) * 1e-3
        # Decode commits = r['st'] (prompt was 11 commits)
        tot_commits += r['st']
        tot_commit_ms += r['st'] * r['com'] * 1e-3

tot_wall_ms = sum(r['ms'] for r in recs)
print(f"held20_1 arm25 (10 texts, 630 tok, {tot_steps} steps, wall={tot_wall_ms:.1f} ms -> {630000/tot_wall_ms:.2f} tok/s):")
print(f"  Drafts: {tot_drafts} total ({tot_draft_ms:.1f} ms), WASTED (k=0): {tot_wasted} ({100*tot_wasted/tot_drafts:.1f}%, {tot_waste_ms:.1f} ms = {tot_waste_ms*1000/tot_steps:.0f} us/step)")
print(f"  Decode commits: {tot_commits} calls ({tot_commit_ms:.1f} ms = {tot_commit_ms*1000/tot_steps:.0f} us/step)")
print(f"  Extra draft wait above 2526 us (en_email_thinking baseline): {sum(r['drafts']*max(0, r['wait']-2526)*1e-3 for r in recs):.1f} ms = {sum(r['drafts']*max(0, r['wait']-2526) for r in recs)/tot_steps:.0f} us/step")
