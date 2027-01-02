#!/usr/bin/env python3
"""Evaluate Cached-Base Draft Recycling (H1) + Score-Fused Confidence + Renewal-Reward Depth + Dynamic Tree
with exact sequential greedy simulation across all 6 prose + 6 code + 4 thinking captures.
Also tests sensitivity to V[2..5] curves and prints per-prompt breakdown for all 16 prompts.
"""
from pathlib import Path
import numpy as np
import torch

CACHE = Path('/srv/dev/projects/ds41-iq1m/accept/work/cache')
PROSE = [f'prose{i}' for i in range(1, 7)]
CODE  = [f'code{i}'  for i in range(1, 7)]
THINK = ['prose1t', 'prose2t', 'code1t', 'code2t']
NAMES = PROSE + CODE + THINK


def sigmoid(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
def logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def fit_logistic(X, y, l2=1e-2, steps=800, lr=0.25):
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    mu = X.mean(0); sd = X.std(0) + 1e-6; Xs = (X - mu) / sd
    w = np.zeros(Xs.shape[1] + 1, dtype=np.float64)
    Xb = np.concatenate([np.ones((len(Xs), 1)), Xs], axis=1)
    for _ in range(steps):
        p = sigmoid(Xb @ w)
        g = (Xb.T @ (p - y)) / len(y); g[1:] += l2 * w[1:]
        w -= lr * g
    return w, mu, sd


def pred_logistic(X, mod):
    w, mu, sd = mod
    return sigmoid(w[0] + ((np.asarray(X, dtype=np.float64) - mu) / sd) @ w[1:])


def build_fresh_features(tr):
    A = len(tr['a'])
    lv = tr['lin_val']; lse = tr['lin_lse']; cf = tr['lin_conf']
    p1 = np.exp(lv[:, :, 0] - lse)
    margin = lv[:, :, 0] - lv[:, :, 1]
    p4 = np.exp(lv - lse[:, :, None])
    ptail = np.clip(1.0 - p4.sum(-1), 1e-6, 1.0)
    ent = -(p4 * np.log(np.clip(p4, 1e-9, 1.0))).sum(-1) - ptail * np.log(ptail)
    slot = np.broadcast_to(np.arange(5, dtype=np.float64)[None, :], (A, 5))
    return np.stack([logit(cf), logit(p1), margin, ent, slot], axis=-1)


def build_rec_features(rd, e):
    # rd has ids, conf, p1, margin of shape [A-e, 5-e]
    cf = rd['conf']; p1 = rd['p1']; margin = rd['margin']
    rem = cf.shape[1]
    slot = np.broadcast_to(np.arange(rem, dtype=np.float64)[None, :], cf.shape)
    lag = np.full_like(slot, float(e))
    return np.stack([logit(cf), logit(p1), margin, slot, lag], axis=-1)


def main():
    traces = torch.load(CACHE / 'all16_traces.pt', weights_only=False)
    recycles = torch.load(CACHE / 'all16_recycle.pt', weights_only=False)

    # Leave-one-prompt-out calibration for FRESH and RECYCLED probabilities!
    fresh_feats, fresh_y, fresh_prev = {}, {}, {}
    rec_feats, rec_y, rec_prev = {}, {}, {}
    for name in NAMES:
        tr = traces[name]; ids = tr['ids']; a = tr['a']
        truth = ids[a[:, None] + np.arange(1, 6)]
        ok = (tr['lin_id'][:, :, 0] == truth).astype(np.float64)
        prev = np.concatenate([np.ones((len(a), 1)), np.cumprod(ok[:, :-1], axis=1)], axis=1)
        fresh_feats[name] = build_fresh_features(tr)
        fresh_y[name] = ok; fresh_prev[name] = prev

        rec_feats[name] = {}; rec_y[name] = {}; rec_prev[name] = {}
        for e in (1, 2, 3, 4):
            rd = recycles[name][e]
            rem = 5 - e
            ok_r = (rd['ids'] == truth[e:, :rem]).astype(np.float64)
            pr_r = np.concatenate([np.ones((len(a) - e, 1)), np.cumprod(ok_r[:, :-1], axis=1)], axis=1)
            rec_feats[name][e] = build_rec_features(rd, e)
            rec_y[name][e] = ok_r; rec_prev[name][e] = pr_r

    p_fresh = {}
    p_rec = {name: {} for name in NAMES}
    for name in NAMES:
        Xs, ys = [], []
        Xr, yr = [], []
        for other in NAMES:
            if other == name: continue
            m = fresh_prev[other] > 0.5
            Xs.append(fresh_feats[other][m]); ys.append(fresh_y[other][m])
            for e in (1, 2, 3, 4):
                mr = rec_prev[other][e] > 0.5
                Xr.append(rec_feats[other][e][mr]); yr.append(rec_y[other][e][mr])
        mf = fit_logistic(np.concatenate(Xs, 0), np.concatenate(ys, 0))
        mr = fit_logistic(np.concatenate(Xr, 0), np.concatenate(yr, 0))
        Xf = fresh_feats[name]
        p_fresh[name] = pred_logistic(Xf.reshape(-1, Xf.shape[-1]), mf).reshape(Xf.shape[0], 5)
        for e in (1, 2, 3, 4):
            Xre = rec_feats[name][e]
            p_rec[name][e] = pred_logistic(Xre.reshape(-1, Xre.shape[-1]), mr).reshape(Xre.shape[0], 5 - e)

    # Also print the pooled logistic weights (so we can implement exact 4-weight formula in C++!)
    Xs = np.concatenate([fresh_feats[n][fresh_prev[n] > 0.5] for n in NAMES], 0)
    ys = np.concatenate([fresh_y[n][fresh_prev[n] > 0.5] for n in NAMES], 0)
    w_all, mu_all, sd_all = fit_logistic(Xs, ys)
    # Convert standardized weights to raw feature weights: w0 + sum(wi * (xi - mui)/sdi)
    raw_w = w_all[1:] / sd_all
    raw_b = w_all[0] - np.sum(w_all[1:] * mu_all / sd_all)
    print(f"Pooled FRESH logistic weights (intercept, logit_conf, logit_p1, margin, ent, slot): "
          f"b={raw_b:.4f}, w={[round(x, 4) for x in raw_w]}")
    # Also 3-feature model (ONLY logit_conf, margin, slot — ZERO full-vocab logsumexp needed on GPU!!)
    Xs3 = Xs[:, [0, 2, 4]]
    w3, mu3, sd3 = fit_logistic(Xs3, ys)
    raw_w3 = w3[1:] / sd3; raw_b3 = w3[0] - np.sum(w3[1:] * mu3 / sd3)
    print(f"Pooled 3-feat (conf + top1-top2 margin + slot ONLY): b={raw_b3:.4f}, w={[round(x, 4) for x in raw_w3]}")
    # Check 3-feat Brier vs 5-feat Brier!
    p_fresh3 = {}
    for name in NAMES:
        Xtr = np.concatenate([fresh_feats[o][fresh_prev[o] > 0.5][:, [0, 2, 4]] for o in NAMES if o != name], 0)
        ytr = np.concatenate([fresh_y[o][fresh_prev[o] > 0.5] for o in NAMES if o != name], 0)
        m3 = fit_logistic(Xtr, ytr)
        Xf3 = fresh_feats[name][:, :, [0, 2, 4]]
        p_fresh3[name] = pred_logistic(Xf3.reshape(-1, 3), m3).reshape(Xf3.shape[0], 5)
    for gname, grp in [('PROSE', PROSE), ('CODE', CODE), ('THINK', THINK)]:
        b5 = np.mean([np.mean((p_fresh[n][fresh_prev[n]>0.5] - fresh_y[n][fresh_prev[n]>0.5])**2) for n in grp])
        b3 = np.mean([np.mean((p_fresh3[n][fresh_prev[n]>0.5] - fresh_y[n][fresh_prev[n]>0.5])**2) for n in grp])
        bc = np.mean([np.mean((traces[n]['lin_conf'][fresh_prev[n]>0.5] - fresh_y[n][fresh_prev[n]>0.5])**2) for n in grp])
        print(f"  {gname:6s} Brier: raw_conf={bc:.4f} | 3-feat(conf+margin+slot)={b3:.4f} | 5-feat(+softmax+ent)={b5:.4f}")

    # Now test Recycle + Adaptive Depth + Tree across timing regimes!
    def sim_recycle(name, V, B, B_rec=0.10, use_recycle=True, use_tree=False, use_skip_via_rec=False,
                    rec_thresh_bonus=0.0, use_3feat=False):
        tr = traces[name]; rec = recycles[name]
        ids = tr['ids']; p = int(tr['p']); A = len(tr['a'])
        pf = p_fresh3[name] if use_3feat else p_fresh[name]
        pr_map = p_rec[name]

        pos_idx = 0; last_body_idx = -999
        total_toks = 0; total_ms = 0.0; steps = 0
        body_calls = 0; rec_calls = 0; raw_skips = 0
        # Online EWMA of: throughput lam, and average fresh-draft net utility U_fresh!
        ema_t, ema_ms = 1.0, V[1]
        lam = 1.0 / V[1]
        # Track running mean net value of fresh draft (em - lam*(B + V[m])) vs raw (1 - lam*V[1])
        ema_fresh_adv = 0.25  # expected extra net tokens over raw M1 from running fresh DSpark

        while pos_idx < A:
            lag = pos_idx - last_body_idx
            truth = tuple(int(ids[p + pos_idx + 1 + j]) for j in range(5))
            chose_rec = False; chose_skip = False
            best_k = 0; paths = []

            if use_recycle and 1 <= lag <= 4:
                rem = 5 - lag
                rp = pr_map[lag][pos_idx - lag]  # [rem]
                # Evaluate best recycled depth k in 1..rem
                best_rk, best_ru = 0, 1.0 - lam * (B_rec + V[1])
                et, q = 1.0, 1.0
                for k in range(1, rem + 1):
                    q *= float(rp[k - 1]); et += q
                    u = et - lam * (B_rec + V[k + 1])
                    if u > best_ru:
                        best_ru, best_rk = u, k
                u_raw = 1.0 - lam * (B_rec + V[1])
                u_fresh_est = (1.0 - lam * V[1]) + ema_fresh_adv
                # Compare Recycle vs Fresh vs Skip!
                if best_rk > 0 and best_ru >= u_fresh_est + rec_thresh_bonus:
                    chose_rec = True
                    best_k = best_rk
                    rids = rec[lag]['ids'][pos_idx - lag]
                    paths = [tuple(int(rids[j]) for j in range(l + 1)) for l in range(best_k)]
                    step_ms = B_rec + V[best_k + 1]
                    rec_calls += 1
                elif use_skip_via_rec and best_rk == 0 and float(rp[0]) < 0.22 and u_raw >= u_fresh_est:
                    chose_skip = True
                    best_k = 0; paths = []
                    step_ms = B_rec + V[1]
                    raw_skips += 1

            if not chose_rec and not chose_skip:
                # Run fresh DSpark body + head!
                body_calls += 1
                last_body_idx = pos_idx
                if not use_tree:
                    pr = pf[pos_idx]
                    best_k, best_u = 0, 1.0 - lam * V[1]
                    et, q = 1.0, 1.0
                    for k in range(1, 6):
                        q *= float(pr[k - 1]); et += q
                        u = et - lam * V[k + 1]
                        if u > best_u:
                            best_u, best_k = u, k
                    paths = [tuple(int(tr['lin_id'][pos_idx, j, 0]) for j in range(l + 1)) for l in range(best_k)]
                else:
                    # Simple 2-branch dynamic tree (a1..a5 + b1, b1->b2, a1->alt2)
                    pr = pf[pos_idx]
                    r0_id = tr['r0_id'][pos_idx]; r0_val = tr['r0_val'][pos_idx]; r0_lse = tr['r0_lse'][pos_idx]
                    p_raw1 = float(np.exp(r0_val[0] - r0_lse))
                    p_raw2 = float(np.exp(r0_val[1] - r0_lse))
                    p_b1 = (1.0 - float(pr[0])) * min(0.9, p_raw2 / max(1e-6, 1.0 - p_raw1))
                    b1 = int(r0_id[1]); b2 = int(tr['br_d1_id'][pos_idx, 0, 0])
                    p_b2 = 0.5 * float(tr['br_d1_conf'][pos_idx, 0]) + 0.5 * float(np.exp(tr['br_d1_val'][pos_idx, 0, 0] - tr['br_d1_lse'][pos_idx, 0]))
                    a1 = int(r0_id[0]); alt2 = int(tr['lin_id'][pos_idx, 1, 1])
                    p_a2_r1 = float(np.exp(tr['lin_val'][pos_idx, 1, 0] - tr['lin_lse'][pos_idx, 1]))
                    p_a2_r2 = float(np.exp(tr['lin_val'][pos_idx, 1, 1] - tr['lin_lse'][pos_idx, 1]))
                    p_alt2 = float(pr[0]) * (1.0 - float(pr[1])) * min(0.9, p_a2_r2 / max(1e-6, 1.0 - p_a2_r1))
                    nodes = []
                    q = 1.0; pth = ()
                    for j in range(5):
                        q *= float(pr[j]); pth = pth + (int(tr['lin_id'][pos_idx, j, 0]),)
                        nodes.append((q, pth))
                    nodes.append((p_b1, (b1,)))
                    nodes.append((p_b1 * p_b2, (b1, b2)))
                    nodes.append((p_alt2, (a1, alt2)))
                    nodes.sort(key=lambda x: (-x[0], len(x[1])))
                    chosen, qs = [], []
                    seen = {()}
                    rem_n = list(nodes)
                    while len(chosen) < 5:
                        picked = False
                        for idx_n, (qn, pn) in enumerate(rem_n):
                            if pn not in seen and pn[:-1] in seen:
                                seen.add(pn); chosen.append(pn); qs.append(qn); rem_n.pop(idx_n); picked = True; break
                        if not picked: break
                    best_k, best_u = 0, 1.0 - lam * V[1]
                    et = 1.0
                    for k in range(1, len(chosen) + 1):
                        et += qs[k - 1]
                        u = et - lam * V[k + 1]
                        if u > best_u:
                            best_u, best_k = u, k
                    paths = chosen[:best_k]
                step_ms = B + V[best_k + 1]

            best_acc = 0
            for pth in paths:
                if truth[:len(pth)] == pth:
                    best_acc = max(best_acc, len(pth))
            em = 1 + best_acc
            total_toks += em; total_ms += step_ms; pos_idx += em; steps += 1
            a_ew = 0.15
            ema_t = (1 - a_ew) * ema_t + a_ew * em
            ema_ms = (1 - a_ew) * ema_ms + a_ew * step_ms
            lam = max(1.0 / V[1], ema_t / ema_ms)
            if not chose_rec and not chose_skip:
                adv = (em - lam * (B + V[best_k + 1])) - (1.0 - lam * V[1])
                ema_fresh_adv = (1 - a_ew) * ema_fresh_adv + a_ew * adv

        return dict(toks=total_toks, ms=total_ms, steps=steps, body=body_calls, rec=rec_calls, skip=raw_skips,
                    tok_s=1000.0 * total_toks / total_ms, t_s=total_toks / steps)

    # Test across multiple realistic V[1..6] curves!
    regimes = [
        ("MEGA5_JUMP  (11.07, 16.9, 20.5, 24.0, 27.1, 30.27; B=2.70)", [0, 11.071, 16.9, 20.5, 24.0, 27.1, 30.269], 2.70),
        ("MEGA5_LIN   (11.07, 14.9, 18.8, 22.6, 26.4, 30.27; B=2.70)", [0, 11.071, 14.91, 18.75, 22.59, 26.43, 30.269], 2.70),
        ("MEGA5_B3.4  (11.07, 16.9..30.27; B=3.40 w/commit)",          [0, 11.071, 16.9, 20.5, 24.0, 27.1, 30.269], 3.40),
        ("GOAL_TGT    (6.67,  8.8, 10.3, 11.7, 13.1, 14.45; B=2.20)",  [0, 6.67,  8.8,  10.3, 11.7, 13.1, 14.45],  2.20),
        ("GOAL_FLAT   (6.67, 10.0, 11.2, 12.3, 13.4, 14.45; B=2.20)",  [0, 6.67, 10.0, 11.2, 12.3, 13.4, 14.45],  2.20),
    ]

    for rname, V, B in regimes:
        print(f"\n=== {rname} | Raw={1000/V[1]:.1f} ===")
        configs = [
            ("B1: Fixed Depth-5 (M=6)",                 dict(use_recycle=False, use_tree=False, fixed5=True)),
            ("B2: Current Local-Ratio raw conf",        dict(local_raw=True)),
            ("S1: RR Linear (5-feat fused)",            dict(use_recycle=False, use_tree=False, use_3feat=False)),
            ("S1-3f: RR Linear (3-feat conf+margin)",   dict(use_recycle=False, use_tree=False, use_3feat=True)),
            ("S2: RR DynTree-simple (5-feat)",          dict(use_recycle=False, use_tree=True,  use_3feat=False)),
            ("S5a: RR Linear + Cached-Base Recycle",    dict(use_recycle=True,  use_tree=False, use_3feat=False, rec_thresh_bonus=0.0)),
            ("S5b: RR Linear + Recycle (bonus=-0.05)",  dict(use_recycle=True,  use_tree=False, use_3feat=False, rec_thresh_bonus=-0.05)),
            ("S5c: RR Linear + Recycle + Skip",         dict(use_recycle=True,  use_tree=False, use_3feat=False, use_skip_via_rec=True)),
            ("S5d: RR DynTree + Recycle (3-feat)",      dict(use_recycle=True,  use_tree=True,  use_3feat=True,  rec_thresh_bonus=0.0)),
            ("S5e: RR DynTree + Recycle (5-feat)",      dict(use_recycle=True,  use_tree=True,  use_3feat=False, rec_thresh_bonus=0.0)),
        ]
        for label, kw in configs:
            res = {}
            for name in NAMES:
                if kw.get('fixed5'):
                    tr = traces[name]; ids = tr['ids']; p = int(tr['p']); A = len(tr['a'])
                    i = 0; t = 0; ms = 0.0; st = 0
                    while i < A:
                        acc = 0
                        for j in range(5):
                            if int(tr['lin_id'][i, j, 0]) == int(ids[p + i + 1 + j]): acc += 1
                            else: break
                        t += 1 + acc; ms += B + V[6]; i += 1 + acc; st += 1
                    res[name] = dict(toks=t, ms=ms, steps=st, body=st, rec=0, skip=0)
                elif kw.get('local_raw'):
                    tr = traces[name]; ids = tr['ids']; p = int(tr['p']); A = len(tr['a'])
                    i = 0; t = 0; ms = 0.0; st = 0
                    while i < A:
                        pr = tr['lin_conf'][i]
                        bk, br = 0, 1.0 / (B + V[1]); et, q = 1.0, 1.0
                        for k in range(1, 6):
                            q *= float(pr[k - 1]); et += q
                            if et / (B + V[k + 1]) > br: br, bk = et / (B + V[k + 1]), k
                        acc = 0
                        for j in range(bk):
                            if int(tr['lin_id'][i, j, 0]) == int(ids[p + i + 1 + j]): acc += 1
                            else: break
                        t += 1 + acc; ms += B + V[bk + 1]; i += 1 + acc; st += 1
                    res[name] = dict(toks=t, ms=ms, steps=st, body=st, rec=0, skip=0)
                else:
                    res[name] = sim_recycle(name, V, B, **kw)
            def agg(grp):
                toks = sum(res[n]['toks'] for n in grp)
                ms   = sum(res[n]['ms']   for n in grp)
                st   = sum(res[n]['steps'] for n in grp)
                bd   = sum(res[n]['body']  for n in grp)
                rc   = sum(res[n]['rec']   for n in grp)
                return 1000.0 * toks / ms, toks / st, bd, rc, st
            pt, ps, pb, pr, pst = agg(PROSE)
            ct, cs, cb, cr, cst = agg(CODE)
            tt, ts, tb, tr_, tst = agg(THINK)
            print(f"  {label:38s} | PROSE {pt:6.1f} tok/s ({ps:4.2f} t/s, body={pb:3d} rec={pr:3d}/{pst:3d}) "
                  f"| CODE {ct:6.1f} ({cs:4.2f}, body={cb:3d} rec={cr:3d}) | THINK {tt:5.1f} ({ts:4.2f})")


if __name__ == '__main__':
    main()
