#!/usr/bin/env python3
"""Exact sequential greedy evaluation of speculative decoding structures on all 16 IQ1_S captures.
Zero sampling bias: advances pos += emitted step by step from prompt_len to n-5.
Cross-validates calibration leave-one-prompt-out across the 6 prose + 6 code (+ 4 thinking) prompts.
"""
import math, sys
from pathlib import Path
import numpy as np
import torch

CACHE = Path('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_traces.pt')
PROSE = [f'prose{i}' for i in range(1, 7)]
CODE  = [f'code{i}'  for i in range(1, 7)]
THINK = ['prose1t', 'prose2t', 'code1t', 'code2t']


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def fit_logistic(X, y, l2=1e-2, steps=800, lr=0.25):
    """Simple Newton/GD logistic regression on standardized features."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu = X.mean(0); sd = X.std(0) + 1e-6
    Xs = (X - mu) / sd
    w = np.zeros(Xs.shape[1] + 1, dtype=np.float64)
    Xb = np.concatenate([np.ones((len(Xs), 1)), Xs], axis=1)
    for _ in range(steps):
        p = sigmoid(Xb @ w)
        g = (Xb.T @ (p - y)) / len(y)
        g[1:] += l2 * w[1:]
        w -= lr * g
    return w, mu, sd


def pred_logistic(X, model):
    w, mu, sd = model
    X = np.asarray(X, dtype=np.float64)
    Xs = (X - mu) / sd
    return sigmoid(w[0] + Xs @ w[1:])


def fit_temp(logits_top2, lse, y):
    """Fit single temperature T on (top1_logit, lse) or margin."""
    # Grid search T in [0.5, 4.0] minimizing log-loss of p1(T) = exp((v1-lse)/T)?
    # Better: use top-4 softmax with temperature T!
    best_t, best_ll = 1.0, 1e9
    for T in np.linspace(0.7, 3.0, 47):
        # Approx calibrated top-1 prob from margin & raw p1: p_raw^(1/T) / Z_approx
        p = np.clip(np.exp(logits_top2[:, 0] - lse), 1e-6, 1.0 - 1e-6)
        p_t = sigmoid(logit(p) / T)
        ll = -np.mean(y * np.log(p_t + 1e-9) + (1 - y) * np.log(1 - p_t + 1e-9))
        if ll < best_ll:
            best_ll, best_t = ll, T
    return best_t


def build_features(tr):
    """Extract per-anchor, per-slot features for linear chain [A, 5, F]."""
    A = len(tr['a'])
    lv = tr['lin_val']   # [A, 5, 4]
    lse = tr['lin_lse']  # [A, 5]
    cf = tr['lin_conf']  # [A, 5]
    p1 = np.exp(lv[:, :, 0] - lse)
    p2 = np.exp(lv[:, :, 1] - lse)
    margin = lv[:, :, 0] - lv[:, :, 1]
    # Entropy proxy from top-4 + tail
    p4 = np.exp(lv - lse[:, :, None])
    ptail = np.clip(1.0 - p4.sum(-1), 1e-6, 1.0)
    ent = -(p4 * np.log(np.clip(p4, 1e-9, 1.0))).sum(-1) - ptail * np.log(ptail)
    # Features: [logit(conf), logit(p1), margin, ent, slot_idx]
    slot = np.broadcast_to(np.arange(5, dtype=np.float64)[None, :], (A, 5))
    X = np.stack([logit(cf), logit(p1), margin, ent, slot], axis=-1)
    return X, p1, p2, margin, cf


def eval_prompt_seq(tr, policy_fn, V, B, sfx_bypass_cost=0.05):
    """Exact sequential greedy walk from pos=p to n-5.
    policy_fn(i) returns (mode, tree_paths, used_draft_gpu)
      where tree_paths is a list of tuples of token IDs (draft nodes, len <= 5),
      and m = 1 + len(tree_paths) is the number of rows verified.
      If tree_paths is empty -> raw M1 step (m=1).
      used_draft_gpu=True charges B, False charges sfx_bypass_cost (if m>1) or 0 (if m==1).
    """
    ids = tr['ids']; p = int(tr['p']); a = tr['a']; A = len(a)
    n_gen = A  # positions p .. p+A-1
    pos_idx = 0
    total_toks = 0
    total_ms = 0.0
    steps = 0
    m_hist = [0] * 7
    draft_calls = 0
    sfx_bypasses = 0
    rescues = 0  # accepted via non-primary branch

    while pos_idx < A:
        paths, used_gpu, is_sfx_bypass = policy_fn(pos_idx)
        m = 1 + len(paths)
        assert 1 <= m <= 6
        m_hist[m] += 1
        if used_gpu:
            draft_calls += 1
            step_ms = B + V[m]
        elif is_sfx_bypass:
            sfx_bypasses += 1
            step_ms = sfx_bypass_cost + V[m]
        else:
            step_ms = V[1]

        # Exact greedy target match!
        pos = p + pos_idx
        truth = tuple(int(ids[pos + 1 + j]) for j in range(5))
        best_acc = 0
        best_pth = ()
        for pth in paths:
            if len(pth) <= 5 and truth[:len(pth)] == pth:
                if len(pth) > best_acc:
                    best_acc = len(pth)
                    best_pth = pth
        if best_acc > 0:
            # Check if winning path diverged from primary linear chain
            prim = tuple(int(tr['lin_id'][pos_idx, j, 0]) for j in range(best_acc))
            if best_pth != prim:
                rescues += 1
        emitted = 1 + best_acc
        total_toks += emitted
        total_ms += step_ms
        pos_idx += emitted
        steps += 1

    return dict(
        toks=total_toks, ms=total_ms, steps=steps,
        tok_per_step=total_toks / steps,
        tok_s=1000.0 * total_toks / total_ms,
        ms_per_tok=total_ms / total_toks,
        m_hist=m_hist, draft_calls=draft_calls, sfx_bypasses=sfx_bypasses, rescues=rescues,
    )


def build_candidate_pool(tr, i, p_cal_lin, alpha_cf=0.5, temp_br=1.35, sfx_boost=None):
    """Build full rooted candidate probability tree for anchor i (using ONLY DSpark head outputs + optional suffix).
    Returns list of (joint_q, path_tuple).
    p_cal_lin: calibrated P(top1 hits | parent matched) for linear slots 0..4, shape [5].
    For non-primary branches, distribute remaining mass (1 - p1_cal) proportionally to softmax(logits / temp_br)!
    """
    r0_id = tr['r0_id'][i]; r0_val = tr['r0_val'][i]; r0_lse = tr['r0_lse'][i]
    lin_id = tr['lin_id'][i]; lin_val = tr['lin_val'][i]; lin_lse = tr['lin_lse'][i]

    def branch_probs(vals, lse, p_top1):
        # Top-1 gets p_top1; runners-up split (1 - p_top1) by tempered softmax ratio
        raw = np.exp((vals - vals[0]) / temp_br)
        # Estimate total tail mass relative to top-1
        p_raw1 = float(np.exp(vals[0] - lse))
        # Relative weight of runner-up r vs all non-top1 tokens:
        non1_raw = np.exp(vals[1:] - lse)
        denom = max(1e-6, 1.0 - p_raw1)
        shares = np.clip(non1_raw / denom, 0.0, 1.0)
        # Re-normalize if sum > 0.95
        s = shares.sum()
        if s > 0.95:
            shares = shares * (0.95 / s)
        out = np.empty(len(vals), dtype=np.float64)
        out[0] = p_top1
        out[1:] = (1.0 - p_top1) * shares
        return out

    # Slot 0 probabilities for top-5
    p0 = branch_probs(r0_val, r0_lse, float(p_cal_lin[0]))
    nodes = {}  # path_tuple -> q

    def add(pth, q):
        if pth not in nodes or q > nodes[pth]:
            nodes[pth] = q

    # Depth 1: top-5 at root
    for r in range(5):
        add((int(r0_id[r]),), float(p0[r]))

    # Primary linear chain + forks at depth 1, 2, 3, 4
    q = float(p0[0])
    a1 = int(r0_id[0])
    path = (a1,)
    for j in range(1, 5):
        pj = branch_probs(lin_val[j], lin_lse[j], float(p_cal_lin[j]))
        # Fork to runner-up at slot j
        q_alt = q * float(pj[1])
        alt_tok = int(lin_id[j, 1])
        add(path + (alt_tok,), q_alt)
        if j == 1:
            # Fork-at-1 continuations: a1 -> alt2 -> cont3 -> cont4
            c3_p1 = float(np.exp(tr['f1_d2_val'][i, 0] - tr['f1_d2_lse'][i]))
            c3_cf = float(tr['f1_d2_conf'][i])
            p_c3 = alpha_cf * c3_cf + (1 - alpha_cf) * c3_p1
            c3_tok = int(tr['f1_d2_id'][i, 0])
            add(path + (alt_tok, c3_tok), q_alt * p_c3)
            c4_p1 = float(np.exp(tr['f1_d3_val'][i] - tr['f1_d3_lse'][i]))
            c4_cf = float(tr['f1_d3_conf'][i])
            p_c4 = alpha_cf * c4_cf + (1 - alpha_cf) * c4_p1
            add(path + (alt_tok, c3_tok, int(tr['f1_d3_id'][i])), q_alt * p_c3 * p_c4)
        elif j == 2:
            # Fork-at-2 continuation: a1 -> a2 -> alt3 -> cont4
            c4_p1 = float(np.exp(tr['f2_d3_val'][i, 0] - tr['f2_d3_lse'][i]))
            c4_cf = float(tr['f2_d3_conf'][i])
            p_c4 = alpha_cf * c4_cf + (1 - alpha_cf) * c4_p1
            add(path + (alt_tok, int(tr['f2_d3_id'][i, 0])), q_alt * p_c4)
        q = q * float(pj[0])
        path = path + (int(lin_id[j, 0]),)
        add(path, q)

    # Root runner-up branches r=1, 2, 3 (b1, c1, d1)
    for r in range(3):
        qr = float(p0[r + 1])
        rtok = int(r0_id[r + 1])
        p1_raw = float(np.exp(tr['br_d1_val'][i, r, 0] - tr['br_d1_lse'][i, r]))
        cf1 = float(tr['br_d1_conf'][i, r])
        p_b2 = alpha_cf * cf1 + (1 - alpha_cf) * p1_raw
        b2_tok = int(tr['br_d1_id'][i, r, 0])
        add((rtok, b2_tok), qr * p_b2)
        # Runner-up at depth 1 of b1
        p1_alt_raw = float(np.exp(tr['br_d1_val'][i, r, 1] - tr['br_d1_lse'][i, r]))
        add((rtok, int(tr['br_d1_id'][i, r, 1])), qr * min(0.5, p1_alt_raw))
        if r < 2:
            p2_raw = float(np.exp(tr['br_d2_val'][i, r, 0] - tr['br_d2_lse'][i, r]))
            cf2 = float(tr['br_d2_conf'][i, r])
            p_b3 = alpha_cf * cf2 + (1 - alpha_cf) * p2_raw
            b3_tok = int(tr['br_d2_id'][i, r, 0])
            add((rtok, b2_tok, b3_tok), qr * p_b2 * p_b3)
            if r == 0:
                p3_raw = float(np.exp(tr['br_d3_val'][i] - tr['br_d3_lse'][i]))
                cf3 = float(tr['br_d3_conf'][i])
                p_b4 = alpha_cf * cf3 + (1 - alpha_cf) * p3_raw
                add((rtok, b2_tok, b3_tok, int(tr['br_d3_id'][i])), qr * p_b2 * p_b3 * p_b4)

    # Optional suffix candidate injection!
    if sfx_boost is not None:
        sl = int(tr['sfx_len'][i])
        if sl >= sfx_boost['min_len']:
            st0 = int(tr['sfx_tok'][i, 0])
            if st0 >= 0:
                # Boost probability of suffix match path
                p_s0 = max(float(tr['sfx_p0'][i]), sfx_boost['p_by_len'].get(min(sl, 5), 0.35))
                p_s0 = min(0.95, p_s0)
                add((st0,), p_s0)
                # Continuation along suffix tokens
                qs = p_s0
                sp = (st0,)
                for k in range(1, 5):
                    stk = int(tr['sfx_tok'][i, k])
                    if stk < 0:
                        break
                    qs *= sfx_boost['cont_decay']
                    sp = sp + (stk,)
                    add(sp, qs)
                # Also DSpark Markov continuation after st0
                c1_tok = int(tr['sfx_c1_id'][i])
                c1_p = float(np.exp(tr['sfx_c1_val'][i] - tr['sfx_c1_lse'][i]))
                add((st0, c1_tok), p_s0 * c1_p)

    # Convert to sorted connected prefix list
    items = sorted(nodes.items(), key=lambda kv: (-kv[1], len(kv[0])))
    return items


def greedy_tree(items, max_nodes):
    """Exact max-expected-acceptance connected rooted subtree of up to max_nodes draft nodes."""
    chosen = []
    q_list = []
    seen = {()}
    # Iterate greedily ensuring parent is already in seen (may need multi-pass if suffix boosted child)
    rem = list(items)
    while len(chosen) < max_nodes:
        picked = False
        for idx, (pth, q) in enumerate(rem):
            if pth not in seen and pth[:-1] in seen:
                seen.add(pth)
                chosen.append(pth)
                q_list.append(q)
                rem.pop(idx)
                picked = True
                break
        if not picked:
            break
    return chosen, q_list


def main():
    traces = torch.load(CACHE, weights_only=False)
    names = PROSE + CODE + THINK

    # 1. Fit leave-one-prompt-out calibrated probability model (conf_head + softmax + margin + ent)
    feat_all = {}
    y_all = {}
    for name in names:
        tr = traces[name]
        X, p1, p2, margin, cf = build_features(tr)
        ids = tr['ids']; a = tr['a']
        truth = ids[a[:, None] + np.arange(1, 6)]
        ok_slot = (tr['lin_id'][:, :, 0] == truth).astype(np.float64)
        prev_ok = np.concatenate([np.ones((len(a), 1)), np.cumprod(ok_slot[:, :-1], axis=1)], axis=1)
        feat_all[name] = (X, p1, cf, prev_ok, ok_slot)

    # Check calibration Brier & log-loss across all 6 prose + 6 code (slot 0 and conditional slots 0..4)
    print("=== CALIBRATION COMPARISON (leave-one-prompt-out across 16 prompts) ===")
    cal_preds = {}
    for name in names:
        # Train on all OTHER prompts!
        Xs, ys = [], []
        for other in names:
            if other == name: continue
            X, p1, cf, prev_ok, ok_slot = feat_all[other]
            mask = prev_ok > 0.5
            Xs.append(X[mask]); ys.append(ok_slot[mask])
        mod = fit_logistic(np.concatenate(Xs, 0), np.concatenate(ys, 0))
        X, p1, cf, prev_ok, ok_slot = feat_all[name]
        p_cal = pred_logistic(X.reshape(-1, X.shape[-1]), mod).reshape(X.shape[0], 5)
        cal_preds[name] = p_cal

    for grp_name, grp in [('PROSE (6)', PROSE), ('CODE (6)', CODE), ('THINK (4)', THINK)]:
        b_cf = []; b_p1 = []; b_cal = []
        ll_cf = []; ll_p1 = []; ll_cal = []
        for name in grp:
            X, p1, cf, prev_ok, ok_slot = feat_all[name]
            m = prev_ok > 0.5
            y = ok_slot[m]; c = np.clip(cf[m], 1e-4, 1-1e-4); s = np.clip(p1[m], 1e-4, 1-1e-4); h = np.clip(cal_preds[name][m], 1e-4, 1-1e-4)
            b_cf.append(np.mean((c - y)**2)); b_p1.append(np.mean((s - y)**2)); b_cal.append(np.mean((h - y)**2))
            ll_cf.append(-np.mean(y*np.log(c)+(1-y)*np.log(1-c)))
            ll_p1.append(-np.mean(y*np.log(s)+(1-y)*np.log(1-s)))
            ll_cal.append(-np.mean(y*np.log(h)+(1-y)*np.log(1-h)))
        print(f"  {grp_name:10s}: Brier conf={np.mean(b_cf):.4f} softmax={np.mean(b_p1):.4f} FUSED={np.mean(b_cal):.4f} | "
              f"LogLoss conf={np.mean(ll_cf):.4f} softmax={np.mean(ll_p1):.4f} FUSED={np.mean(ll_cal):.4f}")

    # 2. Define timing regimes
    regimes = [
        ("MEGA5_CUR (M1=11.07, M6=30.27, B=2.70)", [0, 11.071, 16.9, 20.5, 24.0, 27.1, 30.269], 2.70),
        ("GOAL_TGT  (M1=6.67,  M6=14.45, B=2.20)", [0, 6.67,  8.8,  10.3, 11.7, 13.1, 14.45],  2.20),
        ("GOAL_FAST (M1=6.67,  M6=14.45, B=1.20)", [0, 6.67,  8.8,  10.3, 11.7, 13.1, 14.45],  1.20),
        ("DRAFT3    (M1=26.62, M6=56.75, B=2.63)", [0, 26.62, 32.42, 38.84, 46.68, 50.72, 56.75], 2.63),
    ]

    sfx_cfg = dict(min_len=2, p_by_len={2: 0.35, 3: 0.65, 4: 0.80, 5: 0.88}, cont_decay=0.75)

    for reg_name, V, B in regimes:
        print(f"\n=====================================================================================")
        print(f"REGIME: {reg_name}  | Raw M1 = {1000.0/V[1]:.1f} tok/s")
        print(f"=====================================================================================")

        def run_suite(label, make_pol):
            res = {}
            for name in names:
                tr = traces[name]
                pol = make_pol(name, tr, cal_preds[name])
                res[name] = eval_prompt_seq(tr, pol, V, B)
            # Aggregate tok/s (total tokens / total time!) and mean tok/step
            def agg(grp):
                toks = sum(res[n]['toks'] for n in grp)
                ms   = sum(res[n]['ms']   for n in grp)
                st   = sum(res[n]['steps'] for n in grp)
                resc = sum(res[n]['rescues'] for n in grp)
                sb   = sum(res[n]['sfx_bypasses'] for n in grp)
                dc   = sum(res[n]['draft_calls'] for n in grp)
                return 1000.0 * toks / ms, toks / st, resc, sb, dc, st
            pt, ps, pr, psb, pdc, pst = agg(PROSE)
            ct, cs, cr, csb, cdc, cst = agg(CODE)
            tt, ts, tr_, tsb, tdc, tst = agg(THINK)
            print(f"  {label:38s} | PROSE {pt:6.1f} tok/s ({ps:4.2f} t/s, resc={pr:3d}, sfx={psb:2d}, dr={pdc:3d}/{pst:3d}) "
                  f"| CODE {ct:6.1f} tok/s ({cs:4.2f} t/s) | THINK {tt:5.1f} ({ts:4.2f})")
            return res

        # Baseline 0: Raw M1
        run_suite("B0: Raw M1 (no draft)", lambda n, tr, pc: (lambda i: ([], False, False)))

        # Baseline 1: Fixed DSpark Linear depth 5 (M=6)
        def mk_lin(k):
            def f(n, tr, pc):
                return lambda i: ([tuple(int(tr['lin_id'][i, j, 0]) for j in range(l+1)) for l in range(k)], True, False)
            return f
        for k in (1, 2, 3, 4, 5):
            run_suite(f"B1: Fixed Linear depth-{k} (M={k+1})", mk_lin(k))

        # Baseline 2: Current StepCostTable local-ratio with raw conf_head
        def mk_local_ratio(use_fused=False):
            def f(n, tr, pc):
                def pol(i):
                    pr = pc[i] if use_fused else tr['lin_conf'][i]
                    best_k, best_r = 0, 1.0 / (B + V[1])
                    exp_t, q = 1.0, 1.0
                    for k in range(1, 6):
                        q *= float(pr[k - 1]); exp_t += q
                        r = exp_t / (B + V[k + 1])
                        if r > best_r:
                            best_r, best_k = r, k
                    paths = [tuple(int(tr['lin_id'][i, j, 0]) for j in range(l+1)) for l in range(best_k)]
                    return paths, True, False
                return pol
            return f
        run_suite("B2: Local-Ratio raw conf (current)", mk_local_ratio(False))
        run_suite("S1a: Local-Ratio FUSED score+conf", mk_local_ratio(True))

        # S1b: Renewal-Reward online lambda with FUSED score+conf (linear only)
        def mk_rr_linear(use_fused=True, predraft_skip=False):
            def f(n, tr, pc):
                # Online EWMA throughput lambda (init to raw M1 rate 1/V[1])
                state = {'lam': 1.0 / V[1], 'miss_streak': 0, 'skip': 0, 'ema_t': 1.0, 'ema_ms': V[1]}
                def pol(i):
                    if predraft_skip and state['skip'] > 0:
                        state['skip'] -= 1
                        return [], False, False
                    pr = pc[i] if use_fused else tr['lin_conf'][i]
                    # Sunk draft cost B: compare incremental verify cost V[k+1] at rate lam!
                    lam = state['lam']
                    best_k, best_val = 0, 1.0 - lam * V[1]
                    exp_t, q = 1.0, 1.0
                    for k in range(1, 6):
                        q *= float(pr[k - 1]); exp_t += q
                        val = exp_t - lam * V[k + 1]
                        if val > best_val:
                            best_val, best_k = val, k
                    # Update online lambda estimate using realized outcome? We can't see future before choosing,
                    # so update AFTER! Use expected or track actual via closure trick:
                    # Actually check if previous step missed to drive skip:
                    paths = [tuple(int(tr['lin_id'][i, j, 0]) for j in range(l+1)) for l in range(best_k)]
                    # Estimate step outcome to update lam (causal: only update state for NEXT step!)
                    ids = tr['ids']; pos = int(tr['p']) + i
                    acc = 0
                    for j in range(best_k):
                        if int(tr['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): acc += 1
                        else: break
                    em = 1 + acc; ms = B + V[best_k + 1]
                    a_ew = 0.15
                    state['ema_t'] = (1 - a_ew) * state['ema_t'] + a_ew * em
                    state['ema_ms'] = (1 - a_ew) * state['ema_ms'] + a_ew * ms
                    state['lam'] = max(1.0 / V[1], state['ema_t'] / state['ema_ms'])
                    if predraft_skip:
                        if best_k == 0 or (acc == 0 and float(pr[0]) < 0.45):
                            state['miss_streak'] += 1
                            if state['miss_streak'] >= 2:
                                state['skip'] = 2; state['miss_streak'] = 0
                        else:
                            state['miss_streak'] = 0
                    return paths, True, False
                return pol
            return f
        run_suite("S1b: Renewal-Reward Linear (raw conf)", mk_rr_linear(False, False))
        run_suite("S1c: Renewal-Reward Linear (FUSED)", mk_rr_linear(True, False))
        run_suite("S1d: S1c + Pre-Draft Streak Skip", mk_rr_linear(True, True))

        # S2: Dynamic Optimal Small Tree inside 6 rows!
        def mk_dyntree(adaptive_m=True, use_sfx_inject=False, sfx_bypass_len=0, simple_head=False):
            def f(n, tr, pc):
                state = {'lam': 1.0 / V[1], 'ema_t': 1.0, 'ema_ms': V[1]}
                def pol(i):
                    # Optional zero-draft-cost suffix bypass!
                    if sfx_bypass_len > 0 and int(tr['sfx_len'][i]) >= sfx_bypass_len and int(tr['sfx_tok'][i, 0]) >= 0:
                        stoks = [int(tr['sfx_tok'][i, k]) for k in range(5) if int(tr['sfx_tok'][i, k]) >= 0]
                        if stoks:
                            paths = [tuple(stoks[:l+1]) for l in range(len(stoks))]
                            return paths, False, True
                    pool = build_candidate_pool(tr, i, pc[i], alpha_cf=0.5, temp_br=1.35,
                                                sfx_boost=(sfx_cfg if use_sfx_inject else None))
                    if simple_head:
                        # Restrict to ONLY: primary linear chain + root runner-up b1 (+ b1->b2) + a1->alt2
                        a1 = int(tr['r0_id'][i, 0]); b1 = int(tr['r0_id'][i, 1])
                        b2 = int(tr['br_d1_id'][i, 0, 0]); alt2 = int(tr['lin_id'][i, 1, 1])
                        prim = tuple(int(tr['lin_id'][i, j, 0]) for j in range(5))
                        allowed = {prim[:l+1] for l in range(5)} | {(b1,), (b1, b2), (a1, alt2)}
                        pool = [(pth, q) for pth, q in pool if pth in allowed]
                    chosen5, q5 = greedy_tree(pool, 5)
                    if not adaptive_m:
                        best_k = len(chosen5)
                    else:
                        lam = state['lam']
                        best_k, best_val = 0, 1.0 - lam * V[1]
                        exp_t = 1.0
                        for k in range(1, len(chosen5) + 1):
                            exp_t += q5[k - 1]
                            val = exp_t - lam * V[k + 1]
                            if val > best_val:
                                best_val, best_k = val, k
                    paths = chosen5[:best_k]
                    # Causal update of lambda
                    ids = tr['ids']; pos = int(tr['p']) + i
                    truth = tuple(int(ids[pos + 1 + j]) for j in range(5))
                    acc = 0
                    for pth in paths:
                        if truth[:len(pth)] == pth: acc = max(acc, len(pth))
                    em = 1 + acc; ms = B + V[best_k + 1]
                    a_ew = 0.15
                    state['ema_t'] = (1 - a_ew) * state['ema_t'] + a_ew * em
                    state['ema_ms'] = (1 - a_ew) * state['ema_ms'] + a_ew * ms
                    state['lam'] = max(1.0 / V[1], state['ema_t'] / state['ema_ms'])
                    return paths, True, False
                return pol
            return f

        run_suite("S2a: Fixed M=6 DynTree (full head)", mk_dyntree(adaptive_m=False, use_sfx_inject=False))
        run_suite("S2b: Adaptive M=1..6 DynTree (full)", mk_dyntree(adaptive_m=True, use_sfx_inject=False))
        run_suite("S2c: Adaptive M=1..6 DynTree (simple)", mk_dyntree(adaptive_m=True, use_sfx_inject=False, simple_head=True))
        run_suite("S3a: Adaptive Linear + SfxBypass L>=3", lambda n, tr, pc: (lambda i, rr=mk_rr_linear(True, False)(n, tr, pc): ([tuple(int(tr['sfx_tok'][i, k]) for k in range(l+1)) for l in range(sum(int(tr['sfx_tok'][i, k]) >= 0 for k in range(5)))], False, True) if (int(tr['sfx_len'][i]) >= 3 and int(tr['sfx_tok'][i, 0]) >= 0) else rr(i)))
        run_suite("S4a: DynTree + SfxInject (L>=2)", mk_dyntree(adaptive_m=True, use_sfx_inject=True, sfx_bypass_len=0))
        run_suite("S4b: DynTree + SfxBypass(L>=3)+Inj", mk_dyntree(adaptive_m=True, use_sfx_inject=True, sfx_bypass_len=3))
        run_suite("S4c: Fixed M=6 DynTree + SfxBypass3", mk_dyntree(adaptive_m=False, use_sfx_inject=True, sfx_bypass_len=3))

        # Oracle upper bound (knows exact truth of M<=6 linear and M<=6 full tree!)
        def mk_oracle(tree_mode):
            def f(n, tr, pc):
                # Fixed-point oracle lambda
                lam = 1.0 / V[1]
                for _ in range(8):
                    def pol(i):
                        ids = tr['ids']; pos = int(tr['p']) + i
                        truth = tuple(int(ids[pos + 1 + j]) for j in range(5))
                        if not tree_mode:
                            acc = 0
                            for j in range(5):
                                if int(tr['lin_id'][i, j, 0]) == truth[j]: acc += 1
                                else: break
                            # choose k=acc (or 0 if 1-lam*V[1] > 1+acc-lam*(B+V[acc+1]))
                            if 1.0 + acc - lam * (B + V[acc + 1]) > 1.0 - lam * V[1]:
                                return [tuple(int(tr['lin_id'][i, j, 0]) for j in range(l+1)) for l in range(acc)], True, False
                            return [], False, False
                        else:
                            pool = build_candidate_pool(tr, i, pc[i], alpha_cf=0.5, temp_br=1.35, sfx_boost=sfx_cfg)
                            chosen5, _ = greedy_tree(pool, 5)
                            # Find longest matching path in chosen5
                            best_acc = 0
                            for pth in chosen5:
                                if truth[:len(pth)] == pth: best_acc = max(best_acc, len(pth))
                            if best_acc > 0 and 1.0 + best_acc - lam * (B + V[best_acc + 1]) > 1.0 - lam * V[1]:
                                return [truth[:l+1] for l in range(best_acc)], True, False
                            return [], False, False
                    r = eval_prompt_seq(tr, pol, V, B)
                    lam = r['tok_s'] / 1000.0
                return pol
            return f
        run_suite("ORACLE: Linear (knows truth)", mk_oracle(False))
        run_suite("ORACLE: DynTree6 (knows truth)", mk_oracle(True))


if __name__ == '__main__':
    main()
