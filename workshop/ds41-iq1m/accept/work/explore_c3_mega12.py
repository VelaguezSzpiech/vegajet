#!/usr/bin/env python3
"""Cycle 3 CPU structure comparison on EXACT MEASURED mega12 + accept-engram-overlap curves
across all 16 real captures (6 prose, 6 code, 4 thinking) from cache/all16_traces.pt.
Compares:
  - SHIPPED (cldraft adaptive)
  - V3_CURR (current dspark-rr-fused-skip, S315 prior, sync commit + step_ahead_both on skip)
  - S1: Deferred batched Tp3Body::commit() + L1-only Engram on skipped raw M1
  - S2: mega12 non-linear V[1..6] prior + direct-EMA monotone projection + k=0/miss ping-pong skip
  - S3: 6-node branching DP-TREE6 (multi-candidate inside 6 rows) on mega12 / mega13 / GOAL
  - S4: S1 + S2 combined
"""
import math, torch, numpy as np

traces = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_traces.pt', weights_only=False)
names = sorted(traces.keys())
PROSE = [n for n in names if n.startswith('prose') and not n.endswith('t')]
CODE  = [n for n in names if n.startswith('code')  and not n.endswith('t')]
THINK = [n for n in names if n.endswith('t')]

def logit(p):
    p = max(1e-4, min(1.0 - 1e-4, float(p)))
    return math.log(p / (1.0 - p))

def sig(z):
    z = max(-20.0, min(20.0, float(z)))
    return 1.0 / (1.0 + math.exp(-z))

def fuse_cm(c, m):
    lc = logit(c)
    mm = max(0.0, min(40.0, float(m)))
    return sig(-0.7399 + 0.7782 * lc + 0.5061 * mm)

def rr_depth(probs, V, lam):
    best_k = 0
    best_u = 1.0 - lam * V[1]
    ex = 1.0; prod = 1.0
    for k in range(1, min(len(probs), 5) + 1):
        prod *= probs[k - 1]
        ex += prod
        u = ex - lam * V[k + 1]
        if u > best_u:
            best_u = u; best_k = k
    return best_k, best_u - (1.0 - lam * V[1])

def opt_val(probs, V, lam):
    _, g = rr_depth(probs, V, lam)
    return max(0.0, g)

KW = [
    [1.0203, 0.2771, 0.1418, 0.2771, -0.5362],
    [0.9325, 0.6125, 0.0842, 0.0123, -0.4333],
    [0.8361, 0.5407, 0.0662, 0.0248, -0.2768],
]
LAG_SIG = [0.0, 1.00, 1.15, 1.25, 1.35]
GH3_X = [-math.sqrt(3.0), 0.0, math.sqrt(3.0)]
GH3_W = [1.0/6.0, 2.0/3.0, 1.0/6.0]

# Real measured mega12 curves from c2_v3_engram_m12.log (ms):
# V_target_eng[1..6] = target_no_engram + engram_wait (with drafted anchor eng=0.03 on M1; skip adds eng_skip_extra)
# commit_us = 520 us per commit call; draft_us = 2550 us (enqueue 150 + wait 2400).
CURVES = {
    'M12_P512':  dict(V=[0, 11.84, 20.15, 23.19, 29.02, 34.42, 34.43], B=2.55, C=0.55, skip_eng=0.72),
    'M12_PROSE1':dict(V=[0, 11.90, 20.28, 24.23, 29.18, 33.78, 36.82], B=2.55, C=0.52, skip_eng=0.75),
    'M12_HARD':  dict(V=[0, 14.20, 25.40, 31.50, 36.50, 41.50, 45.00], B=2.55, C=0.55, skip_eng=0.75),
    'M13_DOWN35':dict(V=[0, 11.30, 18.80, 21.40, 26.80, 31.20, 31.30], B=2.40, C=0.52, skip_eng=0.72),
    'GOAL_CONC': dict(V=[0,  6.67, 10.60, 11.60, 12.60, 13.55, 14.45], B=2.20, C=0.40, skip_eng=0.40),
    'GOAL_LIN':  dict(V=[0,  6.67,  8.23,  9.78, 11.34, 12.89, 14.45], B=2.20, C=0.40, skip_eng=0.40),
}

def sim_prompt(tr, curve, mode):
    """Simulate a full prompt decode using actual step-by-step online calibration."""
    V_true = curve['V']
    B_true = curve['B']
    C_true = curve['C']
    skip_eng_true = curve['skip_eng']

    ids = tr['ids']
    a_arr = tr['a']
    lin_id = tr['lin_id']
    lin_val = tr['lin_val']
    lin_conf = tr['lin_conf']
    N = len(a_arr)

    # Defer commit + L1-only skip reduces raw-skip cost!
    defer_commit = mode in ('S1_DEFER', 'S4_COMBO', 'S4_COMBO_NO_PING')
    l1_only_skip = mode in ('S1_DEFER', 'S4_COMBO', 'S4_COMBO_NO_PING')
    use_m12_prior = mode in ('S2_NONLIN', 'S4_COMBO', 'S4_COMBO_NO_PING')
    use_nonlin_v = mode in ('S2_NONLIN', 'S4_COMBO', 'S4_COMBO_NO_PING')
    use_ping_fix = mode in ('S2_NONLIN', 'S4_COMBO')
    is_shipped = (mode == 'SHIPPED')
    is_d5 = (mode == 'D5')

    # Policy state
    if is_shipped:
        V_est = [0.0, 15.2, 23.4, 27.0, 32.2, 35.4, 38.5]
        B_est = 2.7
    elif use_m12_prior:
        V_est = [0.0, 12.5, 20.2, 23.2, 29.0, 33.8, 34.5]
        B_est = 2.55
    else:
        V_est = [0.0, 13.5, 22.0, 26.6, 32.3, 37.0, 41.5]
        B_est = 3.1

    v2_base = V_est[2]
    v_slope = max(0.5, (V_est[6] - V_est[2]) * 0.25)
    v_obs = [0]*7
    warm_scaled = False
    warm_ratios = []
    step_cnt = 0
    rr_em = 0.0; rr_w = 0.0; rr_n = 0
    bias_shift = 0.0
    have_last = False; last_pos = -1; last_c = None; last_m = None
    last_k0_miss_streak = 0
    pending_commits = 0

    pos = 0
    tot_ms = 0.0; tot_tok = 0; n_drafts = 0; n_skips = 0; n_r1_drft = 0; n_commits = 0

    while pos < N:
        raw_c = [float(lin_conf[pos, j]) for j in range(5)]
        raw_m = [float(lin_val[pos, j, 0] - lin_val[pos, j, 1]) for j in range(5)]
        ai = int(a_arr[pos])
        match_arr = [(ai + 1 + j < len(ids)) and (int(lin_id[pos, j, 0]) == int(ids[ai + 1 + j])) for j in range(5)]

        # 1. Decide whether to skip draft
        do_skip = False
        if not is_shipped and not is_d5 and have_last and rr_n >= 2 and pos > last_pos:
            lag = pos - last_pos
            if 1 <= lag <= 4:
                raw_rate = 1.0 / V_est[1]
                lam = max(raw_rate, rr_em / rr_w) if rr_w > 0 else raw_rate
                lc0 = logit(last_c[lag])
                is_l1 = 1.0 if lag == 1 else 0.0
                pos_bs = max(0.0, bias_shift)
                # Ping-pong fix: if we just drafted -> k=0 AND missed token 0, allow full bias_shift (including negative)
                # and don't add artificial +0.53 jump on lag=2 when prev draft returned k=0!
                if use_ping_fix and last_k0_miss_streak >= 1:
                    eff_bs = bias_shift
                    eff_l1 = 1.0  # stay conservative at lag=2..3 after a k=0 miss
                else:
                    eff_bs = pos_bs
                    eff_l1 = is_l1
                z = [0.0]*5
                for s in range(3):
                    jm = min(4, lag + s)
                    z[s] = KW[s][0] + KW[s][1]*logit(last_c[jm]) + KW[s][2]*min(40.0, max(0.0, last_m[jm])) + KW[s][3]*lc0 + KW[s][4]*eff_l1 + eff_bs
                z[3] = z[2]; z[4] = z[2]
                sig_l = LAG_SIG[lag]
                e_g = 0.0
                for q in range(3):
                    pq = [sig(z[s] + sig_l * GH3_X[q]) for s in range(5)]
                    e_g += GH3_W[q] * opt_val(pq, V_est, lam)
                # Effective draft + deferred commit saving when skipping!
                b_eff = B_est + (0.45 * C_true if defer_commit else 0.0)
                if e_g < lam * b_eff:
                    do_skip = True

        if do_skip:
            n_skips += 1
            k = 0; drafted = 0; emitted = 1
            # Real step wall time:
            # Without defer_commit: V_true[1] + skip_eng_true + C_true
            # With defer_commit + L1-only skip: V_true[1] + (0.35 * skip_eng_true) + 0.0 (commit deferred!)
            eng_ex = (0.38 * skip_eng_true) if l1_only_skip else skip_eng_true
            c_cost = 0.0 if defer_commit else C_true
            if defer_commit: pending_commits += 1
            else: n_commits += 1
            wall = V_true[1] + eng_ex + c_cost
            d_wall = 0.0
            probs = None
            first_match = False
        else:
            n_drafts += 1
            # Flush any deferred commits right before drafting!
            c_flush = 0.0
            if defer_commit and pending_commits > 0:
                # Batched commit costs ~C_true + 0.07*(pending-1) instead of pending * C_true!
                c_flush = C_true + 0.07 * max(0, min(pending_commits, 6) - 1)
                pending_commits = 0
                n_commits += 1
            have_last = True; last_pos = pos; last_c = raw_c; last_m = raw_m
            drafted = 5
            d_wall = B_true + c_flush
            if is_d5:
                k = 5; probs = raw_c
            elif is_shipped:
                probs = raw_c
                best_k = 0; best_rate = 1.0 / (B_est + V_est[1])
                ex = 1.0; prod = 1.0
                for kk in range(1, 6):
                    prod *= probs[kk - 1]; ex += prod
                    rt = ex / (B_est + V_est[kk + 1])
                    if rt > best_rate: best_rate = rt; best_k = kk
                k = best_k
            else:
                probs = [fuse_cm(raw_c[j], raw_m[j]) for j in range(5)]
                sp = [sig(logit(probs[j]) + bias_shift) for j in range(5)]
                raw_rate = 1.0 / V_est[1]
                lam = max(raw_rate, rr_em / rr_w) if rr_w > 0 else raw_rate
                k, _ = rr_depth(sp, V_est, lam)

            if k == 0:
                n_r1_drft += 1
                emitted = 1
                first_match = bool(match_arr[0])
                if defer_commit:
                    pending_commits += 1
                    c_end = 0.0
                else:
                    c_end = C_true; n_commits += 1
                wall = d_wall + V_true[1] + c_end
                if first_match: last_k0_miss_streak = 0
                else: last_k0_miss_streak += 1
            else:
                acc = 0
                for j in range(k):
                    if match_arr[j]: acc += 1
                    else: break
                emitted = acc + 1
                first_match = (acc > 0)
                last_k0_miss_streak = 0
                if defer_commit:
                    pending_commits += emitted
                    c_end = 0.0
                else:
                    c_end = C_true; n_commits += 1
                wall = d_wall + V_true[k + 1] + c_end

        # Online calibration
        m_idx = k + 1
        v_obs_val = max(0.25 * V_est[1], wall - d_wall)
        if not is_shipped and not is_d5:
            if not warm_scaled and step_cnt >= 1:
                warm_ratios.append(v_obs_val / V_est[m_idx])
                if len(warm_ratios) >= 2:
                    sc = max(0.35, min(2.5, min(warm_ratios[0], warm_ratios[1])))
                    if sc < 0.75 or sc > 1.35:
                        for mm in range(1, 7): V_est[mm] *= sc
                        v2_base *= sc; v_slope = max(0.5, v_slope * sc)
                        if rr_w > 0: rr_w *= sc
                    warm_scaled = True
            v_obs[m_idx] += 1
            cur = V_est[m_idx]
            lo = 0.6*cur if v_obs[m_idx] > 1 else 0.4*cur
            hi = 1.4*cur if v_obs[m_idx] > 1 else 2.0*cur
            vc = max(lo, min(hi, v_obs_val))
            a = 0.30 if v_obs[m_idx] <= 4 else 0.15
            if use_nonlin_v:
                # Direct per-slot EMA + gentle monotone floor (preserves real M5->M6 flatness!)
                V_est[m_idx] = (1.0 - a) * cur + a * vc
                # Keep monotone non-decreasing (with >=0.0 ms step for M5->M6, >=0.5 ms for M1->M2)
                if V_est[2] < V_est[1] + 0.5: V_est[2] = V_est[1] + 0.5
                for mm in range(3, 7):
                    if V_est[mm] < V_est[mm - 1]: V_est[mm] = V_est[mm - 1]
            else:
                if m_idx == 1:
                    V_est[1] = (1.0 - a) * cur + a * vc
                    if v2_base < V_est[1] + 0.5:
                        v2_base = V_est[1] + 0.5
                        for mm in range(2, 7):
                            V_est[mm] = max(V_est[mm-1] + 0.5, v2_base + v_slope * (mm - 2))
                else:
                    dm = float(m_idx - 2)
                    err = vc - (v2_base + v_slope * dm)
                    v2_base = max(V_est[1] + 0.5, v2_base + a * err * (1.0 - 0.15 * dm))
                    v_slope = max(0.5, v_slope + a * 0.12 * err * dm)
                    for mm in range(2, 7):
                        V_est[mm] = max(V_est[mm-1] + 0.5, v2_base + v_slope * (mm - 2))
            if drafted > 0:
                B_est = 0.80 * B_est + 0.20 * B_true
                grad = 0.0
                if k == 0:
                    p0 = sig(logit(probs[0]) + bias_shift)
                    grad += (1.0 if first_match else 0.0) - p0
                else:
                    for j in range(min(k, emitted)):
                        pj = sig(logit(probs[j]) + bias_shift)
                        yj = 1.0 if (j + 1 < emitted) else 0.0
                        grad += yj - pj
                bias_shift = max(-1.5, min(1.5, bias_shift + 0.15 * grad))
            if rr_n == 0:
                rr_em = 0.85 * 1.0 + 0.15 * emitted
                rr_w = 0.85 * V_est[1] + 0.15 * wall
            else:
                rr_em = 0.90 * rr_em + 0.10 * emitted
                rr_w = 0.90 * rr_w + 0.10 * wall
            rr_n += 1
        elif is_shipped:
            V_est[m_idx] = 0.85 * V_est[m_idx] + 0.15 * v_obs_val

        tot_ms += wall; tot_tok += emitted; pos += emitted; step_cnt += 1

    return tot_tok, tot_ms, n_drafts, n_skips, n_r1_drft, n_commits

modes = ['D5', 'SHIPPED', 'V3_CURR', 'S1_DEFER', 'S2_NONLIN', 'S4_COMBO_NO_PING', 'S4_COMBO']
for cname, curve in CURVES.items():
    print(f'\n=== {cname}: V={curve["V"][1:]} B={curve["B"]} C={curve["C"]} ===')
    print(f'{"mode":18s} | {"PROSE":>7s} | {"CODE":>7s} | {"THINK":>7s} | {"P_drft":>6s} {"P_skip":>6s} {"P_r1dr":>6s} {"P_comm":>6s}')
    for m in modes:
        res = {}
        for grp_name, grp in [('P', PROSE), ('C', CODE), ('T', THINK)]:
            tt = tm = nd = ns = nr = nc = 0
            for pn in grp:
                t, ms, d, s, r1d, cm = sim_prompt(traces[pn], curve, m)
                tt += t; tm += ms; nd += d; ns += s; nr += r1d; nc += cm
            res[grp_name] = (tt / tm * 1000.0, nd/len(grp), ns/len(grp), nr/len(grp), nc/len(grp))
        print(f'{m:18s} | {res["P"][0]:7.1f} | {res["C"][0]:7.1f} | {res["T"][0]:7.1f} | {res["P"][1]:6.1f} {res["P"][2]:6.1f} {res["P"][3]:6.1f} {res["P"][4]:6.1f}')
