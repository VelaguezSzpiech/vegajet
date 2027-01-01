#!/usr/bin/env python3
"""CPU verification for accept-chain-iv-prune (TP=3 fold mode==2u, pruned fallback, adversarial & negative controls)."""
import math, numpy as np

kIvInvalid = 0xFFFFFFFF

def iv_upd_top(hi, gid, h1, g1, h2, g2):
    if gid == g1:
        if hi > h1: h1 = hi
        return h1, g1, h2, g2
    if gid == g2:
        if hi > h2:
            h2 = hi
            if h2 > h1:
                h1, h2 = h2, h1
                g1, g2 = g2, g1
        return h1, g1, h2, g2
    if hi > h1:
        h2, g2 = h1, g1
        h1, g1 = hi, gid
    elif hi > h2:
        h2, g2 = hi, gid
    return h1, g1, h2, g2

def iv_merge(lo, loid, h1, g1, h2, g2, T, alo, aloid, ah1, ag1, ah2, ag2, aT):
    if aloid != kIvInvalid and (loid == kIvInvalid or alo > lo or (alo == lo and aloid < loid)):
        lo, loid = alo, aloid
    if ag1 != kIvInvalid:
        h1, g1, h2, g2 = iv_upd_top(ah1, ag1, h1, g1, h2, g2)
    if ag2 != kIvInvalid:
        h1, g1, h2, g2 = iv_upd_top(ah2, ag2, h1, g1, h2, g2)
    if aT > T:
        T = aT
    return lo, loid, h1, g1, h2, g2, T

def run_tp3_prune(lg_cards, bias_cards, btab_cards, cand_cards, lthr_cards, starts, use_seed=True):
    cards_fast = []
    for c in range(3):
        lg, bias, btab, cand = lg_cards[c], bias_cards[c], btab_cards[c], cand_cards[c]
        lo, loid = -math.inf, kIvInvalid
        h1, g1, h2, g2 = -math.inf, kIvInvalid, -math.inf, kIvInvalid
        card_bmin = math.inf
        for lid in btab:
            b = float(bias[lid])
            if b < card_bmin: card_bmin = b
            s = float(lg[lid]) + b
            gid = starts[c] + int(lid)
            if loid == kIvInvalid or s > lo or (s == lo and gid < loid):
                lo, loid = s, gid
            h1, g1, h2, g2 = iv_upd_top(s, gid, h1, g1, h2, g2)
        for lid in cand:
            b = float(bias[lid])
            s = float(lg[lid]) + b
            gid = starts[c] + int(lid)
            if loid == kIvInvalid or s > lo or (s == lo and gid < loid):
                lo, loid = s, gid
            h1, g1, h2, g2 = iv_upd_top(s, gid, h1, g1, h2, g2)
        T = float(lthr_cards[c]) + card_bmin
        cards_fast.append((lo, loid, h1, g1, h2, g2, T, card_bmin))

    fold_out = []
    for me in range(3):
        lo, loid, h1, g1, h2, g2, T, _ = cards_fast[me]
        for c in range(3):
            if c == me: continue
            alo, aloid, ah1, ag1, ah2, ag2, aT, _ = cards_fast[c]
            lo, loid, h1, g1, h2, g2, T = iv_merge(lo, loid, h1, g1, h2, g2, T, alo, aloid, ah1, ag1, ah2, ag2, aT)
        other = h2 if (g1 == loid) else h1
        passed = (loid != kIvInvalid) and (lo > T)
        mrg = (lo - other) if (loid != kIvInvalid and other > -math.inf and lo > other) else 0.0
        fold_out.append((loid, passed, other, mrg))
    assert fold_out[0] == fold_out[1] == fold_out[2], f"Rank disagree fast: {fold_out}"
    chosen, passed, thr_v, mrg = fold_out[0]
    if passed:
        return chosen, mrg, 0, 0

    cards_fb = []
    tot_surv = 0
    for c in range(3):
        lg, bias = lg_cards[c], bias_cards[c]
        lo, loid, h1, g1, h2, g2, _, bmin_v = cards_fast[c]
        if not use_seed:
            lo, loid = -math.inf, kIvInvalid
            h1, g1, h2, g2 = -math.inf, kIvInvalid, -math.inf, kIvInvalid
        mask = (lg + bmin_v) >= (thr_v - 1e-4)
        idxs = np.nonzero(mask)[0]
        tot_surv += len(idxs)
        for rr in idxs:
            s = float(lg[rr]) + float(bias[rr])
            gid = starts[c] + int(rr)
            if loid == kIvInvalid or s > lo or (s == lo and gid < loid):
                lo, loid = s, gid
            h1, g1, h2, g2 = iv_upd_top(s, gid, h1, g1, h2, g2)
        cards_fb.append((lo, loid, h1, g1, h2, g2))

    fb_out = []
    for me in range(3):
        lo, loid, h1, g1, h2, g2 = cards_fb[me]
        T = -math.inf
        for c in range(3):
            if c == me: continue
            alo, aloid, ah1, ag1, ah2, ag2 = cards_fb[c]
            lo, loid, h1, g1, h2, g2, T = iv_merge(lo, loid, h1, g1, h2, g2, T, alo, aloid, ah1, ag1, ah2, ag2, -math.inf)
        other = h2 if (g1 == loid) else h1
        mrg = (lo - other) if (loid != kIvInvalid and other > -math.inf and lo > other) else 0.0
        fb_out.append((loid, mrg))
    assert fb_out[0] == fb_out[1] == fb_out[2], f"Rank disagree fb: {fb_out}"
    return fb_out[0][0], fb_out[0][1], 1, tot_surv

def brute_tp3(lg_cards, bias_cards, starts):
    best_s, best_g = -math.inf, kIvInvalid
    s2 = -math.inf
    for c in range(3):
        sc = lg_cards[c] + bias_cards[c]
        order = np.argsort(-sc, kind='mergesort')[:4]
        for idx in order:
            s = float(sc[idx]); g = starts[c] + int(idx)
            if best_g == kIvInvalid or s > best_s or (s == best_s and g < best_g):
                s2 = best_s; best_s = s; best_g = g
            elif s > s2:
                s2 = s
    return best_g, max(0.0, best_s - s2)

def main():
    rng = np.random.default_rng(12345)
    starts = [0, 2000, 4000]
    N = 2000
    ok = 0; fb_cases = 0; seed_fb = 0; neg_caught = 0
    for trial in range(200):
        lg_c = [rng.normal(0.0, 2.5, N).astype(np.float32) for _ in range(3)]
        bias_c = [rng.normal(0.0, 1.8, N).astype(np.float32) for _ in range(3)]
        if trial < 40:
            # Winner in bias_table with very negative lg and huge bias; another card forces T > winner
            c = trial % 3
            lg_c[c][17] = -8.0; bias_c[c][17] = 20.0  # score = 12.0, lg+bmin < 0
            oc = (c + 1) % 3
            lg_c[oc][:260] = 7.0; bias_c[oc][:260] = 1.0  # lthr = 7.0
            bias_c[oc][300:560] = 6.5; lg_c[oc][300:560] = 0.0  # bmin = 6.5 -> T = 13.5 > 12.0!
        elif trial < 80:
            # BOTH #1 and #2 in bias_table on same card with low lg, high bias + forced fallback
            c = trial % 3
            lg_c[c][17] = -9.0; bias_c[c][17] = 22.0  # score = 13.0
            lg_c[c][23] = -9.5; bias_c[c][23] = 22.0  # score = 12.5
            oc = (c + 1) % 3
            lg_c[oc][:260] = 7.5; bias_c[oc][:260] = 1.0
            bias_c[oc][300:560] = 6.5; lg_c[oc][300:560] = 0.0  # T = 14.0 > 13.0!
        elif trial < 120:
            # Exact tie across cards 0 and 2 (card 0 must win!)
            lg_c[0][42] = 10.0; bias_c[0][42] = 5.0
            lg_c[2][99] = 10.0; bias_c[2][99] = 5.0
        elif trial < 160:
            # Winner outside bias_table and outside cand (forces fallback)
            c = trial % 3
            lg_c[c][500] = 4.9; bias_c[c][500] = 4.9  # score = 9.8
            lg_c[c][:256] = 5.0; bias_c[c][:256] = 2.0  # lthr = 5.0
            bias_c[c][600:856] = 5.0; lg_c[c][600:856] = 0.0  # bmin = 5.0 -> T = 10.0 > 9.8!

        btab_c = [np.argsort(-bias_c[c])[:256] for c in range(3)]
        lthr_c = [float(np.sort(lg_c[c])[-256]) for c in range(3)]
        cand_c = [np.nonzero(lg_c[c] >= lthr_c[c])[0] for c in range(3)]

        g_ref, m_ref = brute_tp3(lg_c, bias_c, starts)
        g_got, m_got, fb, surv = run_tp3_prune(lg_c, bias_c, btab_c, cand_c, lthr_c, starts, use_seed=True)
        assert g_got == g_ref, f"trial {trial}: id mismatch {g_got} != {g_ref}"
        if fb:
            fb_cases += 1
            assert abs(m_got - m_ref) < 1e-4, f"trial {trial}: fb margin mismatch {m_got} != {m_ref}"
            if trial < 80:
                seed_fb += 1
                g_bad, m_bad, _, _ = run_tp3_prune(lg_c, bias_c, btab_c, cand_c, lthr_c, starts, use_seed=False)
                if g_bad != g_ref or abs(m_bad - m_ref) > 1e-2:
                    neg_caught += 1
        ok += 1

    assert seed_fb >= 70 and neg_caught == seed_fb, f"Expected 100% negative control catches, got {neg_caught}/{seed_fb}"
    print(f"TP=3 CPU UNIT TEST PASS: {ok}/200 exact id1, {fb_cases} fallback cases all exact margin (<1e-4), negative-control caught {neg_caught}/{seed_fb} unseeded cases (100%)")

if __name__ == '__main__':
    main()
