#!/usr/bin/env python3
"""Comprehensive CPU study answering Coordinator 09:40 on missing experts on prose:
1. How many cold misses of a 6-row step belong ONLY to draft tokens that get rejected later?
2. How many cold misses are predictable from layer l-1, previous tokens, or draft token ID?
3. Exact per-expert PCIe fetch cost (12.98 / 6.85 / 12.98 GB/s) & all_late stall cost
   vs overlapped ordered execution vs CPU RAM expert compute (plugged with real bench numbers).
All numbers come from real recorded IQ1_S routes, real token IDs, and real acceptance histograms.
"""
import collections, math, re, struct, sys
from pathlib import Path

ROOT = Path('/srv/dev/projects/ds41-iq1m')
sys.path.insert(0, str(ROOT / 'main/src/tools'))
from ram_replay import sizes

# Exact per-layer expert byte sizes and quant types from meta/iq1s_allocation.txt
ALLOC_PATH = ROOT / 'meta/iq1s_allocation.txt'
SZ = sizes(str(ALLOC_PATH))
LAYER_TYPES = {}
for line in open(ALLOC_PATH):
    m = re.match(r'blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight: (\S+)', line)
    if m:
        LAYER_TYPES.setdefault(int(m[1]), {})[m[2]] = m[3]

# Exact PCIe rates from Coordinator 09:40 / COMMON.md Budget:
# rank 0 = 12.98 GB/s (x16), rank 1 = 6.85 GB/s (x8), rank 2 = 12.98 GB/s (x16)
PCIE_GBPS = (12.98, 6.85, 12.98)

def load_trace(path):
    rows = collections.defaultdict(dict)
    for line in open(path):
        a = list(map(int, line.split()))
        rows[a[0]][a[1]] = tuple(a[2:])
    return [[rows[p][l] for l in range(40)] for p in sorted(rows)]

def load_in_ids(path):
    b = Path(path).read_bytes()
    magic, n = struct.unpack('<II', b[:8])
    assert magic == 0x31415456, f'bad magic in {path}'
    return list(struct.unpack(f'<{n}i', b[8:8 + 4 * n]))

def load_place(path):
    return {(int(a), int(b)) for a, b, _, h in (x.split() for x in open(path)) if h == '1'}

def pcie_us_expert(l, e):
    """PCIe transfer time in us for ONE expert (l, e) across ranks 0,1,2 with 4:2:3 / 3:2:4 split."""
    split = (3, 2, 4) if (e & 1) else (4, 2, 3)
    # SZ[l] in bytes; GB/s = 1e9 B/s => bytes / (GB/s * 1e3) = us
    return max(SZ[l] * split[r] / 9.0 / (PCIE_GBPS[r] * 1e3) for r in range(3))

def pcie_us_layer(l, exps):
    if not exps:
        return 0.0
    by = [0.0, 0.0, 0.0]
    for e in exps:
        split = (3, 2, 4) if (e & 1) else (4, 2, 3)
        for r in range(3):
            by[r] += SZ[l] * split[r] / 9.0
    return max(by[r] / (PCIE_GBPS[r] * 1e3) for r in range(3))

# Load traces + matching token IDs
Q = ROOT / 'dsdense/work/qual6'
S = ROOT / 'iq1s/work/splitS'
IN26 = ROOT / 'main/work/t26/in26'

TR = {
    'test-prose': load_trace(S / 'test-prose/trace'),
    'fit-prose':  load_trace(S / 'fit-prose/trace'),
    'q6-prose':   load_trace(Q / 'place/prose/trace'),
    'test-code':  load_trace(S / 'test-code/trace'),
    'fit-code':   load_trace(S / 'fit-code/trace'),
    'q6-code':    load_trace(Q / 'place/code/trace'),
    'german':     load_trace(Q / 'place/german/trace'),
    'maths':      load_trace(Q / 'place/maths/trace'),
    'thinking':   load_trace(Q / 'place/thinking/trace'),
    'tool-calls': load_trace(Q / 'place/tool-calls/trace'),
}
# Also load noram q-ref1-chat
noram_rows = collections.defaultdict(dict)
for line in open(ROOT / 'noram/work/out/q-ref1/all.trace'):
    a = list(map(int, line.split()))
    noram_rows[a[0]][a[1]] = tuple(a[2:])
noram_seg = {}
for line in open(ROOT / 'noram/work/out/q-ref1/segments'):
    k, st, ln = line.split()
    noram_seg[k] = (int(st), int(ln))
for sk, name in [('full@ref-code', 'ref-code')]:
    if sk in noram_seg:
        st, ln = noram_seg[sk]
        TR[name] = [[noram_rows[st + i][l] for l in range(40)] for i in range(ln)]
# q-ref1-chat is the tail after giga@ref-code (3039..3367)
if max(noram_rows) > 3039:
    TR['q-ref1-chat'] = [[noram_rows[p][l] for l in range(40)] for p in range(3039, max(noram_rows) + 1) if p in noram_rows and len(noram_rows[p]) == 40]

IDS = {
    'test-prose': load_in_ids(IN26 / 'test-prose.in')[:len(TR['test-prose'])],
    'fit-prose':  load_in_ids(IN26 / 'fit-prose.in')[:len(TR['fit-prose'])],
    'test-code':  load_in_ids(IN26 / 'test-code.in')[:len(TR['test-code'])],
    'fit-code':   load_in_ids(IN26 / 'fit-code.in')[:len(TR['fit-code'])],
    'q6-prose':   load_in_ids(Q / 'in/prose.in')[:len(TR['q6-prose'])],
    'q6-code':    load_in_ids(Q / 'in/code.in')[:len(TR['q6-code'])],
    'german':     load_in_ids(Q / 'in/german.in')[:len(TR['german'])],
    'maths':      load_in_ids(Q / 'in/maths.in')[:len(TR['maths'])],
    'thinking':   load_in_ids(Q / 'in/thinking.in')[:len(TR['thinking'])],
    'tool-calls': load_in_ids(Q / 'in/tool-calls.in')[:len(TR['tool-calls'])],
}

PL_S315 = load_place(Q / 'place/S315_draft240GiB.place')
PL_BAL  = load_place(ROOT / 'accept/work/S315_draft240GiB_bal_w05.place')

# Real measured kept=(1..6) distributions from real-silicon logs (c2/c3_engram_m12) and all16 CPU captures:
# kept[k-1] = count of M6 steps that emitted k tokens (so rows 0..k-1 are NEEDED, rows k..5 are REJECTED)
KEPT_DISTS = {
    'prose2_live (1.70 tok/st)':     [28, 19,  8,  0,  1,  0],  # c3_engram_p2c1_m12 D5
    'prose1_live (2.46 tok/st)':     [12, 11,  8,  5,  1,  2],  # c2_v3_engram_m12 D5
    'prose_p512_live (2.79 tok/st)': [ 7, 10,  7,  6,  1,  3],  # c2_v3_engram_m12 D5
    'code1_live (3.80 tok/st)':      [ 2,  4,  5,  5,  4,  5],  # representative code D5
}

print('=====================================================================================================')
print('PART 1: REJECTED-DRAFT COLD MISSES IN 6-ROW STEPS (M=6, real routes, LRU cache)')
print('  Incremental new cold misses by row r=0..5 (r=0 anchor, r=1..5 drafts), multiplicity, & wasted share')
print('=====================================================================================================')

for pl_name, hot in [('S315_draft240GiB', PL_S315), ('BAL_w05', PL_BAL)]:
    for slots in (36, 236):
        print(f'\n--- Placement={pl_name}, LRU slots={slots} ---')
        for tname in ('test-prose', 'fit-prose', 'q-ref1-chat', 'test-code'):
            tr = TR[tname]
            lru = collections.OrderedDict()
            steps = 0
            # incremental new misses added by row r=0..5 (not resident, not in LRU, not already in rows 0..r-1)
            inc_row = [0] * 6
            # multiplicity of cold misses (how many of the 6 rows use that cold expert)
            mult_cnt = collections.Counter()
            layers_with_miss = 0
            tot_miss = 0
            tot_pcie_us = 0.0
            tot_all_late_stall_us = 0.0  # how much hot GPU compute (315 us/layer) is stalled by all_late!
            tot_overlap_exposed_us = 0.0 # if hot runs concurrently (315 us/layer hidden!)
            layer_miss_hist = [0] * 40
            for s in range(0, len(tr) - 6 + 1, 6):
                steps += 1
                for l in range(40):
                    seen_in_step = set()
                    miss_first_row = {}
                    miss_mult = collections.Counter()
                    hit_keys = []
                    miss_keys = []
                    for r in range(6):
                        for e in tr[s + r][l]:
                            k = (l, e)
                            if k in hot:
                                continue
                            if k in lru:
                                if k not in seen_in_step:
                                    hit_keys.append(k)
                                    seen_in_step.add(k)
                            else:
                                if k not in miss_first_row:
                                    miss_first_row[k] = r
                                    miss_keys.append(k)
                                miss_mult[k] += 1
                    # Update LRU (pin hits first, then insert misses)
                    for k in hit_keys:
                        lru.move_to_end(k)
                    for k in miss_keys:
                        if len(lru) >= slots:
                            lru.popitem(last=False)
                        lru[k] = 1
                        inc_row[miss_first_row[k]] += 1
                        mult_cnt[miss_mult[k]] += 1
                        layer_miss_hist[l] += 1
                    if miss_keys:
                        layers_with_miss += 1
                        tot_miss += len(miss_keys)
                        exps = [e for (_, e) in miss_keys]
                        p_us = pcie_us_layer(l, exps)
                        tot_pcie_us += p_us
                        # In ordered=1 (all_late), PCIe (p_us + 5us fence) runs BEFORE hot GPU (0 overlap!)
                        tot_all_late_stall_us += p_us + 5.0
                        # With hot/cold overlap (hot M6 GU+Down ~ 295 us/layer on mega12: 11.8ms / 40L = 295 us):
                        # Only max(0, p_us + 5 - 295) is exposed on PCIe, plus ~35 us cold-phase launch!
                        tot_overlap_exposed_us += max(0.0, p_us + 5.0 - 295.0) + 35.0
            # Expected wasted fraction under each kept distribution:
            # If step emits k tokens (kept=k, 1<=k<=6), rows 0..k-1 are NEEDED, rows k..5 are REJECTED.
            # Any miss whose first_row >= k is EXCLUSIVELY needed by rejected rows!
            avg_inc = [x / steps for x in inc_row]
            tot_m = sum(avg_inc)
            s1_pct = 100.0 * mult_cnt[1] / max(1, tot_miss)
            s2_pct = 100.0 * mult_cnt[2] / max(1, tot_miss)
            s3p_pct = 100.0 * sum(v for k, v in mult_cnt.items() if k >= 3) / max(1, tot_miss)
            print(f'  {tname:11s}: {tot_m:5.2f} miss/M6 | layers_w_miss={layers_with_miss/steps:4.1f}/40 | '
                  f'by_first_row=[{", ".join(f"{x:.2f}" for x in avg_inc)}] | '
                  f'mult: 1row={s1_pct:4.1f}% 2row={s2_pct:4.1f}% 3+={s3p_pct:4.1f}%')
            w_strs = []
            for dname, hist in KEPT_DISTS.items():
                sh = sum(hist)
                wasted = 0.0
                for k in range(1, 7):
                    p_k = hist[k - 1] / sh
                    wasted += p_k * sum(avg_inc[k:])
                w_strs.append(f'{dname.split("_")[0]}={100.0*wasted/max(1e-9,tot_m):4.1f}%({wasted:.2f})')
            print(f'               rejected-only share: {" | ".join(w_strs)}')
            print(f'               PCIe raw={tot_pcie_us/steps/1e3:5.2f}ms | all_late={tot_all_late_stall_us/steps/1e3:5.2f}ms | '
                  f'overlapped_GPU={tot_overlap_exposed_us/steps/1e3:5.2f}ms (saved {(tot_all_late_stall_us-tot_overlap_exposed_us)/steps/1e3:+.2f}ms)')

print('\n=====================================================================================================')
print('PART 2: PREDICTABILITY OF COLD MISSES FROM LAYER l-1, PREV TOKENS, AND DRAFT TOKEN ID (STRICT HELD-OUT)')
print('  Train on: fit-prose, fit-code, q6-prose, q6-code, german, maths, thinking, tool-calls (7,591 tokens)')
print('  Test strictly HELD-OUT on: test-prose (1,200 tok) and test-code (1,200 tok)')
print('=====================================================================================================')

TRAIN_NAMES = ['fit-prose', 'fit-code', 'q6-prose', 'q6-code', 'german', 'maths', 'thinking', 'tool-calls']

# Build conditional tables from TRAIN_NAMES ONLY:
# 1. Layer-before transition: P(e_l | e_{l-1}) for l=1..39
trans_l = [collections.defaultdict(collections.Counter) for _ in range(40)]
prior_l = [collections.Counter() for _ in range(40)]
# 2. Token-ID -> expert per layer: P(e_l | tok_id)
tok_l = [collections.defaultdict(collections.Counter) for _ in range(40)]
# 3. Same-layer prev-token transition: P(e_l(t) | e_l(t-1))
prev_tok_l = [collections.defaultdict(collections.Counter) for _ in range(40)]

for tn in TRAIN_NAMES:
    tr = TR[tn]
    ids = IDS[tn]
    for t, tok in enumerate(tr):
        tid = ids[t]
        for l in range(40):
            for e in tok[l]:
                prior_l[l][e] += 1
                tok_l[l][tid][e] += 1
                if l > 0:
                    for ep in tok[l - 1]:
                        trans_l[l][ep][e] += 1
                if t > 0:
                    for ep in tr[t - 1][l]:
                        prev_tok_l[l][ep][e] += 1

def eval_predictors(test_name, hot, slots=236, m=6):
    tr = TR[test_name]
    ids = IDS[test_name]
    # Precompute cold-only top-K tables for speed
    # For each layer l and prev-layer expert ep, keep top-8 cold experts (not in hot)
    trans_cold = [{} for _ in range(40)]
    for l in range(1, 40):
        for ep, cnt in trans_l[l].items():
            tot = sum(cnt.values())
            cands = [(c / tot, e) for e, c in cnt.items() if (l, e) not in hot and c >= 2]
            cands.sort(reverse=True)
            if cands:
                trans_cold[l][ep] = cands[:8]
    tok_cold = [{} for _ in range(40)]
    for l in range(40):
        for tid, cnt in tok_l[l].items():
            tot = sum(cnt.values())
            cands = [(c / tot, e) for e, c in cnt.items() if (l, e) not in hot and c >= 2]
            cands.sort(reverse=True)
            if cands:
                tok_cold[l][tid] = cands[:8]
    # Layer popularity prior (cold only)
    prior_cold = []
    for l in range(40):
        cands = [(c, e) for e, c in prior_l[l].items() if (l, e) not in hot]
        cands.sort(reverse=True)
        prior_cold.append([e for _, e in cands[:16]])

    # Run LRU to get the EXACT sequence of true cold misses per (step, layer)
    lru = collections.OrderedDict()
    prev_step_cold = [set() for _ in range(40)]
    # Metrics for each predictor & top-K budget per layer
    modes = ['l-1_top1', 'l-1_top2', 'l-1_top4', 'l-1_p>=0.15', 'l-1_p>=0.30',
             'tokID_top2', 'tokID_p>=0.20', 'tokID_L0_p>=0.20',
             'prevStep_sameL', 'prior_top2', 'combo_l1+tok_p>=0.20']
    stats = {md: dict(hits=0, guesses=0, miss_total=0, pcie_saved_us=0.0, pcie_wasted_us=0.0) for md in modes}
    steps = 0
    for s in range(0, len(tr) - m + 1, m):
        steps += 1
        cur_step_cold = [set() for _ in range(40)]
        for l in range(40):
            need = {e for r in range(m) for e in tr[s + r][l]}
            true_miss = {e for e in need if (l, e) not in hot and (l, e) not in lru}
            # Predictions BEFORE seeing layer l's router (using ONLY layer l-1, token IDs, or prev step):
            # 1. Layer l-1 score: sum over all tokens r in step and ep in tr[s+r][l-1] of P(e | ep)
            l1_scores = collections.Counter()
            if l > 0:
                for r in range(m):
                    for ep in tr[s + r][l - 1]:
                        for prob, e in trans_cold[l].get(ep, ()):
                            if (l, e) not in lru:
                                l1_scores[e] += prob
            # 2. Draft token ID score: known BEFORE step starts!
            tid_scores = collections.Counter()
            for r in range(m):
                tid = ids[s + r]
                for prob, e in tok_cold[l].get(tid, ()):
                    if (l, e) not in lru:
                        tid_scores[e] = max(tid_scores[e], prob)
            # Build guess sets per mode
            l1_ranked = [e for e, _ in l1_scores.most_common(8)]
            tid_ranked = [e for e, _ in tid_scores.most_common(8)]
            guesses = {
                'l-1_top1': l1_ranked[:1],
                'l-1_top2': l1_ranked[:2],
                'l-1_top4': l1_ranked[:4],
                'l-1_p>=0.15': [e for e, sc in l1_scores.items() if sc >= 0.15],
                'l-1_p>=0.30': [e for e, sc in l1_scores.items() if sc >= 0.30],
                'tokID_top2': tid_ranked[:2],
                'tokID_p>=0.20': [e for e, sc in tid_scores.items() if sc >= 0.20],
                'tokID_L0_p>=0.20': [e for e, sc in tid_scores.items() if sc >= 0.20] if l == 0 else [],
                'prevStep_sameL': [e for e in prev_step_cold[l] if (l, e) not in lru],
                'prior_top2': [e for e in prior_cold[l] if (l, e) not in lru][:2],
                'combo_l1+tok_p>=0.20': list({e for e, sc in l1_scores.items() if sc >= 0.20} |
                                             {e for e, sc in tid_scores.items() if sc >= 0.20}),
            }
            for md, gs in guesses.items():
                st = stats[md]
                st['miss_total'] += len(true_miss)
                st['guesses'] += len(gs)
                for e in gs:
                    cost = pcie_us_expert(l, e)
                    if e in true_miss:
                        st['hits'] += 1
                        st['pcie_saved_us'] += cost
                    else:
                        st['pcie_wasted_us'] += cost
            # Update LRU
            for e in need:
                k = (l, e)
                if k in hot: continue
                cur_step_cold[l].add(e)
                if k in lru: lru.move_to_end(k)
                else:
                    if len(lru) >= slots: lru.popitem(last=False)
                    lru[k] = 1
        prev_step_cold = cur_step_cold
    print(f'\n--- Held-out {test_name} (M={m}, slots={slots}, {steps} steps, mean true_miss={stats["l-1_top1"]["miss_total"]/steps:.2f}/step) ---')
    print(f'  {"predictor":22s} | {"guesses/st":>10s} | {"hits/st":>8s} | {"recall":>7s} | {"prec":>7s} | {"saved_ms":>8s} | {"waste_ms":>8s} | {"net_ms":>7s}')
    for md in modes:
        st = stats[md]
        g = st['guesses'] / steps
        h = st['hits'] / steps
        rec = 100.0 * st['hits'] / max(1, st['miss_total'])
        prec = 100.0 * st['hits'] / max(1, st['guesses'])
        sv = st['pcie_saved_us'] / steps / 1e3
        ws = st['pcie_wasted_us'] / steps / 1e3
        # Net assumes wasted PCIe traffic delays real misses on the same x8 PCIe link!
        print(f'  {md:22s} | {g:10.2f} | {h:8.2f} | {rec:6.1f}% | {prec:6.1f}% | {sv:8.2f} | {ws:8.2f} | {sv-ws:+7.2f}')

for tname in ('test-prose', 'test-code'):
    eval_predictors(tname, PL_S315, slots=236, m=6)
    eval_predictors(tname, PL_S315, slots=36, m=6)

print('\n=====================================================================================================')
print('PART 3: PER-EXPERT BYTE SIZES & PCIe COST (12.98 / 6.85 / 12.98 GB/s) BY QUANTIZATION TYPE')
print('=====================================================================================================')
by_type = collections.defaultdict(list)
for l in range(40):
    tkey = f'{LAYER_TYPES[l]["gate"]}/{LAYER_TYPES[l]["down"]}'
    by_type[tkey].append(l)

print(f'  {"GU / Down format":18s} | {"layers":>6s} | {"expert MB":>9s} | {"r0/r1/r2 MB (even)":>19s} | {"PCIe us":>8s} | {"20KB act us":>11s} | {"ratio":>6s}')
for tkey, ls in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
    l0 = ls[0]
    mb = SZ[l0] / 1e6
    r0, r1, r2 = SZ[l0] * 4 / 9 / 1e6, SZ[l0] * 2 / 9 / 1e6, SZ[l0] * 3 / 9 / 1e6
    pus = pcie_us_expert(l0, 0)
    # 1 token x[5120] f32 down + y[5120] f32 up = 20.48 KB each way = 40.96 KB @ 12.98 GB/s = 3.16 us
    act_us = 2 * 5120 * 4 / (12.98 * 1e3)
    print(f'  {tkey:18s} | {len(ls):6d} | {mb:9.3f} | {r0:5.2f}/{r1:5.2f}/{r2:5.2f} MB | {pus:8.1f} | {act_us:11.2f} | {SZ[l0]/(40960):5.0f}x')

# Weighted average over actual held-out prose cold misses (S315, slots=236)
tot_w = 0; sum_sz = 0.0; sum_pcie = 0.0
by_fmt_miss = collections.Counter()
for tname in ('test-prose', 'fit-prose'):
    for tok in TR[tname]:
        for l in range(40):
            tkey = f'{LAYER_TYPES[l]["gate"]}/{LAYER_TYPES[l]["down"]}'
            for e in tok[l]:
                if (l, e) not in PL_S315:
                    tot_w += 1
                    sum_sz += SZ[l]
                    sum_pcie += pcie_us_expert(l, e)
                    by_fmt_miss[tkey] += 1
print(f'\nActual prose cold-miss weighted average (S315): {sum_sz/tot_w/1e6:.3f} MB/expert, {sum_pcie/tot_w:.1f} us PCIe/expert')
for tkey, c in by_fmt_miss.most_common():
    print(f'  {tkey:18s}: {100.0*c/tot_w:5.1f}% of prose cold misses')
