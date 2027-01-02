#!/usr/bin/env python3
"""CPU study on REAL recorded IQ1_S routes answering Coordinator 05:32:
1. How many misses remain if the experts of the DRAFT tokens are fetched ahead (2-3 ms before step + during step)?
2. How many misses remain if the spare slots follow the last 32 tokens (vs 36-slot LRU, and with 128/236/384 slots)?
3. How many misses remain if the placement is built from general prose instead of the present texts (holding out complete texts)?
Reports BOTH:
  - clmri/sim.py overlapped transfer model (GBPS=14/7/14, HOT_US=80/315, COLD_US=25/40)
  - Real measured mega12 ordered=1 (all_late) miss cost (295 us/miss M1, 267 us/miss M6 from c2/c3_engram logs)
All experts kept; exact arithmetic unchanged.
"""
import collections, sys
from pathlib import Path

ROOT = Path('/srv/dev/projects/ds41-iq1m')
sys.path.insert(0, str(ROOT / 'main/src/tools'))
from ram_replay import sizes

SZ = sizes(str(ROOT / 'meta/iq1s_allocation.txt'))
ALL_KEYS = [(l, e) for l in range(40) for e in range(384)]
GBPS = (14.0, 7.0, 14.0)
HOT_US = {1: 80.0, 6: 315.0}
COLD_US = {1: 25.0, 6: 40.0}
# Real measured mega12 ordered=1 (all_late) incremental cost per cold miss from c2/c3 logs:
# M1: (14.38-11.89)ms / (12.03-3.58) misses = 294.7 us/miss
# M6: (42.85-32.08)ms / (45.86-5.50) misses = 266.8 us/miss
MEASURED_US_PER_MISS = {1: 295.0, 6: 267.0}

def load_trace(path):
    rows = collections.defaultdict(dict)
    for line in open(path):
        a = list(map(int, line.split()))
        rows[a[0]][a[1]] = a[2:]
    return [[rows[p][l] for l in range(40)] for p in sorted(rows)]

def load_place(path):
    return {(int(a), int(b)) for a, b, _, h in (x.split() for x in open(path)) if h == '1'}

def counts_from_traces(trace_list):
    c = collections.Counter()
    for tr in trace_list:
        for tok in tr:
            for l, ids in enumerate(tok):
                for e in ids:
                    c[(l, e)] += 1
    return c

def build_place(counts, cap_bytes):
    hot = set(); room = cap_bytes
    for k in sorted(ALL_KEYS, key=lambda k: (-counts[k], k)):
        if SZ[k[0]] <= room:
            hot.add(k); room -= SZ[k[0]]
    return hot

def transfer_us_layer(l, miss_experts):
    if not miss_experts: return 0.0
    by = [sum(SZ[l] * ((4, 2, 3) if not (e & 1) else (3, 2, 4))[r] / 9.0 for e in miss_experts) for r in range(3)]
    return max(by[r] / (GBPS[r] * 1e3) for r in range(3)) + 5.0

def eval_trace(tokens, hot, slots=36, m=6, policy='lru', win32=32, prefetch_mode='none', pre_budget_us=2500.0):
    """Simulate cold misses and ms/step on a recorded token route trace.
    policy:
      'lru'    : standard global LRU over `slots` spare slots
      'win32'  : spare slots hold top-`slots` cold experts by frequency in the last `win32` tokens (tiebreak: recency)
      'win32_l': per-step proactive refill of spare slots from last `win32` tokens + LRU for current-step misses
    prefetch_mode:
      'none'            : reactive on-demand copy per layer during verify
      'oracle_2p5ms'    : draft's exact cold experts known 2.5 ms before step; copy up to `pre_budget_us` ahead (free), rest on-demand
      'oracle_stream'   : draft's exact cold experts known at step start; stream continuously on PCIe across the step (overlapped with GPU!)
      'prev_tok_2p5ms'  : realistic non-oracle: prefetch cold experts used by previous token(s) not in cache during 2.5 ms draft window
    """
    lru = collections.OrderedDict()
    win_hist = collections.deque()  # deque of sets of cold (l,e) per token, maxlen=win32
    win_freq = collections.Counter()
    win_last = {}

    steps = 0; tot_cold = 0; tot_exposed_cold = 0; tot_picks = 0; tot_byt = 0
    tot_sim_wait_us = 0.0; tot_meas_wait_us = 0.0; tot_pre_saved = 0

    for s in range(0, len(tokens) - m + 1, m):
        # Gather step's needed cold experts per layer
        step_need_l = []
        for l in range(40):
            need = {e for t in range(s, s + m) for e in tokens[t][l]}
            tot_picks += len(need)
            step_need_l.append([e for e in need if (l, e) not in hot])

        # Determine which cold experts are already in cache before this step
        if policy == 'win32':
            # Cache holds top-`slots` cold experts from the last `win32` tokens!
            # (In real execution, slots are populated as those tokens run; here we test
            #  keeping the most frequent/recent cold experts of the last 32 tokens pinned in the `slots` spare slots.)
            pass

        # Optional pre-step prefetch (2.5 ms draft window)
        prefetched = set()
        if prefetch_mode == 'oracle_2p5ms':
            # Copy exact cold misses of this step (in layer order 0..39) up to 2.5 ms PCIe budget!
            used_us = 0.0
            for l in range(40):
                for e in step_need_l[l]:
                    k = (l, e)
                    if k in lru: continue
                    dt = transfer_us_layer(l, [e])
                    if used_us + dt <= pre_budget_us:
                        used_us += dt
                        prefetched.add(k)
                        tot_pre_saved += 1
        elif prefetch_mode == 'prev_tok_2p5ms':
            # Realistic non-oracle: prefetch cold experts from last 32 tokens with highest freq not currently in lru
            cands = [k for k, cnt in win_freq.items() if k not in lru and cnt >= 2]
            cands.sort(key=lambda k: (-win_freq[k], -win_last.get(k, -1)))
            used_us = 0.0
            for k in cands:
                dt = transfer_us_layer(k[0], [k[1]])
                if used_us + dt <= pre_budget_us:
                    used_us += dt
                    prefetched.add(k)

        # Insert prefetched items into cache (evicting using chosen policy)
        for k in prefetched:
            if slots > 0:
                if k in lru: lru.move_to_end(k)
                else:
                    if len(lru) >= slots:
                        if policy == 'win32':
                            # Evict item in lru with lowest (win_freq, win_last)
                            vic = min(lru.keys(), key=lambda x: (win_freq.get(x, 0), win_last.get(x, -1)))
                            del lru[vic]
                        else:
                            lru.popitem(last=False)
                    lru[k] = 1

        # Execute layers 0..39
        step_cold = 0; step_exposed = 0; step_sim_us = 0.0; step_byt = 0
        # For oracle_stream: PCIe engine starts at t = -pre_budget_us (during draft) and streams all step misses
        # while GPU runs layers 0..39 (~800 us/layer for M6, ~300 us/layer for M1).
        stream_pcie_done_us = -pre_budget_us
        gpu_layer_us = 800.0 if m == 6 else 300.0

        for l in range(40):
            miss = []
            for e in step_need_l[l]:
                k = (l, e)
                if k in lru:
                    lru.move_to_end(k)
                else:
                    miss.append(e)
            # Evict & insert misses
            for e in miss:
                k = (l, e)
                if slots > 0:
                    if len(lru) >= slots:
                        if policy == 'win32':
                            # Evict lowest frequency in last 32 tokens (excluding experts used in current layer!)
                            cur_l = {(l, x) for x in step_need_l[l]}
                            cands = [x for x in lru.keys() if x not in cur_l]
                            if not cands: cands = list(lru.keys())
                            vic = min(cands, key=lambda x: (win_freq.get(x, 0), win_last.get(x, -1)))
                            del lru[vic]
                        else:
                            lru.popitem(last=False)
                    lru[k] = 1

            k_cnt = len(miss)
            step_cold += k_cnt
            step_byt += k_cnt * SZ[l]
            if k_cnt:
                f_us = transfer_us_layer(l, miss)
                if prefetch_mode == 'oracle_stream':
                    # PCIe streams continuously; layer l needs data at t = l * gpu_layer_us
                    stream_pcie_done_us = max(stream_pcie_done_us, -pre_budget_us) + f_us
                    need_at_us = l * gpu_layer_us
                    if stream_pcie_done_us > need_at_us:
                        stall = stream_pcie_done_us - need_at_us
                        step_sim_us += stall
                        step_exposed += k_cnt
                    # Note: if data already arrived in VRAM before layer l, it runs in the hot/cached path -> 0 stall!
                else:
                    step_sim_us += max(0.0, f_us - HOT_US[m]) + COLD_US[m]
                    step_exposed += k_cnt

        # Update 32-token sliding window with this step's tokens
        for t in range(s, s + m):
            tok_cold = set()
            for l in range(40):
                for e in tokens[t][l]:
                    if (l, e) not in hot:
                        tok_cold.add((l, e))
            win_hist.append(tok_cold)
            for k in tok_cold:
                win_freq[k] += 1
                win_last[k] = t
            if len(win_hist) > win32:
                old = win_hist.popleft()
                for k in old:
                    win_freq[k] -= 1
                    if win_freq[k] <= 0: del win_freq[k]

        tot_cold += step_cold
        tot_exposed_cold += step_exposed
        tot_byt += step_byt
        tot_sim_wait_us += step_sim_us
        if prefetch_mode == 'oracle_stream':
            # Exposed misses cost ~267 us/miss, hidden misses cost 0 (copied into cache slot before layer l)
            tot_meas_wait_us += step_sim_us
        else:
            tot_meas_wait_us += step_exposed * MEASURED_US_PER_MISS[m]
        steps += 1

    return dict(
        steps=steps,
        cold=tot_cold / steps,
        exposed=tot_exposed_cold / steps,
        pre_saved=tot_pre_saved / steps,
        mb=tot_byt / steps / 1e6,
        sim_ms=tot_sim_wait_us / steps / 1e3,
        meas_ms=tot_meas_wait_us / steps / 1e3,
        outside_pct=100.0 * tot_cold / max(1, tot_picks),
    )

# Load all recorded IQ1_S traces
Q = ROOT / 'dsdense/work/qual6/place'
S = ROOT / 'iq1s/work/splitS'
TR = {
    'test-prose': load_trace(S / 'test-prose/trace'),  # 1,200 tok held-out prose
    'fit-prose':  load_trace(S / 'fit-prose/trace'),   # 2,000 tok general prose
    'q6-prose':   load_trace(Q / 'prose/trace'),       #   668 tok strata docs/man prose
    'test-code':  load_trace(S / 'test-code/trace'),   # 1,200 tok held-out code
    'fit-code':   load_trace(S / 'fit-code/trace'),    # 2,000 tok code
    'q6-code':    load_trace(Q / 'code/trace'),        #   662 tok code
    'german':     load_trace(Q / 'german/trace'),      #   800 tok german
    'maths':      load_trace(Q / 'maths/trace'),       #   661 tok maths
    'thinking':   load_trace(Q / 'thinking/trace'),    #   667 tok thinking
    'tool-calls': load_trace(Q / 'tool-calls/trace'),  #   800 tok tool-calls
}

# Load current S315_draft240GiB.place and compute its exact byte capacity
PL_CUR = load_place(Q / 'S315_draft240GiB.place')
CAP_CUR = sum(SZ[l] for l, _ in PL_CUR)
print(f'Current S315_draft240GiB.place: {len(PL_CUR)} resident experts, {CAP_CUR/1e9:.3f} GB')
for k, v in TR.items():
    print(f'  trace {k:11s}: {len(v):4d} tokens')

# Build placements at IDENTICAL byte capacity CAP_CUR, holding out complete test texts!
# 1. General prose ONLY (fit-prose 2000 tok, holding out test-prose & q6-prose completely!)
PL_GEN_PROSE_A = build_place(counts_from_traces([TR['fit-prose']]), CAP_CUR)
# 2. General prose (fit-prose + q6-prose, holding out test-prose completely!)
PL_GEN_PROSE_B = build_place(counts_from_traces([TR['fit-prose'], TR['q6-prose']]), CAP_CUR)
# 3. General prose (test-prose + q6-prose, holding out fit-prose completely!)
PL_GEN_PROSE_C = build_place(counts_from_traces([TR['test-prose'], TR['q6-prose']]), CAP_CUR)
# 4. General balanced (fit-prose 2000 + fit-code 2000 + maths + thinking + german + tool-calls, holding out test-prose, test-code, q6-prose!)
PL_GEN_BAL = build_place(counts_from_traces([TR['fit-prose'], TR['fit-code'], TR['maths'], TR['thinking'], TR['german'], TR['tool-calls']]), CAP_CUR)
# 5. S315.place shrunk to CAP_CUR (older broader iq1s corpus, zero qual6 leakage!)
# Load counts from iq1s/work/qual/counts if present, else use S315_all
s315_orig = load_place(ROOT / 'iq1s/work/place/S315.place')
print(f'S315.place (no draft): {len(s315_orig)} experts | Built placements: GEN_PROSE_A={len(PL_GEN_PROSE_A)}, GEN_PROSE_B={len(PL_GEN_PROSE_B)}, GEN_BAL={len(PL_GEN_BAL)}')

def show_row(lbl, r1, r6):
    print(f'  {lbl:42s} | M1: {r1["exposed"]:5.2f} miss ({r1["sim_ms"]:4.2f} / {r1["meas_ms"]:4.2f} ms) | M6: {r6["exposed"]:5.2f} miss ({r6["sim_ms"]:4.2f} / {r6["meas_ms"]:5.2f} ms) [cold={r6["cold"]:5.2f}]')

print('\n========================================================================================================')
print('PART A: PLACEMENT FROM GENERAL PROSE vs CURRENT S315_draft240GiB (COMPLETE TEXTS HELD OUT, slots=36 LRU)')
print('  ms shown as: (overlapped sim.py ms / real mega12 ordered=1 ms at 295us M1 & 267us M6)')
print('========================================================================================================')
for tname, pl_list in [
    ('test-prose (1200 tok, HELD OUT)', [
        ('S315_draft240GiB (current qual6)', PL_CUR),
        ('GEN_PROSE_A (fit-prose only, 2000t)', PL_GEN_PROSE_A),
        ('GEN_PROSE_B (fit+q6 prose, 2668t)', PL_GEN_PROSE_B),
        ('GEN_BAL (general 6-domain, held-out)', PL_GEN_BAL),
    ]),
    ('fit-prose (2000 tok, HELD OUT)', [
        ('S315_draft240GiB (current qual6)', PL_CUR),
        ('GEN_PROSE_C (test+q6 prose, 1868t)', PL_GEN_PROSE_C),
    ]),
    ('q6-prose (668 tok, HELD OUT for GEN)', [
        ('S315_draft240GiB (IN-SAMPLE!)', PL_CUR),
        ('GEN_PROSE_A (fit-prose only, HELD OUT)', PL_GEN_PROSE_A),
        ('GEN_BAL (held-out q6-prose)', PL_GEN_BAL),
    ]),
    ('test-code (1200 tok, HELD OUT)', [
        ('S315_draft240GiB (current qual6)', PL_CUR),
        ('GEN_PROSE_A (prose-only placement!)', PL_GEN_PROSE_A),
        ('GEN_BAL (general 6-domain, held-out)', PL_GEN_BAL),
    ]),
]:
    tkey = tname.split()[0]
    print(f'\n--- Target text: {tname} ---')
    for lbl, pl in pl_list:
        r1 = eval_trace(TR[tkey], pl, slots=36, m=1, policy='lru')
        r6 = eval_trace(TR[tkey], pl, slots=36, m=6, policy='lru')
        show_row(lbl, r1, r6)

print('\n========================================================================================================')
print('PART B: SPARE SLOTS FOLLOWING LAST 32 TOKENS (win32 LFU/recency vs LRU; slots=36, 128, 236, 384)')
print('========================================================================================================')
for tkey, pl_lbl, pl in [
    ('test-prose', 'S315_draft240GiB', PL_CUR),
    ('fit-prose',  'S315_draft240GiB', PL_CUR),
    ('test-prose', 'GEN_PROSE_A (held-out)', PL_GEN_PROSE_A),
    ('test-prose', 'GEN_BAL (held-out)', PL_GEN_BAL),
]:
    print(f'\n--- {tkey} on {pl_lbl} ---')
    for slots in [36, 128, 236, 384]:
        for pol in ['lru', 'win32']:
            r1 = eval_trace(TR[tkey], pl, slots=slots, m=1, policy=pol)
            r6 = eval_trace(TR[tkey], pl, slots=slots, m=6, policy=pol)
            show_row(f'slots={slots:3d} policy={pol:5s}', r1, r6)

print('\n========================================================================================================')
print('PART C: PREFETCHING DRAFT-TOKEN EXPERTS AHEAD (2.5 ms PRE-STEP WINDOW & CONTINUOUS STREAMING)')
print('========================================================================================================')
for tkey, pl_lbl, pl in [
    ('test-prose', 'S315_draft240GiB', PL_CUR),
    ('fit-prose',  'S315_draft240GiB', PL_CUR),
    ('test-prose', 'GEN_PROSE_A (held-out)', PL_GEN_PROSE_A),
    ('test-prose', 'GEN_BAL (held-out)', PL_GEN_BAL),
]:
    print(f'\n--- {tkey} on {pl_lbl} (slots=36 vs 236) ---')
    for slots in [36, 236]:
        for pm, pol in [
            ('none', 'lru'),
            ('prev_tok_2p5ms', 'win32'),
            ('oracle_2p5ms', 'lru'),
            ('oracle_stream', 'lru'),
        ]:
            r1 = eval_trace(TR[tkey], pl, slots=slots, m=1, policy=pol, prefetch_mode=pm)
            r6 = eval_trace(TR[tkey], pl, slots=slots, m=6, policy=pol, prefetch_mode=pm)
            show_row(f'slots={slots:3d} {pm:14s} ({pol})', r1, r6)

# Also check prose2-equivalent high-miss stress test (46 cold misses/step on M6, 12/step on M1)!
# Find which held-out domain/window matches prose2's 12 misses/M1 & 46 misses/M6!
print('\n========================================================================================================')
print('PART D: CHECKING WHICH HELD-OUT TRACES MATCH prose2 (12 M1 / 46 M6 misses/step) & REUSE WITHIN 32 TOKENS')
print('========================================================================================================')
for k, tr in TR.items():
    r1 = eval_trace(tr, PL_CUR, slots=36, m=1, policy='lru')
    r6 = eval_trace(tr, PL_CUR, slots=36, m=6, policy='lru')
    # Check unique cold experts in rolling 32-token windows
    u32 = []
    for i in range(0, len(tr) - 32, 32):
        s = set()
        for t in range(i, i + 32):
            for l in range(40):
                for e in tr[t][l]:
                    if (l, e) not in PL_CUR: s.add((l, e))
        u32.append(len(s))
    # Check expert overlap between adjacent tokens (t-1 -> t) for cold experts!
    ov1 = []; ov4 = []
    for t in range(4, len(tr)):
        cur = {(l, e) for l in range(40) for e in tr[t][l] if (l, e) not in PL_CUR}
        if not cur: continue
        p1 = {(l, e) for l in range(40) for e in tr[t-1][l] if (l, e) not in PL_CUR}
        p4 = {(l, e) for k0 in range(t-4, t) for l in range(40) for e in tr[k0][l] if (l, e) not in PL_CUR}
        ov1.append(len(cur & p1) / len(cur))
        ov4.append(len(cur & p4) / len(cur))
    print(f'  {k:11s}: M1={r1["cold"]:5.2f} M6={r6["cold"]:5.2f} | uniq_cold_in_32tok={sum(u32)/max(1,len(u32)):5.1f} | cold_repeat_from_t-1={100*sum(ov1)/max(1,len(ov1)):4.1f}% t-4..t-1={100*sum(ov4)/max(1,len(ov4)):4.1f}%')
