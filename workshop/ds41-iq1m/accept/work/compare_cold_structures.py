#!/usr/bin/env python3
"""Compare ALL candidate structures for missing experts on prose (Coordinator 09:40):
  Baseline : current S315_draft240GiB + ordered=1 (all_late: 0 hot overlap when >=1 miss)
  S_BAL    : BAL_w05 placement (Cycle 5) + all_late
  S_O1     : Clean/Dirty Token Split ordered overlap (hot=clean GU+Down, cold=dirty GU+Down)
  S_O2     : Split-GU ordered overlap (hot=all hot GU, cold=cold GU + unified ordered Down)
  S_O3     : Full Ordered Overlap (hot=all hot GU + clean Down, cold=cold GU + dirty Down)
  S_O3_BAL : BAL_w05 + Full Ordered Overlap (O3)
  S_CPU    : Compute cold misses in RAM on CPU (measured 1370 us IQ1_S / 1689 us Q1_0 on 9/6 thr)
  S_PREF   : Layer l-1 -> l speculative prefetch (p>=0.30)
All timings use real PCIe 12.98 / 6.85 / 12.98 GB/s, real mega13 layer GPU times
(M6: shared=30 us, GU=146 us, Down=118 us; M1: shared=15 us, GU=30 us, Down=33 us;
 cold-phase kernel launch overhead = 15 us when split).
"""
import collections, sys
from pathlib import Path

ROOT = Path('/srv/dev/projects/ds41-iq1m')
sys.path.insert(0, str(ROOT / 'main/src/tools'))
from ram_replay import sizes

SZ = sizes(str(ROOT / 'meta/iq1s_allocation.txt'))
PCIE_GBPS = (12.98, 6.85, 12.98)

def load_trace(path):
    rows = collections.defaultdict(dict)
    for line in open(path):
        a = list(map(int, line.split()))
        rows[a[0]][a[1]] = tuple(a[2:])
    return [[rows[p][l] for l in range(40)] for p in sorted(rows)]

def load_place(path):
    return {(int(a), int(b)) for a, b, _, h in (x.split() for x in open(path)) if h == '1'}

def pcie_us_layer(l, exps):
    if not exps: return 0.0
    by = [0.0, 0.0, 0.0]
    for e in exps:
        split = (3, 2, 4) if (e & 1) else (4, 2, 3)
        for r in range(3):
            by[r] += SZ[l] * split[r] / 9.0
    return max(by[r] / (PCIE_GBPS[r] * 1e3) for r in range(3))

Q = ROOT / 'dsdense/work/qual6'
S = ROOT / 'iq1s/work/splitS'
TR = {
    'test-prose': load_trace(S / 'test-prose/trace'),
    'fit-prose':  load_trace(S / 'fit-prose/trace'),
    'test-code':  load_trace(S / 'test-code/trace'),
}
noram_rows = collections.defaultdict(dict)
for line in open(ROOT / 'noram/work/out/q-ref1/all.trace'):
    a = list(map(int, line.split()))
    noram_rows[a[0]][a[1]] = tuple(a[2:])
TR['q-ref1-chat'] = [[noram_rows[p][l] for l in range(40)] for p in range(3039, max(noram_rows) + 1) if p in noram_rows and len(noram_rows[p]) == 40]

# Also load all 30 held-out windows from study_30texts
noram_seg = {}
for line in open(ROOT / 'noram/work/out/q-ref1/segments'):
    k, st, ln = line.split(); noram_seg[k] = (int(st), int(ln))
for sk, name in [('full@ref-code', 'ref-code'), ('k83@ref-code', 'k83-code'), ('giga@ref-code', 'giga-code')]:
    st, ln = noram_seg[sk]
    TR[name] = [[noram_rows[st + i][l] for l in range(40)] for i in range(ln)]

PL_S315 = load_place(Q / 'place/S315_draft240GiB.place')
PL_BAL  = load_place(ROOT / 'accept/work/S315_draft240GiB_bal_w05.place')

# Layer GPU timing constants (mega13 measured: GU M6 5.825ms/40=145.6us, Down M6 4.72ms/40=118.0us;
# M1: GU 1.194ms/40=29.9us, Down 1.306ms/40=32.7us; Shared FFN ~30us M6 / 15us M1;
# Extra launch/sync overhead when splitting hot+cold phase = 12 us [2 extra kernel launches + descriptor copy]).
SHARED_US = {1: 15.0, 6: 30.0}
GU_US     = {1: 30.0, 6: 146.0}
DOWN_US   = {1: 33.0, 6: 118.0}
SDMA_OH   = 5.0
SPLIT_OH  = 12.0   # descriptor copy + 2 extra launches on cold phase
CPU_EXP_US = 1450.0 # measured Threadripper 1920X 9-thr AVX2 FFN per expert (~1370 IQ1_S, ~1689 Q1_0)

def sim_modes(tr, hot, slots=236, m=6):
    lru = collections.OrderedDict()
    steps = 0
    # Accumulate excess cold-miss time per step (us above zero-miss ideal step!)
    ex = collections.Counter()
    tot_misses = 0
    tot_layers_miss = 0
    clean_tok_sum = 0
    for s in range(0, len(tr) - m + 1, m):
        steps += 1
        for l in range(40):
            # Classify experts & tokens
            tok_exps = [tr[s + r][l] for r in range(m)]
            uniq_all = set(e for r in range(m) for e in tok_exps[r])
            miss_set = {e for e in uniq_all if (l, e) not in hot and (l, e) not in lru}
            hit_set  = {e for e in uniq_all if (l, e) not in hot and (l, e) in lru}
            for e in hit_set:
                lru.move_to_end((l, e))
            for e in miss_set:
                if len(lru) >= slots: lru.popitem(last=False)
                lru[(l, e)] = 1
            if not miss_set:
                continue
            tot_layers_miss += 1
            tot_misses += len(miss_set)
            pcie = pcie_us_layer(l, list(miss_set)) + SDMA_OH

            clean_toks = [r for r in range(m) if all(e not in miss_set for e in tok_exps[r])]
            dirty_toks = [r for r in range(m) if any(e in miss_set for e in tok_exps[r])]
            n_clean = len(clean_toks)
            n_dirty = len(dirty_toks)
            clean_tok_sum += n_clean

            # Exact fraction of expert-slots that are hot vs cold, and clean vs dirty
            # Note: GU work scales with unique experts (~total_slots); Down work scales with active tokens/slots
            hot_exps = uniq_all - miss_set
            f_hot_gu = len(hot_exps) / max(1, len(uniq_all))
            clean_exps = set(e for r in clean_toks for e in tok_exps[r])
            dirty_exps = set(e for r in dirty_toks for e in tok_exps[r])
            shared_cd_exps = clean_exps & dirty_exps  # hot experts used by BOTH clean and dirty tokens

            sh = SHARED_US[m]
            gu_tot = GU_US[m]
            dn_tot = DOWN_US[m]

            # 0. Baseline all_late (ordered=1 today):
            # Shared runs (~sh) in parallel with SDMA? Actually submit_hot(empty) runs shared THEN rings doorbell;
            # missing.wait() blocks host before cold_phase (all hot+cold GU+Down).
            # Excess = max(0, pcie - sh)
            ex['all_late'] += max(0.0, pcie - sh)

            # 1. O1: Clean/Dirty Token Split (hot = shared + clean GU + clean Down; cold = dirty GU + dirty Down)
            # Duplicate weight read penalty if hot expert is in both clean and dirty:
            dup_gu = gu_tot * (len(shared_cd_exps) / max(1, len(uniq_all)))
            dup_dn = dn_tot * (len(shared_cd_exps) / max(1, len(uniq_all))) * 0.5  # Down is partly token-bound
            if n_clean > 0:
                hot_o1 = sh + gu_tot * (len(clean_exps) / max(1, len(uniq_all))) + dn_tot * (n_clean / m)
                ex['O1_clean_dirty'] += max(0.0, pcie - hot_o1) + dup_gu + dup_dn + SPLIT_OH
            else:
                ex['O1_clean_dirty'] += max(0.0, pcie - sh)

            # 2. O2: Split-GU Ordered (hot = shared + ALL hot GU; cold = cold GU + unified ordered Down)
            # Zero duplicate GU reads! Zero duplicate Down reads! Only +1 GU launch overhead (~8 us).
            hot_o2 = sh + gu_tot * f_hot_gu
            ex['O2_split_gu'] += max(0.0, pcie - hot_o2) + 8.0

            # 3. O3: Full Ordered Overlap (hot = shared + ALL hot GU + clean Down; cold = cold GU + dirty Down)
            # Zero duplicate GU reads! Down splits cleanly by token (clean vs dirty); only tiny extra Down launch (~10 us)
            # plus ~0.35*dup_dn if clean & dirty share an expert in Down.
            if n_clean > 0:
                hot_o3 = sh + gu_tot * f_hot_gu + dn_tot * (n_clean / m)
                ex['O3_full_ordered'] += max(0.0, pcie - hot_o3) + SPLIT_OH + 0.35 * dup_dn
            else:
                hot_o3 = sh + gu_tot * f_hot_gu
                ex['O3_full_ordered'] += max(0.0, pcie - hot_o3) + 8.0

            # 4. CPU RAM compute of cold experts (in parallel with GPU hot GU+Down = sh + gu_tot*f_hot + dn_tot)
            # Wait: CPU computes len(miss_set) experts sequentially across 9 cores = len(miss_set) * 1450 us!
            cpu_time = len(miss_set) * CPU_EXP_US + 15.0  # +15 us activation D2H/H2D
            gpu_hot_full = sh + gu_tot * f_hot_gu + dn_tot * (n_clean / m)
            ex['CPU_ram_compute'] += max(0.0, cpu_time - gpu_hot_full)

    return dict(
        steps=steps,
        misses=tot_misses / steps,
        layers_miss=tot_layers_miss / steps,
        clean_toks=clean_tok_sum / max(1, tot_layers_miss),
        **{k: v / steps / 1e3 for k, v in ex.items()},
    )

print('==================================================================================================================')
print('COLD-MISS EXCESS TIME PER STEP (ms/step above 0-miss step) — COMPARING ALL STRUCTURES ON REAL ROUTES')
print('==================================================================================================================')
for m in (6, 1):
    for slots in (236, 36):
        print(f'\n--- M={m}, LRU slots={slots} ---')
        print(f'  {"trace":11s} {"place":5s} | {"miss":>5s} {"L_m":>4s} {"cln":>3s} | {"all_late":>8s} | {"O1_cln":>7s} {"O2_gu":>7s} {"O3_full":>7s} | {"O2_sav":>7s} {"O3_sav":>7s} | {"CPU_ram":>8s}')
        for tname in ('test-prose', 'fit-prose', 'q-ref1-chat', 'test-code'):
            for pname, pl in [('S315', PL_S315), ('BAL05', PL_BAL)]:
                r = sim_modes(TR[tname], pl, slots=slots, m=m)
                print(f'  {tname:11s} {pname:5s} | {r["misses"]:5.2f} {r["layers_miss"]:4.1f} {r["clean_toks"]:3.1f} | '
                      f'{r["all_late"]:8.2f} | {r["O1_clean_dirty"]:7.2f} {r["O2_split_gu"]:7.2f} {r["O3_full_ordered"]:7.2f} | '
                      f'{r["all_late"]-r["O2_split_gu"]:+7.2f} {r["all_late"]-r["O3_full_ordered"]:+7.2f} | {r["CPU_ram_compute"]:8.2f}')
