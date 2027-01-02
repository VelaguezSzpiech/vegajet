#!/usr/bin/env python3
"""rank.py: price the open ideas against the critical path the gate currently reads; writes RANKING.md. Re-run after a new trace."""
import sys
from pathlib import Path
sys.path.insert(0, '/srv/dev/projects/ds41-iq1m/gate/math_engine')
from engine import critpath as c
D = c.load()
S = lambda case, *b: c.share(D, list(b), case)
C = c.CASES  # (16,1) (16,6) (1200,1) (1200,6)
def faster(*kr):  # kernels with new/old time from a probe: path share x (1 - ratio); range half .. 1.26x (history of probed kernels 0.90..1.26, halved for synthetic one-card probes)
    def f(case):
        x = sum(S(case, k)*(1-r[case[1]]) for k, r in kr if case[1] in r)
        top = sum(S(case, k) for k, r in kr if case[1] in r)
        return (x, min(0, x)+0.5*max(0, x), min(top, 1.26*x) if x > 0 else 0)
    return f
def fixed(vals):
    return lambda case: vals.get(case, (0, 0, 0))
def booked(rows, us, blocks, factor, lo, hi):  # capped by the path
    def f(case):
        if case[1] not in rows:
            return (0, 0, 0)
        cap = S(case, *blocks)
        return tuple(min(cap, x*us[case[1]]) for x in (factor, lo, hi))
    return f
HEAD = ['dense_q5k_m6 [routed]', 'kfd_memcpy_u32 [routed]', 'host']
# id, package, lead, title, price, probability (ESTIMATE, judgement), basis, missing, excludes
I = [
 ('lut-iq1s', 'P2', 'clunlock', 'column-split sum tables, IQ1_S gate/up + Down (b3a94c30, VJ_IQ_PLANAR)',
  faster(('gu_m6_iq1s', {1: 35.8/40.2, 6: 82.3/228}), ('down_m6_iq1s', {1: 25.8/34, 6: 77.3/146})), .75, 'card probe, synthetic weights',
  'whole step, exact check, planar load path for card and RAM experts, proof', 'hybrid-iq1s, bfp24'),
 ('lut-q1', 'P2', 'clunlock', 'sum tables for Q1_0 gate/up, six rows (one row: no gain)', faster(('gu_m6_q1_0', {6: 61/92})), .6, 'card probe',
  'wiring (handed to experts), planar Q1_0 layout, proof', 'q1m6z; q1-row1-m6 on the 4 Q1_0/Q1_0 layers'),
 ('q1-row1-m6', 'P2', 'clunlock', 'experts: one row1 launch for the 4 Q1_0/Q1_0 layers at six rows (b2c6e262)', faster(('gu_m1_q1_0', {6: 100.1/272.5})), .7,
  'card probe', 'whole step m=6, exact check', 'lut-q1 on those 4 layers'),
 ('q1-row1', 'P2', 'clunlock', 'experts: one-row Q1_0 gate/up (b2c6e262)', fixed({(16, 1): (0, -100, 150), (1200, 1): (0, -100, 150)}), .35,
  '6.2 us warm / 11.5 cold per layer: under 10 us, no probe credit', 'whole step (step34m1 queued)', 'lut-q1 one row'),
 ('hybrid-iq1s', 'P2', 'clunlock', 'experts: single-row experts to the one-row kernel (32ff6974)', faster(('gu_m6_iq1s', {6: 213.34/228.49})), .7,
  'card probe', 'whole step m=6', 'lut-iq1s, bfp24'),
 ('q1m6z', 'P2', 'clunlock', 'experts: Q1_0 token rows in the grid (prototype, not in src)', booked({6}, {6: 300}, ['gu_m6_q1_0'], .55, 0, 1), .3,
  'forecast only x0.55', 'its probe (q1_rowz1), source, proof', 'lut-q1'),
 ('bfp24', 'P2', 'clunlock', 'xdown: BFP24 digits with v_dot4 (in progress)', booked({6}, {6: 1540}, ['gu_m6_iq1s', 'down_m6_iq1s'], .55, 0, 1), .15,
  'forecast only x0.55, ESTIMATE', 'kernels, probe, accuracy check', 'lut-iq1s, hybrid-iq1s'),
 ('dense-inplace', 'P1', 'clkern', 'attn: in-place dense layout (22197b16)', fixed({(16, 6): (1330, 800, 1500), (1200, 6): (1330, 800, 1500), (16, 1): (100, 0, 250), (1200, 1): (100, 0, 250)}), .9,
  'WHOLE STEP at pos 16 (3 reps), exact pos16 PASS', '41-rep A/B, pos 1200 exact, block in proof', 'dense-planar (other weight layout)'),
 ('dense-planar', 'P1', 'clkern', 'clunlock: planar Q5_K one row, q_b only (slower for the other products)', booked({1}, {1: 320}, ['dense_q5k_row1'], .5, 0, 1), .25,
  'probe in another harness', 'engine-equal probe, wiring, proof', 'dense-inplace'),
 ('head-parallel', 'P4', 'clkern', 'head: copy the three logits at once + one-row head kernel (0fd95254)', booked({1, 6}, {1: 450, 6: 1250}, HEAD, .9, .65, 1.2), .8,
  'timeline + forecast', 'card run (whole step, exact)', '-'),
 ('csa-chain+rawsel', 'P5', 'clkern', 'csa: chain after site + no union at long context (ca752275, 975195e0)',
  fixed({(16, 1): (180, 0, 250), (16, 6): (340, 0, 450), (1200, 1): (450, 200, 700), (1200, 6): (250, 0, 450)}), .9,
  'WHOLE STEP measured', 'alternating A/B at 1200, block in proofs', '-'),
 ('csa-picks', 'P5', 'clkern', 'csa: preload pick indices (csa-m1-picks, uncommitted proof)', booked({1}, {1: 480}, ['csa_m1', 'parallel launch'], .55, 0, 1) , .45,
  'forecast only x0.55; its time is hidden in "parallel launch"', 'probe (queued), commit', '-'),
 ('router-r1', 'P4', 'clstep', 'flow: router to card 1 + fused one-row router (1bda105c)', booked({1, 6}, {1: 800, 6: 600}, ['bf16_k4_m6'], .6, 0, .9), .5,
  'forecast; six-row figure is my ESTIMATE', 'parity probe after the fix, A/B', 'clstate fusing bf16'),
 ('task-copy-flag', 'P4', 'clstep', 'clunlock task: task-table copy without barrier, last copy fused with the flag', booked({1, 6}, {1: 400, 6: 400}, ['kfd_memcpy_u32 [routed]', 'gtt_pub_m6', 'host'], .9, .4, 1.2), .5,
  'forecast 0.3-0.5 ms (DERIVED)', 'code, proof', 'overlaps head-parallel on the same host/copy entries'),
 ('state-fuse', 'P3', 'clstate', 'fuse post_y, hc_mix, prepare, bf16 into fewer launches (text in DIAGNOSIS only)', booked({1, 6}, {1: 500, 6: 500}, ['post_y_m6', 'hc_mix_m6', 'prepare_m6'], .9, .4, 2.0), .6,
  'ESTIMATE: about 100 launches x 4.7 us; kernel time itself not priced', 'kernel prototype; ask for card time only after CPU proof', 'router-r1 (bf16 part)'),
]
NOPRICE = ['clstep VJ_FLOW_OPT bit 0 (no fences without barrier): no magnitude; at most the hc_mix_m6 time on the path (' + ' / '.join(f'{S(k, "hc_mix_m6"):.0f}' for k in C) + ' us). Run op16 queued.',
           'clstep VJ_CODE_VRAM=1: no magnitude; candidates prepare_m6 and post_y_m6 (' + ' / '.join(f'{S(k, "prepare_m6", "post_y_m6"):.0f}' for k in C) + ' us). Run queued.',
           'attn C4 (8d7adb65): changes M=4 only, nothing in the four cases.',
           'xdown v_dot4 Q8: changes results; needs the owner. Not ranked.',
           'clkern wide groups (work/wide): diagnostic arms, no proposal; 512-lane Q5_K already refuted (1af8e640).']
def fmt(t):
    return f'{t[0]/1000:.2f} ({t[1]/1000:.2f}..{t[2]/1000:.2f})'
rows = []
for i, pk, lead, title, f, prob, basis, missing, excl in I:
    v = [f(k) for k in C]
    score = prob*(v[0][0] + v[1][0] + v[2][0] + v[3][0])/4
    rows.append((score, i, pk, lead, title, v, prob, basis, missing, excl))
rows.sort(reverse=True)
out = ['# Ranking of open ideas (clgate, rank.py; path: gate/math_engine/catalogs/critpath, build 8e886b4b)',
       'Saved ms per step, middle (range). ESTIMATE throughout unless the basis says WHOLE STEP. Order: probability x mean of the four cases.',
       'Not additive: after one block shrinks, another path takes over; "overlapping launches" (1 to 6 ms) has no owner in the trace.', '',
       '| # | idea | P | lead | 1 row @16 | 6 rows @16 | 1 row @1200 | 6 rows @1200 | prob |', '|--:|---|---|---|---|---|---|---|--:|']
for n, r in enumerate(rows, 1):
    out.append(f'| {n} | {r[1]} | {r[2]} | {r[3]} | ' + ' | '.join(fmt(x) for x in r[5]) + f' | {r[6]:.2f} |')
out += ['', '## Details'] + [f'- **{r[1]}**: {r[4]}. Basis: {r[7]}. Missing: {r[8]}. Excludes: {r[9]}.' for r in rows]
out += ['', '## Not priced'] + [f'- {x}' for x in NOPRICE]
best = ['dense-inplace', 'lut-iq1s', 'lut-q1', 'head-parallel', 'csa-chain+rawsel', 'state-fuse']
tot = [sum(r[5][j][0] for r in rows if r[1] in best)/1000 for j in range(4)]
now = [13.75, 36.90, 17.09, 43.21]
out += ['', f'## One compatible set ({", ".join(best)})', 'Plain sum of the middles, an upper figure: ' + ', '.join(f'{m} rows @{p}: {n:.2f} -> {n-t:.2f} ms' for (p, m), n, t in zip(C, now, tot))]
Path(__file__).with_name('RANKING.md').write_text('\n'.join(out)+'\n')
top = {}
for r in rows:
    lead = r[3]
    if len(top.setdefault(lead, [])) < 3:
        top[lead].append(f'{r[1]} ({r[5][0][0]/1000:.2f}/{r[5][1][0]/1000:.2f}/{r[5][2][0]/1000:.2f}/{r[5][3][0]/1000:.2f} ms, p {r[6]:.2f}; missing: {r[8]})')
for k, v in top.items():
    print(k, v)
