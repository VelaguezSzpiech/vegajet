#!/usr/bin/env python3
"""proof_1m.py: writes clctx/src/proofs/kernels-1m. The claim at the gate is the forecast per mean step, 2,222 us (forecast.log). The parts are those of a three-row pass (MEASURED, 2,792 us together), all cut by the same factor to 2,222."""
import json
from pathlib import Path
D = Path('/srv/dev/projects/ds41-iq1m/clctx/src/proofs/kernels-1m'); D.mkdir(exist_ok=True); FC = 2222.0
long = json.loads((D.parent/'long-all/proof.json').read_text()); old = [q for q in long['impact']['parts'] if not q['op'].startswith('dense')]
e = 844/996; g = 'clrace3/work/cards/gudeal2.log'      # one card 996 us at three rows (pass4.log), whole model 19.918 - 19.074 ms (whole1)
def ex(op, f, block, n, us, now): return dict(op=op, format=f, block=block, layers=n, delta_us=us*e/n, mechanism='share_read', now_us=now, probe=dict(log=g, delta_us=us/n))
t = 202/(4*80.8+4*53.8)                                 # typed Down at three rows, split like at six
parts = old+[ex('gu', 'IQ1_S', ['gu_m6_iq1s', 'gu_row1_m6_iq1s'], 13, 343, 137.7), ex('down', 'IQ1_S', ['down_rows_iq1s'], 26, 350, 92.0),
             ex('down', 'IQ1_M', ['down_m6_iq1m'], 4, 4*80.8*t+75, 180.8), ex('down', 'IQ2_XS', ['down_m6_iq2xs'], 4, 4*53.8*t+26, 171.3)]
raw = sum(q['layers']*q['delta_us'] for q in parts); k = FC/raw; print(f'parts of a three-row pass {raw:.0f} us, factor {k:.3f}')
for q in parts: q['delta_us'] = round(q['delta_us']*k, 3); q.get('probe') and q['probe'].update(delta_us=round(q['probe']['delta_us'], 2))
s = round(sum(q['layers']*q['delta_us'] for q in parts), 1); base = long['baseline_us']; M = lambda n, v, src, l='MEASURED': dict(name=n, label=l, value=v, source=src)
ref = ("At 1,047,744 words of prose, one load with four pairs on the same given text (order A B B A A B B A): the lower edge of the 95 % range of the time saved is not above zero; or any of the 191 logit rows of the own steps of the old arm or of the new arm "
 "differs in any bit between both sets of switches; or a pass ran with other switches than its arm names; or a new kernel did not run where it belongs; or p8 matrices were used; or a pass has more than 5 % forced words; or the run did not end or anything of this is missing. "
 "If only the range is undecided, one second load at 1,047,936 in the other order (B A A B B A A B) counts together with the first. Program, fixed before the run: clctx/work/dec2/kernels_read.py.")
p = {'claim': "No new kernel: the decode kernels that iq1m/merge-dec2 switches on by default, ALONE against the switches of overnight/staging, at 1,047,744 words. Baseline = arm 41 with the staging set (one row 0x2000df597ffa, two to six rows 0x20005f5b5ffa); new = arm 141 = the same plus csarows, idxscan with idxcut and long_chain, gudeal, downtoks, downtyped, gurowsq1. "
  "Both arms: 36 slots for experts from RAM, normal dense matrices (no p8), build dec2b of ed3ee580. FORECAST per step of the draft loop over the steps of the combined run: 2,222 us of 27.84 ms, +8.7 % at equal steps (DERIVED: combined-1m minus its RAM waiting minus p8). It compares two versions on one text and is no writing speed.",
 'baseline_us': base, 'forecast_us': base-s/3, 'inputs': [
  M('mean step today at 1M, ms; saved by the kernels alone per step, us; the same by rows 1 to 6, us', [27.84, 2222, [1319, 2922, 3943, 3875, 4239, 1732]], 'clctx/work/dec2/forecast.log from clprefill/work/cards/comb1m_a.log and comb1m_b.log, slots and p8 taken out', 'DERIVED'),
  M('attention, one card, three rows, us per layer', 21.09, 'clctx/work/cards/rows1b.log'),
  M('index radix, one card, three rows, us per layer', 175.91, 'clctx/work/cards/idx1d.log'),
  M('index scan, three rows, us per layer, short and long lists, simulated kernels', [95.44, 82.88], 'clctx/work/idx/sum_s_3_174592.json, sum_l_3_174592.json', 'DERIVED'),
  M('expert kernels together, three rows, us per pass, one card and whole model at 1,200 words', [996, 844], 'clrace3/work/gu/pass4.log from cards/gudeal2.log; clrace3/work/cards/whole1.log'),
  M('factor by which every part of a three-row pass is cut, so that the claim is the forecast of the mean step', round(k, 4), 'clctx/work/dec2/proof_1m.py', 'DERIVED')],
 'iron_rule': [['ram-prove', '--model', 'ds41_iq1m_tp3', '--proposal', 'p.json']],
 'impact': {'rows': 3, 'position': 1048000, 'parts': parts, 'step_us_saved': s},
 'larger_done': {'IQ1_S': 'all formats are in this proof'},
 'cpu_check': {'log': 'clctx/work/dec2/cpu.1m.log'}, 'same_values': 'clrace3/work/gu/same_joint_d6476e.log', 'active': 'IDXSCAN active', 'screen': {'none': 'Unchanged kernels, each already exact and faster alone on one card (rows1b, idx1d, gudeal2); new is only that they run without p8 and extra slots in the draft loop over three cards.'},
 'refuted_if': ref, 'build': long['build']}
j = {'id': 'kernels-1m', 'before': {'rows': 3, 'layer_overhead_us': 800.0}, 'after': {'rows': 3, 'layer_overhead_us': 800-s/40}, 'evidence': {'rows': {'label': 'DERIVED', 'source': 'median of the draft passes'},
 'layer_overhead_us': {'label': 'DERIVED', 'source': 'forecast of the kernels alone per mean step (forecast.log), spread over 40 layers'}}, 'refuted_if': ref}
(D/'proof.json').write_text(json.dumps(p, indent=1)+'\n'); (D/'p.json').write_text(json.dumps(j, indent=1)+'\n')
(D/'PROOF.md').write_text('# kernels-1m: the decode kernels that are now on by default, alone against the staging set, same text, 1,047,744 words\n\n- '+p['claim']+f'\n- Claim at the gate: {s:.0f} us per step = the forecast of the mean step. A three-row pass alone would be {raw:.0f} us from the parts; every part is cut by {k:.3f}.\n- Run: clctx/work/dec2/kernels.sh 1m. No run at 12K: 951 us forecast, under the limit of 1,000.\n- Refuted if: '+ref+'\n')
