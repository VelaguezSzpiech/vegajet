#!/usr/bin/env python3
"""Old and new credit against what the cards measured (microseconds per step). Each case is judged without its own entry in LESSONS.json."""
import copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import lessons, step_model
# id, op as the lane wrote it, layers, claimed us per layer, change per layer
CASES = [('oneattn', 'attn_entry_chain_fusion', 40, 25.0, {'launches': 3}), ('pairs2-gu-down', 'dense_sgu_sdn_pair_launch', 40, 3.2, {'launches': 1}),
         ('pairs2-oa-ob', 'dense_oaob_pair_launch', 40, 3.2, {'launches': 1}), ('mixpair1', 'dense_mix_launch', 40, 9.4, {'launches': 2}),
         ('offsets3', 'down', 26, 12.572, None), ('spec6-1', 'dense_m6_spec6', 40, 11.1, None), ('planes1', 'dense_q5_waveplanes', 40, 10.67, None),
         ('bfp24-1', 'dense_m6_bfp24', 40, 10.0, None), ('pipe2b', 'dense_q5k_pipe2', 40, 10.0, None), ('block4q1', 'prefill_gu_block4', 40, 12.36, None),
         ('aux1200', 'aux_queue_hcmix_overlap', 40, 12.5, None), ('aux16', 'aux_queue_hcmix_overlap', 40, 12.5, None),
         ('auxfast1', 'aux_queue_hcmix_overlap', 40, 12.5, None), ('auxfast6', 'aux_queue_hcmix_overlap', 40, 12.5, None)]
data = lessons.load(); by = {c['id']: c for c in data['cases']}
hist = copy.deepcopy(step_model.load()); so = sn = 0.0; wo = wn = lost = 0
print(f'{"case":16}{"claimed":>9}{"old gate":>9}{"new gate":>9}{"measured":>9}')
for i, op, n, d, ch in CASES:
    part = dict(op=op, layers=n, delta_us=d, mechanism=by[i]['mechanism'], **({'change': ch} if ch else {}))
    old = step_model.predict([part], hist)['expected_us']
    rest = dict(data, cases=[c for c in data['cases'] if c['id'] != i and (by[i].get('base') != 'old' or not c['id'].startswith('auxfast'))])  # an old case knows nothing of the later base
    new, _ = lessons.credit({'impact': {'parts': [part]}}, rest); m = by[i]['measured']
    so += abs(old-m); sn += abs(new-m); wo += old >= 200 > m; wn += new >= 200 > m; lost += m >= 200 > new
    print(f'{i:16}{n*d:9.0f}{old:9.0f}{new:9.0f}{m:9.0f}')
k = len(CASES)
print(f'mean error {so/k:.0f} -> {sn/k:.0f} us; useless runs let through {wo} -> {wn}; real gains refused {lost}')
