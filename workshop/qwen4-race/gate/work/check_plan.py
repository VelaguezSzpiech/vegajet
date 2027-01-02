#!/usr/bin/env python3
"""Second calculation of fused/work/plan_fused.py. us per step on the slowest card. M measured, D derived, E estimate."""
F, S = 4.1, .375
part = lambda t: F + S*(t - F)
# plan as written: fused, exchange 6.0, with and without early loading
plan = {'fused, exchange 6.0': 3950.0, 'fused + early loading, exchange 6.0': 3660.0}
qkv = F + (27.8 - F)*9856/12288                                       # D: 308 of 384 groups' rows
full = part(qkv) + part(7.2) + part(19.5) + part(4.2) - part(27.8) - part(18.9)   # M (first.log stages), D share
fix = {
    '10 full-attention layers have 8 launches, not 6': 10*full,
    'choice of the best token: 37.5 us (M), one empty launch in the plan': 37.5 - F,
    'final mix: norm, down, up (M) are not in the plan': 4.1 + 5.0 + 10.9,
    'embedding and n-gram: fast product 10240 rows (D) + 33.9 + 2.9 (M), plan 50': F + (27.8 - F)*10240/12288 + 33.9 + 2.9 - 50,
    'merged router + choice: 16.5 (M) - 4.1 for the launch = 12.4, plan 8.0 (E)': 40*4.4,
    'host time outside the stages, profiled run (M): 11.365 - 11.071 ms': 294.0}
for k, v in fix.items(): print(f'{v:8.0f} us  {k}')
add = sum(fix.values())
print(f'{add:8.0f} us  sum')
for k, v in plan.items(): print(f'{k}: plan {v/1e3:.2f} ms {1e6/v:.0f} tok/s, corrected {(v+add)/1e3:.2f} ms {1e6/(v+add):.0f} tok/s')
# 60 groups x 4 waves = 1 wave per SIMD: gate table 0.42 of 839.7 GB/s
bw = .42*.839709                                                      # MB per us
low = {'output product': S*8.913/bw - S*(19.8 - F), 'experts down': S*(6.29*.4 + 7.34*.6 + 1.114)/bw - S*(12.0 - F), 'two mix downs': 2*(2.263/bw - (5.0 - F + 1.9))}
print('60 groups at the gate\'s one-wave-per-SIMD rate, us per layer:', {k: round(v, 1) for k, v in low.items()}, 'per step', round(40*sum(low.values())))
print('mix down with 65 groups measured 9.0 (best variant): two per layer cost', round(40*2*(9.0 - F - 2.8)), 'us per step more than the plan')
# four rows
row3 = lambda one, eight: 3*(eight - one)/7
u = (29.3 - 8)/24                                                     # D: gate, distinct experts of 4 independent rows (SYNTHETIC)
split = (41.9 - 27.8) + (28.5 - 19.8) + row3(18.9, 70.4) + u*(.6*row3(16.8, 105.3) + .4*row3(19.4, 125.0)) + u*(.4*row3(9.0, 58.7) + .6*row3(10.9, 69.3))
whole = 2*(12.0 - 5.0) + 2*(14.6 - 10.9) + row3(5.3, 14.4)
rows = 40*(S*split + whole)
x8 = 80*3*2*8192/6850
print(f'rows 2..4: split part {split:.1f} x {S}, whole {whole:.1f} us per layer -> {rows:.0f} us per step (plan 1570); exchange +{x8:.0f} (Neon 6.85 GB/s) to +{80*3*(111-12.8)/11:.0f} (DS41: 111 us at 12 rows)')
t, head = 84.0, 572.1/3/(572.1/694) + 2*F + 10
raw = plan['fused + early loading, exchange 6.0']
for name, r in (('plan', raw + 1570), ('rows and exchange corrected', raw + rows + x8), ('all corrected', raw + add + rows + x8)):
    m = r + 3*(t + head + 15)
    print(f'MTP 3, {name}: {m/1e3:.2f} ms, {3.2e6/m:.0f} tok/s at 3.20, {2.45e6/m:.0f} at 2.45')
