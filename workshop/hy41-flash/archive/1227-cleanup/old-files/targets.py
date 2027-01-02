#!/usr/bin/env python3
"""targets.py LOG [ARM] > TARGETS.md   In-step MRI numbers of a whole-model run against the owner's budget (250 tok/s = 4.00 ms, at least 230 = 4.35 ms).
Reads: bytes per card at 881 GB/s, busiest card 1.063 of a third, BF16 router, head screen. The rest (0.37 ms) is shared among parts without weights.
Newest section with 42 layers wins; ARM picks an arm. Prints OPEN until a part is inside its budget."""
import re, sys, collections
G = [  # group, owner, target us, parts
 ('attention matrices', 'attn, q8', 2123, r'q_a|kv_a|gate|q_a\+kv_a\+gate|q_b|k_b|values|out|index_k'),
 ('experts up and down', 'balance, dsexp', 808, r'expert_.*'),
 ('router, shared up, routed down (ffn_in)', 'ffn, q8', 294, r'router|shared_gate|shared_up|routed_down|ffn_in'),
 ('routed up, shared down (ffn_out)', 'ffn, q8', 166, r'routed_up|shared_down|ffn_out'),
 ('output matrix', 'math, kexp', 141, r'head'),
 ('Engram weights and dense layer', 'q8', 95, r'engram_kv|dense_.*'),
 ('sites and exchange', 'ffn, flow', 200, r'site_.*|close'),
 ('attention core, norms, index store', 'attn', 100, r'attend|query_norm|index_store'),
 ('choice of experts, activation', 'ffn', 40, r'top_16|act'),
 ('rest', 'synth', 30, r'.*')]
sec, D, L = '', collections.OrderedDict(), {}
for l in open(sys.argv[1], errors='replace'):
    if l.startswith('== '): sec = l[3:].strip()
    m = re.match(r'(?:MRI|LEVEL)(?: arm=(\S+))? layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+)', l)
    if m:
        k = (sec, m[1] or 'plain'); D.setdefault(k, collections.defaultdict(lambda: [0., 0., 0.]))[m[3]][int(m[4])] += float(m[5]); L.setdefault(k, set()).add(int(m[2]))
ks = [k for k in D if len([x for x in L[k] if x >= 0]) >= 42 and (len(sys.argv) < 3 or k[1] == sys.argv[2])]
if not ks: sys.exit('no 42-layer section with stamps' + (f' for arm {sys.argv[2]}' if len(sys.argv) > 2 else ''))
print(f'# Targets per part, 250 tok/s\nLog {sys.argv[1]}. MEASURED = in-step stamps, us per token, slowest card. Target = DERIVED budget.\n')
for k in ks:
    left = dict(D[k]); tot = max(sum(v[c] for v in left.values()) for c in range(3))
    print(f'## arm {k[1]}: {tot:.0f} us = {1e6/tot:.0f} tok/s by stamps ({k[0][:110]})\n\n| part | lane | measured | target | factor | state |\n|---|---|---|---|---|---|')
    for g, own, t, rx in G:
        p = [x for x in left if re.fullmatch(rx, x)]; v = max([sum(left[x][c] for x in p) for c in range(3)] or [0]); [left.pop(x) for x in p]
        print(f'| {g} | {own} | {v:.0f} | {t} | {v/t:.1f} | {"REACHED" if v <= t else "OPEN"} |')
    print()
