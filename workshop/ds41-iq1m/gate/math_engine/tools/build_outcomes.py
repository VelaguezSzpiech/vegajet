#!/usr/bin/env python3
"""catalogs/OUTCOMES.json: what single changes did on the cards, all engines, 19 to 25 December 2026. Typed in by hand from the notes named in source.
Only changes with a before and an after of the same thing and a clear description; 'no gain' notes without numbers are entered as before = after.
level k = the kernel itself, s = whole step. Values are times (smaller is better); rates (tok/s) are entered as 1/rate."""
import json
from pathlib import Path
Q, N, P, D, H = 'qwen4', 'nano', 'ds41_old', 'ds41', 'hy41'
SRC = {Q: 'qwen4-race/COMMON.md UPDATE ', N: 'builds/m5n/LEARNINGS.md, COMMON.md ', P: 'vj-ds41-swarm/PROVEN_MOVES_AND_DEAD_ENDS.md ', D: 'ds41-iq1m ', H: 'hy41-flash TRIALS '}
r = lambda x: 1e6/x
ROWS = [
 # one thread, one group or one pass per row became parallel
 (N, 'parallelize', 'write_mix from 1 group', 29.6, 5.4, 'k', 'l.120'), (N, 'parallelize', 'argmax from 1 group', 142, 11.5, 'k', 'l.120'),
 (P, 'parallelize', 'argmax 64 groups', 66.73, 8.53, 'k', 'move 3'), (Q, 'parallelize', 'expert down over rows', 795, 593, 'k', '41'),
 (Q, 'parallelize', 'convolution over rows', 215, 124, 'k', '41'), (Q, 'parallelize', 'split block selection', 6520, 5390, 's', '57'),
 (H, 'parallelize', 'compact attention, 16 waves', 51.103, 7.009, 'k', 'attn slice1'),
 # a value computed or converted once instead of per group or row
 (P, 'compute_once', 'quantize activation once', 345, 52, 'k', 'move 2'), (Q, 'compute_once', 'gdn_lanes', 1660, 762, 'k', '53'), (Q, 'compute_once', 'verify_lanes', 428, 312, 'k', '55'),
 (D, 'compute_once', 'csa rope cache', 116.28, 111.20, 'k', 'csa'), (D, 'compute_once', 'csa union reused in 30 layers + card-memory lists', 17201, 16870, 's', 'flow_aux_csa_p1200'),
 # several outputs, rows or experts share one read input tile or one read weight
 (Q, 'share_read', 'router 8 rows per read', 1564, 1301, 'k', '34'), (Q, 'share_read', 'set4_k2048', 959, 641, 'k', '36'), (Q, 'share_read', 'gemv_m4 tile', 508, 426, 'k', '39'),
 (Q, 'share_read', 'hc_down tile, 2 rows', 725, 558, 'k', '39'), (Q, 'share_read', 'hc_down_tile1', 525, 389, 'k', '41'), (Q, 'share_read', 'set1_tile', 497, 620, 'k', '41'),
 (Q, 'share_read', 'up_wide', 509, 397, 'k', '43'), (Q, 'share_read', 'router_pair', 1, 1, 'k', '43'), (Q, 'share_read', 'out1_tile', 280, 1836, 'k', '44'),
 (Q, 'share_read', 'router two experts per group', 1774, 1198, 'k', '46'), (Q, 'share_read', 'out16_pair', 1736, 1532, 'k', '46'), (Q, 'share_read', 'values_pairs', 1053, 951, 'k', '53'),
 (Q, 'share_read', 'up16', 3973, 4404, 'k', '53'), (Q, 'share_read', 'values_check', 365, 282, 'k', '55'), (Q, 'share_read', 'router_dual', 526, 537, 'k', 'build65'),
 (H, 'share_read', 'quartet', 11653, 11610, 's', 'synth step10'),
 # reads requested earlier, deeper pipeline
 (Q, 'look_ahead', 'hc_up_mix_m8 residuals ahead', 2668, 3191, 'k', '34'), (Q, 'look_ahead', 'gemv_set_m8 pipeline', 1474, 1248, 'k', '38'), (Q, 'look_ahead', 'gemv_set_m16 pipeline', 2581, 2673, 'k', '38'),
 (Q, 'look_ahead', 'bf16 prefetch', 167, 142, 'k', '38'), (Q, 'look_ahead', 'raw inputs first', 592, 560, 'k', '40'), (Q, 'look_ahead', 'raw first m8', 3349, 3142, 'k', '44'),
 (Q, 'look_ahead', 'gdn_early', 1, 1, 'k', '44'), (Q, 'look_ahead', 'gdn_gates', 1879, 1695, 'k', '46'), (Q, 'look_ahead', 'values_first', 1, 1, 'k', '49'), (Q, 'look_ahead', 'hc_pair4', 941, 974, 'k', '55'),
 (Q, 'look_ahead', 'hc_down_ahead8', r(543), r(540), 's', '61'), (N, 'look_ahead', 'router gate loads batched', 31.5, 14.9, 'k', 'l.120'),
 (D, 'look_ahead', 'index prefetch 64K', 262.87, 242.81, 'k', 'csa'), (D, 'look_ahead', 'pipe2b five kernels', 76.208, 76.072, 'k', 'dsmoe pipe2b'), (H, 'look_ahead', 'head two steps ahead', 281, 301, 'k', 'kexp pack_3'),
 # same reads and launches, fewer or cheaper instructions, other tables
 (D, 'instruction_cut', 'csa decode8', 133.33, 129.74, 'k', 'csa'), (D, 'instruction_cut', 'csa t3 without branch', 119.60, 115.89, 'k', 'csa'), (D, 'instruction_cut', 'offsets3', 134.297, 136.319, 'k', 'clunlock'),
 (D, 'instruction_cut', 'spec6', 243.92, 242.72, 'k', 'dsdense'), (D, 'instruction_cut', 'planes1', 78.932, 84.569, 'k', 'clkern'), (D, 'instruction_cut', 'bfp24 q_b', 52.40, 63.56, 'k', 'dsdense'),
 (D, 'instruction_cut', 'block4q1 K16', 1146.95, 1375.53, 'k', 'clprefill'), (H, 'instruction_cut', 'tables in card memory IQ4', 23.03, 73.33, 'k', 'dsexp'),
 (H, 'instruction_cut', 'tables in card memory IQ3_S', 27.77, 49.47, 'k', 'dsexp'),
 # grid and occupancy: more waves or groups at the same work
 (Q, 'grid_waves', 'lm_head 16 waves', 1488, 1258, 'k', '39'), (Q, 'grid_waves', 'scores_six', r(211.4), r(212.2), 's', '51'), (Q, 'grid_waves', 'set1_eight', r(211), r(201), 's', '52'),
 (Q, 'grid_waves', 'values_six', 1, 1, 'k', '51'), (P, 'grid_waves', 'raw_down 180 groups', 1134, 1282, 'k', 'dead ends'), (H, 'grid_waves', 'IQ4 down grid', 18.561, 14.589, 'k', 'kexp pair8'),
 (H, 'grid_waves', 'IQ4 gate/up grid', 26.431, 23.247, 'k', 'kexp pair8'), (H, 'grid_waves', 'grids in the step', 11653, 11454, 's', 'synth step10'), (H, 'grid_waves', 'k_b 5 instead of 4 waves', 5.95, 5.45, 'k', 'q8'),
 # fewer than about 240 waves on a streaming kernel
 (P, 'fewer_waves', 'sol_dual 208 to 52', 21.1, 27.7, 'k', 'w51a'), (P, 'fewer_waves', 'k7_down 236 to 80', 28.1, 30.8, 'k', 'w51a'),
 # launches that need each other's result put into one, groups wait or idle inside
 (P, 'fuse_dependent', 'layer engine v1', 16.875, 25.697, 's', 'ledger'), (P, 'fuse_dependent', 'layer engine v2', 14.94, 15.047, 's', 'ledger'), (P, 'fuse_dependent', 'layer engine v3', 15.047, 16.416, 's', 'ledger'),
 (P, 'fuse_dependent', 'serial tail fusion', 156, 363, 'k', 'w44b'), (N, 'fuse_dependent', 'merged launches per stage', r(143), r(176), 's', '40 blocks'), (N, 'fuse_dependent', 'quantize inside write_mix', r(183.2), r(178.7), 's', '40 blocks'),
 (Q, 'fuse_dependent', 'ar_row', 1118, 1503, 'k', 'build63'), (Q, 'fuse_dependent', 'router fold', 1, 1, 'k', '68'), (H, 'fuse_dependent', 'prefold', 11518, 11442, 's', 'synth step11b'),
 (H, 'fuse_dependent', 'site4', 12070, 11901, 's', 'synth step8'), (D, 'fuse_dependent', 'oneattn', 10967, 11148, 's', 'onelayer'), (D, 'fuse_dependent', 'GU+down pair', 22.1, 23.8, 'k', 'dsmoe pairs2'),
 (D, 'fuse_dependent', 'O_A+O_B pair', 38.1, 35.7, 'k', 'dsmoe pairs2'), (D, 'fuse_dependent', 'fold1 Q1_0', 165, 176, 'k', 'clunlock'),
 # independent launches in one
 (D, 'fuse_independent', 'mixpair', 51.24, 40.15, 'k', 'dsdense'), (H, 'fuse_independent', 'gate and up of the dense layer', 45.02, 37.36, 'k', 'q8'),
 # two things at the same time: second queue, early sends, no barrier between
 (D, 'overlap', 'second queue, old base 1200', 17201, 16705, 's', 'flow'), (D, 'overlap', 'second queue, old base 16', 14132, 13755, 's', 'flow'), (D, 'overlap', 'second queue, fast build 1200', 12720, 12711, 's', 'flow_aux_tp3_p1200b'),
 (N, 'overlap', 'exchange beside experts', r(179.3), r(178.7), 's', '40 blocks'), (N, 'overlap', 'prefill launches side by side', 28.41, 28.54, 's', 'l.332'), (H, 'overlap', 'early sends', 12173, 12279, 's', 'ffn step5'),
 (H, 'overlap', 'push15 sparse', 20.80, 24.80, 'k', 'balance'), (H, 'overlap', 'push window', 34.24, 32.80, 'k', 'balance'), (Q, 'overlap', 'exchange reads ahead while waiting', 7970, 7830, 's', '49'),
 # code, arguments or packets in card memory
 (D, 'placement', 'code in card memory', 13582, 12003, 's', 'mega5-p16'), (D, 'placement', 'arguments in card memory', 13582, 13357, 's', 'mega5-p16'), (P, 'placement', 'packet ring in card memory', r(71.03), r(71.09), 's', 'dead ends'),
 (H, 'placement', 'arguments in card memory', 29960, 29570, 's', 'synth step3'),
 (H, 'placement', 'code in card memory', 17412, 12921, 's', 'synth step4'),
 # work split into more passes or pieces
 (N, 'split', 'expert down in 2', 164.8, 164.6, 's', 'l.215'), (H, 'split', 'out in 2 passes', 26.92, 27.47, 'k', 'q8'), (H, 'split', 'out l8_s2', 24.08, 25.42, 'k', 'q8'), (H, 'split', 'values in 2', 6.35, 7.09, 'k', 'q8'),
 (H, 'split', 'gate then up', 44.21, 49.76, 'k', 'dsexp'), (Q, 'split', 'packed slots', 850, 869, 'k', '65'), (Q, 'split', 'gates in stripes', 7.1, 11.2, 'k', '65'),
 # several passes became one
 (N, 'one_pass', 'W2 in 1 instead of 2 chunks', r(178.7), r(183.1), 's', '40 blocks'), (Q, 'one_pass', 'expert down, 32 rows', 2653, 3866, 'k', '53'), (Q, 'one_pass', 'expert down, 8 rows', 1160, 1056, 'k', '53'),
 (Q, 'fewer_barriers', 'set16_pair', 3344, 3193, 'k', '44'), (Q, 'fewer_barriers', 'hc_down_quad8', 2198, 2695, 'k', '46'),
 # really less to read or send
 (Q, 'less_work', 'compact draft head', 553, 346, 'k', '63'), (Q, 'less_work', 'empty rows skipped', r(1005), r(1028), 's', '68'), (D, 'less_work', 'O_b kept local instead of pushed', 567.90, 446.69, 'k', 'flow ob_local'),
 (H, 'less_work', 'gather with 16 roles', 36.00, 16.32, 'k', 'balance'), (H, 'less_work', 'engram split', 11924, 11825, 's', 'synth step9'), (D, 'less_work', 'sum tables six rows', 39420, 36290, 's', 'st16')]
out = [dict(model=m, kind=k, what=w, before=round(b, 4), after=round(a, 4), level='kernel' if l == 'k' else 'step', source=SRC[m]+s) for m, k, w, b, a, l, s in ROWS]
f = Path(__file__).resolve().parents[1]/'catalogs/OUTCOMES.json'; f.write_text('[\n'+',\n'.join(json.dumps(x) for x in out)+'\n]\n'); print(len(out), f)
