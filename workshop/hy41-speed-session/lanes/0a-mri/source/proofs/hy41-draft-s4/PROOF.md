# Whole draft step: fused S4 split-column products

Current base whole10 MEASURED tail3 3255.4 us short / 3975.5 long. Product chain short 1485.2 us (mm7l8p
1040.8 + mm7l 287.8 + mm1l8 156.6), floor weights/bytes ~?; let's see.
S4 fused: program reserves reusable scratch partial+counter area (max 6144 rows M7 =688KB, counters per
64-row block), sets each DenseSeg.d; kernel grid=groups*4, block256, four column-part WGs per block write
partial[part][m][row]; each thread __threadfence before atomicAdd counter; last WG reduces p0..p3 in fixed
order into y and resets counter to0. Strict gate mm7lS4 VGPR62 SGPR22 LDS7172 0 scratch, mm1lS4 32/22/1028.
CPU emulator outputs relL2 <=1.92e-7/3.82e-7 vs double, counters zero; simulator new version 8a40d2d72d96:
mm7l8p70.77 -> mm7lS4 55.77 us = -21.2% (204us on mlp shape). Forecast whole short chain: -315 us
(1485.2*21.2%), step 3255 -> 2940 us; impact claimed 300 us (layers20 x 15). Refuted if <200 us faster at pos1/2 or verify fails.

BUG FIX (whole13 card correctness fail): first S4 version put each segment's atomic counter inside the reused partial area
at s.d + partial_bytes; a following product with smaller partials had its counter inside the previous product's partial
floats, so counters were nonzero and the last-WG reduction never ran (tokens 0/3, hidden relL2 1.32; card timing
3017.6 us short /3736.2 long was invalid). Fix: dedicated counter area after the max partial span (32 KiB), unique
counter per (op,segment) passed in DenseSeg.rows_per_group/act (64-bit address); counters start zero and last WG resets
its own. CPU test_l15 outputs relL2 <=3.82e-7 and counters zero; program10 scratch 3.49MB PASS; addrcheck13 PASS;
simulator new version mm7l8p70.77 vs mm7lS4 55.55 us (-21.5%).
