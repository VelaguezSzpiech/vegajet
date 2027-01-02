# Lane pre3: whole prefill at 1500 tok/s, starting from the work itself (branch hy41/pre3)
State 2026-12-25, paused by the coordinator (BUDGET.md), nothing running, no card job, nothing READY.

## Account (src/tools/hy41_pre3_account.py, output account.log), us per token, busiest card
- TODAY 128 rows, MEASURED kernels (prefill/work/cards/v7-128-c0.log) x layers: dense Q8 794, experts 707, attention core 241, sites 137, router 125, plan/gather/act 55 = 2059 = 486 tok/s. NOT in it: exchange (DERIVED 397 on the x8 card), Engram, layer 0 FFN, head.
- WORK, DERIVED: 4543 M multiply-adds per token on card 0 = 686 us at the FP32 peak; small matrices split by rows: 4039 M = 610 us. Experts 234, gate 94, out 94, attention core 56, q_b 31.
- WEIGHT BYTES, each used weight read once per batch: 145 us at 128 rows, 88 at 256, 45 at 512 (runs beside the arithmetic, not on top).
- PCIe, x8 card: today 397; without cell numbers 298; sum by thirds and thirds back 199. Must run beside the products.
- DESIGN at 512 rows (ESTIMATE: sites and launches 45 us, exchange fully hidden, layer 41 only for the last token): FP32 at 100 % busy 1382 tok/s; 24-bit digits at 100 % busy 1664, at 85 % busy 1430. So 1500 needs about 90 % busy vector units AND everything else hidden. No margin.

## Decided
- Tokens grouped by expert: already in plan_v2 (tiles of 8, 4, 2, 1). More rows is what helps: 77 % of the pairs in tiles of 8 at 128 rows, 93 % at 512 (prefill/work/FORECAST.md).
- Layer pipeline over the cards: DROPPED on paper. Decode needs every layer cut in three; 8 GiB free per card do not hold a second arrangement; moving about 15 GiB per card takes over 2 s each way on x8. It saves no products beyond the split by rows.
- Fewer digits where the numbers are small: REFUTED on real activations (py/digits.py, digits.log, 11 tokens, 8 layers, 8 dense matrices, error model, not a model run). At 5e-7 per product at most 1 % of the tiles fit in 16 bits; averages are 19.4 to 23.2 bits. Experts not tested.
- 20 bits for attn_gate (it would fit there in most tiles) brings nothing: v_dot8 with 4-bit digits needs two operations where v_dot4 needs one.
- Strassen, one level, FP32 dense: paper only, about 9 % fewer operations, same as the 24-bit digits; cannot be combined with them (each 32 columns have their own scale). Not pursued.

## In work: dense kernel with lane = token (ops/kernels/vj_hy41_pre3_gemm.hip, probe tools/hy41_pre3_gemm_probe.cpp)
64 tokens x 32 rows x 32 columns per tile; packed weight bytes through scalar registers, digits of x in vector registers. 29 vector operations per 32 multiply-adds (0.91), a third of the scalar loads of a form with x in scalar registers.
COMPILES ONLY. First build: 103 VGPR, 358 SGPR spills (limits 64 and 0), so not usable. No simulation, no value check yet; the probe was never compiled.
Next: 1. addresses as running pointers (they are all computed up front now, probably the cause of the spills, not checked in the object); 2. at most 64 VGPR, 0 spills; 3. probe in the simulator, same version for pq's f32 and dot4 streams and mine; stop this kernel if it is not clearly faster; 4. experts: 24-bit digits with the whole-number scales of the 256 blocks (0.93 operations per multiply-add against 1.25, DERIVED), accuracy first; 5. ask pq (INBOX) to take the forms into its whole-model run.
Build: S=/srv/dev/projects/hy41-flash/pre3/src O=/srv/dev-bulk/builds/hy41/pre3 prefill/work/build.sh ops/kernels/vj_hy41_pre3_gemm.hip
