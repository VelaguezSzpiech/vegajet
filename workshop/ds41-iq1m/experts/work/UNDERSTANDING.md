# experts lane — round 1 understanding (2026-12-24)

State: worktree `/srv/dev/projects/ds41-iq1m/experts/src` on `iq1m/experts`, HEAD `a3daab9e`
(merged `iq1m/main` `db645b58`; no uncommitted files). Source vs `iq1m/main` is only the v5
FP16x2-residual `m6_f32` kernel, its proof and `check_iq_m6_isa.py` (diff stat: 5 files). No builds/cards this round.

## 1. Where my part sits in a draft verify step
- One step verifies 6 rows (1 real + 5 drafts) over 40 layers; every layer has 6 routed picks per row = 36 picks,
  mean 21.8 unique experts/layer (code 21.77, prose 21.86, p10 16, p90 27-28): `M6-ROOFLINE.md:6-12`.
- Gate/up format mix in IQ1_S: Q1_0 24 layers (coordinator's table kernel `vj_ds41_iq1m_q1_table.hip`), IQ1_S 14,
  IQ2_XS 2; gate==up in all layers (`M6-ROOFLINE.md:6`; `COMMON.md:525`).
- My kernel `GU_M6` (`ops/kernels/vj_ds41_iq1m_m6_f32.hip:1068`) is one launch per format/phase on the 22-ish
  unique expert tasks of a layer (fixed ABI `IqM6Task`, 36 rows max: `work/IFACE-6ROW.md:35-40`). It reads gate+up
  once per unique expert and writes `ea_f32[slot][inter]`; Down (`DOWN_M6`, xdown lane) consumes it.
- Step target 18 ms total; per-layer targets: experts reads+40 us (~93.6 us GU+Down), attn 50, flow 40, prefill 20
  (`PLAN-200.md:29-34,75-83`; `M6-ROOFLINE.md:16`). Current 6-row step is DERIVED ~35-36 ms (`COMMON.md:535`).
- Today IQ1_S GU is 253 us and IQ2_XS 258 us with the adopted v4 objects (`COMMON.md:517`); our worktree v5
  measures 242.08 us / 247.17 us for 22 experts serving 36 rows (`main/work/t64/xp5.log:144,165`), sorted m_rows
  descending (unsorted 264.55/269.81, same lines). Q1_0 table GU is 94.48 us on 22x36 (`main/work/t65/p_b2.log:130`).
- Weighted contribution of my 16 layers to a 40-layer step: (14*242 + 2*247)/40 = 97.1 us/layer avg (v5 numbers);
  at the ~40 us read floor it would be ~16 / 4.4 = 20.4 us/layer avg -> ~3.1 ms/step available here.

## 2. Measured blocks, lower bounds, arithmetic
- **Weight read floor (GU, 22 experts, 36 rows, inter 768):** 22 * 768 rows * 5120 * 2 matrices * 50 B/256 weights
  = 33,792,000 B = 33.8 MB per card. At sealed min 841.87 GB/s (`gate/math_engine/specs/hw/3x_mi50_gfx906.json:32`)
  = **40.1 us**; at 6 waves/SIMD HBM efficiency 0.95 (`...json:95-112`) ~42.2 us. Measured 242 us = 140 GB/s
  (`xp5.log:144`), 6.0x this floor. NOTE: `M6-ROOFLINE.md:16` lists 33.3 us; with its own 21.8 experts and 50 B/256
  the arithmetic gives 33.48 MB / 862 GB/s = 38.9 us (or 40.1 us at sealed min). That table entry looks wrong by ~17%.
- **CORRECTED Issue-slot budget (COMMON UPDATE 50; my earlier budget missed a loop level: n=20 hidden blocks, not3)**
  (`main/work/t64/x32v5/vj_ds41_iq1m_gu_m6_f32_iq1s.hsaco`, 22x36 mix, 96 WGs/task x 4 waves):
  VALU 16,121,088 (155.8 us); SALU 2,702,592 (26.1); VMEM 1,105,152 (10.7); WAIT 1,934,592 (18.7);
  LDS 2,960,640 (28.6 issue floor; with measured DS costs ~190 us); BAR 145,920 (1.4); ALL 24,969,984 =
  **241.3 us at 60 CU x 4 SIMD x 1 instr/4 cycles x 1.725 GHz = 103.5 G wave-instr/s**, matching measured
  242.3 us. Dot2 = 4,669,440 (matches the identity's ~4.4M). **The kernel is ALU/LDS bound, not wait bound**
  (fits UPDATE 50 and arm A no-gain / arm B slower). Memory bytes are not the limit (fixw 232.7).
- **ISA reason (why stalls):** per block in the hot loop v5 has 4 (m=1), 6 (m=2), 9 (m>=3 base) `s_waitcnt lgkmcnt(0)`
  plus `s_waitcnt vmcnt(...)` chains: m=1 inner 8 waits /54 VALU, m=2 10/82, m>=3 main 13/110, each extra row +2
  lgkmcnt waits/28 VALU; m>=3 also pays 2 `s_barrier` per 256-column block. The reads are serialized one-read-one-wait
  around `dot_f16x2_lds_pair` (`m6_f32.hip:807-825`) and `dot_raw_f16x2_lds` (:535-574) with `pin_f32` and
  `sched_barrier(0)` after each half; static `.text` has 93 waitcnt, 43 of them lgkmcnt(0).
- **Occupancy:** v5 object has 40 VGPR, 0 spills, SGPR 56, LDS 10,240 B (`readelf --notes`; group = 4 KiB LUT +
  6 KiB x_lds). 40 VGPR gives 6 waves/SIMD = 24 waves/CU; LDS allows floor(64/10)=6 WGs/CU = same 6 waves/SIMD.
  So the limit is dependency/latency waits (lgkmcnt after bpermute/ds_read, vmcnt, barriers), not occupancy or issue
  slots. Exact split between lgkmcnt/vmcnt/barrier still needs rocprof counters.

## 3. Dead ends and traps that touch me
- Sharing rows without LDS cache was catastrophic (m=1→m=2 +326 us, 346 MB/row L2; fixed by v4 cooperative LDS
  cache): `main/work/t61/xd2.log:121-126`; `work/M6-DIAGNOSIS.md`; `COMMON.md:507`.
- One-row slots were made default in UPDATE 34, then v4/v5 shared GU beat them for IQ1_S: 36 one-row hs50 GU
  271 us (`main/work/t64/xd5.log:114`) vs shared v4 253 / v5 242 (`COMMON.md:517`). `GU_M6S1` v5 is bad
  (418 us on 36 slots, `xp5.log:143`) and v4 (347) too: don't use it. Mixed launch gave no gain
  (`xd5.log:130`: mix_m1 242.82 vs desc 245.10).
- Sorting tasks descending by m_rows is worth ~22 us (v5 264.55 asc vs 242.08 desc, `xp5.log:144`); verify the
  real dispatcher does this.
- Single-FP16 activation (`f16a`) FAILS exactness on IQ1_S (7.145e-4 vs 5e-4; RTZ bias; even RTN fails IQ2 types
  ~5.2e-4): `work/M6-F16A-DIAGNOSIS.md:5,11-15`; withdrawn. Exact FP16x2 residual split is safe (2.2e-7).
- v5's forecast -80 us/layer was REFUTED: IQ1_S GU -11 us, Down regressed, IQ1_M/IQ2_S GU regressed
  (`COMMON.md:517`). Multiplying instructions 17→10 changed almost nothing; fixed weight/activation addresses and
  removing permutes changed <=5% at 36 experts (`COMMON.md:518`; `work/GU-LIMIT.md`).
- IQ1_S 81-sum trit table is closed: build cost ~270 of 485 us, gate/up 349 vs 269, down 343 vs 169
  (`COMMON.md:533`; `main/work/t65/s2.log:136`). Smaller pair-table (3^2=9) or half-symmetry table untested
  (`COMMON.md:524`).
- Trap: ROCm 6.4.1 miscompiles `bit_cast` of a vector element to scalar 0 — the old Down weight bug; always copy
  the lane first (`COMMON.md:28g`, `vj_ds41_iq1m_m1_f32.hip` comment in Down loop). Don't touch `m1_f32.hip`
  until coordinator reports hs50/hs51 timing (`COMMON.md:38`); unless needed for a proven m1 fix.
- Probe hygiene: 150 ms rest before every repetition; print timings after failures; never stop at first failure
  (`COMMON.md:473`, `work/M6-F16A-DIAGNOSIS.md`, `iq_m6_probe.cpp:444`).

## 4. Exact working commands
- Merge + gate: `cd /srv/dev/projects/ds41-iq1m/experts/src && git merge iq1m/main` (resolve manifest/gate tables;
  keep main's `q1_table.hip` entries, remove old `m1_f32.hip` q1_0 entries), then
  `python3 /srv/dev/projects/ds41-iq1m/gate/merge_gate.py /srv/dev/projects/ds41-iq1m/experts/src iq1m/main HEAD`.
- Iron Rule proof: `cd proofs/<slug> && /srv/dev/projects/ds41-iq1m/gate/math_engine/iron-rule ram-prove --model
  ds41_iq1m_tp3 --proposal p.json`; proof.json must store the rule's `baseline_us`/`forecast_us` within 1%
  (`gate/merge_gate.py` check). NOTE: ram-prove divides step_us by `rows`; a per-layer saving S over 40 layers
  at rows=6 moves `layer_overhead_us` by S and the proof forecast by S*40/6 us/token.
- Build + strict + compiler gate (one command for GU IQ1_S/IQ2_XS):
  `cd /srv/dev/projects/ds41-iq1m/experts/work && OUT=iq-m6-f32v6 nice -n19 bash build_m6.sh gu 19 17`
  (build_m6.sh:31-62 runs hipcc `--genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17
  -DVJ_IQ_TYPE=.. -DVJ_IQ_OP=..`, clang-offload-bundler, `check_iq_m6_isa.py gu`, `tools/vj_strict_gate.py
  --max-vgpr 40 --gate-bin-dir $W/bin --src ops/kernels/vj_ds41_iq1m_m6_f32.hip --kernarg-map ...`,
  and `gate/math_engine/tools/iron_rule_compiler_gate.py --hw .../3x_mi50_gfx906.json --hsaco ... --proposal
  build/<sym>.compiler.json --actual-block 256`). CPU exactness: `nice -n19 bash cpu_m6.sh` (15 objects,
  ASan/UBSan vs ggml; build_m6.sh:3 sets ROCM 6.4.1, `work/bin` holds `vj_hsaco_gate`/`vj_isa_scan`).
- Changed-object proof vs old folder: `python3 -B ../../gate/prove_objects.py NEW OLD
  ../../experts/src/proofs/<slug>/p.json SYMBOL=GRID ...` (`gate/prove_objects.py:3`; needs
  `ram_proposal={model,proposal}` and exact baseline/grid). Card request line goes in `work/CARD.md` or
  `work/TRIALS.md`: commit, folder with 3-col SHA256SUMS `"hash size name"`, exact command, expected us, decision:
  `cd /srv/dev/projects/ds41-iq1m/experts/work && M6_BASE=/srv/dev/projects/ds41-iq1m/main/work/hs50 ./iq_m6_probe
  --tp3 <folder> && M6_BASE=... ./iq_m6_probe --tp3-diag <folder>`.
- Commit trailer for hot-path changes: `Proof: <slug>` (or `Proof: none <reason>` with >10 chars); `COMMON.md:46` rules.

## 5. Plan (best ideas first, with forecast and refutation)
1. **Kill the one-read-one-wait chain in GU_M6 (exact FP32, v6)** — biggest lever, directly from UPDATE 45's
   lesson (143→90 us when 16 LDS reads issued before adds, `COMMON.md:531-532`). Decode gate+up together
   (issue all 10 bpermutes + 2 ds_read_u16 before first wait), load x_hi and x_lo (and 2 rows for m=2) into registers
   before the dot2 chain, remove `pin_f32`/`sched_barrier(0)` spam from `dot_f16x2_lds_pair`/`dot_raw_f16x2_lds`,
   keep the same ABI and FP16x2 residual arithmetic. Try `__launch_bounds__(256,6)` (<=40 VGPR) first; only go
   tiled (<=64 VGPR, 4 waves/SIMD) if LDS/occupancy math and a card test show it wins (current 10 KiB LDS already
   limits to 6 WGs/CU, 64 VGPR would cap 4 waves/SIMD, so expect a residency trade-off).
   Forecast: measured 242/247 us; ratio x0.63 from the Q1_0 batch lesson → ~150/155 us, saving ~90 us/layer on
   IQ1_S and ~92 on IQ2_XS -> avg over 40 layers ~36 us/layer. Refuted if card 22x36 IQ1_S > 220 us (<~22 us
   saved), any relL2 >=1e-6 vs ggml CPU check, spills/scratch>0, or VGPR/LDS drops waves and regresses.
   Proof baseline still to fix with coordinator (see 6): price only the v6 delta vs v5 GU, don't double-count
   the 253→242 v5 selection.
2. **Dispatcher check (free if missing):** confirm astra/flow sorts tasks m_rows descending and uses shared
   `GU_M6` (not `GU_M6S1`) for IQ1_S/IQ2_XS; if not, request via INBOX (up to 22 us/layer launch saving,
   `xp5.log:144`). Refuted if already sorted (zero delta).
3. **Price Q8-activation / int8-dot4 only as an option (UPDATE 41, `COMMON.md:508-509`):** from the ISA budget,
   v_dot2 is only 755,712 dynamic instructions = 7.3 us of the 34.3 us VALU floor (21%); decode/unpack is ~27 us
   of VALU floor. Swapping dot2 for v_dot4 cuts at most ~3.7 us of issue floor and leaves the 4.5x wait gap
   untouched; it is also lossy and needs measured KL/top-1 on >=4096 tokens before it can be an option. Only
   revisit after v6 if card counters show VALU issue is actually saturated, and pair it with a cheaper decode.
4. **If v6 leaves wait-bound stalls:** then a smaller IQ1_S lookup table (pair-of-trits 9 sums per 2 inputs, or
   half-symmetry 81→? sums) is the next *untested* structure, but price build cost (9 stores/2 inputs = 4.5/input
   vs failed 20.25/input) and extra scalar LDS reads per weight before coding. Forecast/refutation not set until
   v6 ISA and counters are read.

## 6. Unclear or looks wrong
- Prompt says "about 253 us" (adopted main is v4, `COMMON.md:517`); my worktree has v5 at 242/247 (`xp5.log:144,165`)
  and `iq1m/main` still has v4. Need coordinator confirm which object set is the base for the next proof and whether
  the 11 us v5 GU win for IQ1_S/IQ2_XS is credited separately (else proof double-counts).
- `proofs/iq-m6-f32v5/proof.json:3-4,40` still records a PROVED -80 us forecast that the card refuted
  (`COMMON.md:517`). Per RULES-PROMPT rule 2 the model must be corrected/recorded before the next attempt; I will
  add the correction in NOTES/PROOF before any v6 proof, without editing sealed gates.
- `M6-ROOFLINE.md:16` read-floor 33.3 us doesn't match its own byte arithmetic (~38.9-40.1 us; see section 2).
- ISA budget wording "per work group times 2112 WGs" is ambiguous: a WG has 4 waves; my table counts wave-instructions
  x384 waves/task (=96 WGs x4) and gets ALL 53.7 us. Confirm that matches the intended denominator.
- Exact stall cause (lgkmcnt vs vmcnt vs barriers) is not distinguishable from logs; rocprof counters are needed.
- `work/IFACE-6ROW.md:7` still calls one-row slots the UPDATE-34 default and `:28` says Q1_0 is owned by iq1s;
  both are stale vs COMMON 41-46 (shared GU wins for IQ1_S; coordinator owns Q1_0 now). Also ownership overlap:
  `m6_f32.hip` contains both GU and DOWN, but xdown owns Down; need clear division for object patches (v5 Down
  regressed and coordinator kept v4 Down).
- Q1_0 six-row GU is 94.5 us vs one-row table 90.5 us on 36 slots (`p_b2.log:126,130`): coordinator may prefer
  the one-row Q1_0 kernel for the step; check before relying on 6-row Q1_0.

## Round 25/26 addendum
- Corrected v5 (x32v5) baseline: 22x38 IQ1_S GU desc 242.4 us; static loop bodies 91 instr (m1 block) and 123 (m2 block),
  decode shared over all m_rows; LDS10 KiB, 40 VGPR, 6 waves.
- All v7 columns and follow-ups refuted (best correct 264.7 us, +9% vs v5; split gate/up card verify FAIL 1.286 with CPU
  pass). See NOTES.md / TRIALS.md / proofs/iq-m6-cols-v7/PROOF.md RESULT. Waiting coordinator answer on loop-level counts.
