# CSA lane understanding (2026-12-24)

## What this lane owns
- M=6 feedback attention kernel `ops/kernels/vj_ds41_iq1m_csa_m6_f32.hip`: union dedup (12.2 us) + CSA kernel `vj_ds41_iq1m_csa_m6_f32` generic / `_t3` M=6 branch-free specialization with cached forward RoPE trig. ABI `CsaM6Args` 168 B, grid x=heads*N*256 workitems, block256, N in {1,4,8,16}.
- Long-context index kernels `ops/kernels/vj_ds41_iq1m_wave_score_m6.hip`: `wave_score_m6` FP32, `wave_score_mx4_m6` MX4 int8 (256 keys/WG, 4 waves/block), `idx_select_m6` (16K 154 us,4K 31.9 us), radix hist/digit/count/emit (262K flags0 214 us, flags1 269 us).

## Measured card baseline (card 0/1/2 same hardware, probe rank0, M=6, 24 heads, nwin=133, union ncmp=661, pos2000, rest150ms before each rep)
- Working t3 rope-cache (`47deaa72`, hs_cand3): union 12.2; union+csa N=8 rope=1 **111.20 us/layer** (rope0 107.5), N=1 282.1/279.5, N=4 119.2, N=16 121.7. relL2 vs FP64 <=4.66e-7; deterministic; 57 VGPR 74 SGPR 14336 LDS 0 spill 11888 B text.
- wave_score_mx4 prefetch (`8e54850e`): 16K 107.68, 64K 242.81, 256K 705.43 us/site; exact bits vs M=1.

## Limiter analysis (UPDATE 50 cost table)
- CSA t3: 38,112 row-evals/layer, each 3 tokens x8 dims/lane, 6 ds_read_b128 Q reads (~1434 cyc/wave), 18 DPP, 24 dot fma_mix, 24 V update fma, E2M1/E4M3 decode, softmax on lanes0..2 only (2 exp/lane).
  Weighted floors: ALU executed ~55 us (static64.4), LDS 17.9 us, measured body99 us => 55-65% ALU issue efficiency due to dependent chains/waits at 4 waves/SIMD. Occupancy cap: LDS14336 ->4 WG/CU=16 waves=4/SIMD; VGPR57 also4.
- Splitting blocks to 128 threads (t3g) did NOT raise SIMD wave distribution: 768 waves over240 SIMD units=3.2 avg, ceil=4 already. Card confirmed +16 us slower. Reverted.
- wave_score_mx4: LDS Q reads dominate: 8 ds_read_b128 per head-token x192 head-tokens/wave x1024 waves @64K => LDS floor~142 us of242; sdot ALU floor~66. Per-block Q FP32 re-read+quant is ~50MB L2 reads@64K (200MB@256K) duplicated over 256/1024 blocks; prepacking Q once is the next structural lever.

## Traps learned
- One-card lease: `ram::check_eviction(path, GPUQ_CARDS count)`; probe gate object `core_hsaco_gate.cpp.o` must be rebuilt from src + current work/gen/generated/hsaco_gates.inc whenever gate table adds symbols, not only bin/vj_hsaco_gate.
- card.sh -c 1 with VJ_GPU_DEVICES unset on one-card lease picks physical wrong card; use -c 1/-c 2 and current main gpu_select; two programs in one lease need `sleep 2-3` between.
- launch_bounds(128,8) told compiler desired occupancy8 waves/SIMD and spilled156B at32 VGPR; (128,4) gave63 VGPR 0 spill.
- Compiler gate: when LDS increases above baseline, omit --baseline-hsaco and use explicit constraint compiler json + ram_proposal; ram proposal must contain refuted_if or compiler gate rejects contract.

## Update after packed-index trial (39cb9678)
- mx4p (prepacked q pass image copied to lds.q) verified bit-exact and measured 64K 244.46->209.76 us/site (-34.7), 256K 704->656 (-47.8), 16K 107.7->97.8. Pack kernel bit-exact, 10.3 us/call (launch-dominated). Net at64K -24.4 us/site (-4.9 us/layer at 8 sites); threshold n>~16K; fuse pack into q_prep to remove launch/fp32 buffer next.

## Round 3 update (5d4b716f)
- CSA t3 window E4M3 decode via 1 KiB LDS LUT saves 3.31 us/layer (N8 rope1 111.31->108.00); LDS15360 still 4WG/CU; scale-after-DPP refuted (lane-varying kv_scale cannot leave pre-DPP multiplication).
- Index: fused prep_pack 12.56us/call vs old prep12.2+pack10.65 saves10.3us/site; mx4p64K 209us with full prep+mx4p221.6 vs old prep+mx4 258.7 (-37us/site, -7.4us/layer @8sites/40layers). Packed path now wins from ~2048 tokens. q_out must be separate 2*14208B buffer; mx4p reads weights from weight_ptr, copies864 U4/pass.

## Round 3 final (7c2e2067)
- Accepted: 5d4b716f (t3 LUT+prep_pack: N8 m6 111.31->108.00, full index path 258.7->221.6us/site@64K); 7c2e2067 (mx4s scalar q_sc/weights: 64K208.3->197.6, 256K654->585us/site; bit-exact). Refuted: scale-after-DPP (lane-varying kv_scale; relL2 .37), mx4g global loads (1.92x slower), earlier t3g (+16us).
- UPDATE56 m=1 baseline generic CSA: union+csa 52.45us/layer at N8 rope1 (M6 108.0). Next structural item for raw one-row: dedicated M=1 kernel (one accumulator, branch-free, LUT, all-active union loop, 1-token rope cache).

## Round 4 (7cd5fe5b)
- Dedicated M1 CSA: union+csa M=1 N8 rope1 52.45->44.45 us/layer (-8.0), 45 VGPR/7536 LDS, relL2 <=2.37e-7. Union alone 7.24; body ~37us =253 cyc/row vs ~118 ALU floor. Pair-row trial only -2.2us (44.33->42.14) and VGPR58; refuted/reverted.
- M=6 t3 108.0us/layer; mx4s index 64K197.6,256K585.4 us/site bit-exact (7c2e2067).
