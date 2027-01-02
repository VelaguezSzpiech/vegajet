# dshead trials
round 5 | dshead-head13 | /srv/dev/projects/ds41-iq1m/dshead/work/cards/dshead-head13.log | norm 12.4 us, topk 66.4 us exact, base q5k 564.9 us, chain pass 89 us b32 / fallback 177 us/row b60, tokens+forced fallback PASS
round 5 | dshead-head14 | cards/dshead-head14.log | norm 12.3, topk 63.8/66.4 exact, base 564.7, chain pass66.3(b32)/fallback211(b60)/1-in-5 union 273, tokens+5x fallback PASS
round 5 | CPU fallback_rates.py | in_code1 0/480, in_prose1 10/480(2.08%; live3/260=1.15%), in 0/40; prose per pos all 0,1,3,3,3
round 5 | dshead-kfd4 | cards/dshead-kfd4.log | 3-card BAR0 chain PASS: tokens=CPU full argmax on all ranks, fallbacks normal 0/0/0 forced 5/5/5, evicted0
round 5 | dshead-kfd5 | cards/dshead-kfd5.log | integrated norm+q5k+topk+chain one submit_group PASS all ranks, tokens=CPU full argmax, evicted0
round 5 | dshead-kfd6 | cards/dshead-kfd6.log | 3-card chain draft median 211 us (b32; one-card 66 us), tokens PASS, evicted0
round 6 | dshead-filter6 | /srv/dev/projects/ds41-iq1m/dshead/work/cards/dshead-filter6.log | exact top256+ties PASS, exact_cand_rel 3.15e-7, bound max ratio0.0274, counts 273/268/273/277/272; quant 11.4, approx327.9, sel38.8, cand15.9, exact43.4, topk9.3 = total430.5us vs old base+topk607us
round 6 | dshead-filter7 | pending | branchless staging approx text3456B; blocks sweep
round 8 | dshead-filter8 | /srv/dev/projects/ds41-iq1m/dshead/work/cards/dshead-filter8.log | b128 LDS staging: approx 305.66 us (330.19 before), total 409.78 (433.10) vs old 607.40; bound/counts/exact/top256/chain PASS
round 8 | dshead-kfd8 | /srv/dev/projects/ds41-iq1m/dshead/work/cards/dshead-kfd8.log | 3-card chain PASS normal 0/0/0 forced 5/5/5; chain3 b48 216.4 us; pipeline counts 257..263, flags0; grouped 8-kernel small-rows 377.08 us; pipe CPU ref bug found (hk_row_dot group), fix pending rerun
round 9 | dshead-filter9 | pending | approx9: 257->234 instr, 52 VGPR; forecast 275 us
round 9 | dshead-filter9 | /srv/dev/projects/ds41-iq1m/dshead/work/cards/dshead-filter9.log | approx 299.64 us (305.66 before), total 402.72 (409.78) vs old 606.17; parity PASS; issue cut only -6 us -> LDS/latency bound
round 9 | dshead-kfd9 | pending (gpuq HOLD EBUSY at 20:22) | exact_bias_m5 row exact chain, 17 kernels; strict+compiler gates 11/11 PASS
round 10 | dshead-filter10 | /srv/dev/projects/ds41-iq1m/dshead/work/cards/dshead-filter10.log | double-buffer x staging: approx 289.08 us (299.64), total 389.37 (402.72) vs old 606.23; parity PASS; forecast 270 off +7%, barrier -10.6us
round 10 | dshead-filter11 | pending | exact_cand2 barrier-free 32-lane: gates PASS, forecast 40.9->14us total->375
round 10 | dshead-kfd10 | pending | 17-kernel exact_bias+row chain pipeline, gates PASS
round 10 | dshead-filter12 | /srv/dev/projects/ds41-iq1m/dshead/work/cards/dshead-filter12.log | skipemit sel 24.32 us (38.73), exactcand2 42.81 REFUTED (+1.9); total 374.63; parity PASS
round 10 | dshead-filter13 | /srv/dev/projects/ds41-iq1m/dshead/work/cards/dshead-filter13.log | ran stale probe (pad=0): sel 38.61, total 392.26; no decision
round 10 | dshead-filter14 | pending | skipemit only with rebuilt probe (obj_skip)
round 10 | dshead-filter14 | canceled in queue | skipemit only (obj_skip probe rebuilt); skipemit confirmed filter12
round 10 | dshead-kfd10 | /srv/dev/projects/ds41-iq1m/dshead/work/cards/dshead-kfd10.log | OLD 8-kernel probe binary vs new hsaco -> mismatch; not a result
round 10 | dshead-kfd11 | /srv/dev/projects/ds41-iq1m/dshead/work/cards/dshead-kfd11.log | launch refused: card 0 VRAM not drained (<512MiB) by previous main job; not a result
round 10 | dshead-kfd12 | canceled | 17-kernel exact_bias pipeline queued behind main cap315/astra; rerun next round
round 11 | dshead-filter15 | /srv/dev/projects/ds41-iq1m/dshead/work/cards/dshead-filter15.log | v13: glc+slc approx 376.26 REFUTED (+87), exact_cand db 40.93 NO GAIN; skipemit sel25.10; parity PASS
round 11 | dshead-kfd13 | /srv/dev/projects/ds41-iq1m/dshead/work/cards/dshead-kfd13.log | 17-kernel ran; probe tolerance too tight on topk values; debug led to kfd14
round 11 | dshead-kfd14 | /srv/dev/projects/ds41-iq1m/dshead/work/cards/dshead-kfd14.log | tokens exact all rows/ranks, flags0, evicted0; direct chain PASS; exact_bias check max_abs1.27 (FP32 vs double); kfd15 queued
round 11 | dshead-kfd15 | canceled in queue (repeatedly requeued behind 10+ jobs) | final PASS log + exact_bias/chain_row timing arms next round
round 12 | dshead-filter16 | cards/dshead-filter16.log | exact_bias v2 row0 17.22us (42.5 before), rel 4.09e-7 PASS; clean filter total 379.64us (approx 291.15, sel 24.72, tail 92.69), old 607.14
round 12 | dshead-headreal1/2 | pending | Tp3Head real S output.weight + draft pack, 96 anchors code1/prose1 ids vs dspark_ref + conf vs torch; AUDIT PASS CPU 651 checks
round 13 | dshead-filter17 | cards/dshead-filter17.log | old path PASS: approx 284.61us, total371.26, exact_bias 17.03, chain PASS; r2 FAIL correctness (wave bug) + SLOWER 328.12 vs 284.61; refuted, model corrected (load-request bytes 640->768/row)
round 13 | dshead-filter18 | cards/dshead-filter18.log | canceled in queue after r2 design refuted; no result
round 13 | dshead-headreal2 | cards/dshead-headreal2.log | FAIL harness: head_real did not load vj_kfd_base (kfd_memcpy_u32 for upload); fixed in work/head_real/head_real.cpp, not requeued per lead cldraft
round 13 | dshead-filter19 | cards/dshead-filter19.log | packed Q5_K approx exact PASS (bound0.179, top256 PASS) but SLOWER 332.31 vs raw 290.51 same process; refuted; issue-bound model (raw loop236 instr->245.7us floor vs284; packed280->291.5 vs332)
round 17 | (pending) dshead-filter20b | held by gpuq queue pause | packed Q5_K head kernels parity/timing (aic5968f object); no -c
round 17 | (pending) dshead-filter21 | held by gpuq queue pause | exact_bias split8 raw+packed parity/timing + packed parity; no -c
round 17 | dshead-filter21 | cards/dshead-filter21.log | packed PASS (crow0, exact_bias0, filter_packed exact/top256 PASS, approx_packed294.25 vs raw284.14); exact_bias8 raw17.42 vs v2 16.92 REFUTED (+0.5); packed8 16.45
round 17 | (pending/canceled) dshead-filter20b | cards/dshead-filter20b.log | canceled own waiter after filter21 covered packed parity
round 17 | (queued) dshead-filter22 | cards/dshead-filter22.log | packed header decode -13 instr loop235<raw236, parity/timing; forecast 294.25->284
round 17 | dshead-filter22 | cards/dshead-filter22.log | packed header shift PASS: approx_packed 287.38us vs raw284.05 (+1.17%, -6.87 vs prior294.25); all parity/bound/top256 PASS
round 18 | dshead handover | UPDATE 100 ended lane 00:25; new interval chain kernel+proof+CPU+gates committed, not card-run; handover top of NOTES.md.
round 18 | cldraft draft2 (real head af8f5bde in loop) | cldraft/work/cards/draft2.log | code1 SPEC-EQUAL 96/96 PASS, 4.130 tok/step, 11.914 ms/token=83.9 tok/s (plain 44.8); draft wait 2385 us vs body 1782 -> head+submit ~603 us; prose stopped at commit contiguity check.
round 18 | draft-head-interval-chain | proofs/draft-head-interval-chain | CPU probe work/cpu_iv.log PASS (interval fold 2000 trials cert552 fb1448); strict gate work/gate_iv_strict.log PASS chain_iv 61V/70S/1148 LDS/0 spill/11240 B; compiler gate VERIFIED_1TO1 work/gate_iv_compiler.log; hsaco sha 1bdfe220b5a8574d7c85c3d8709fc7d4f6c6a0e459b898bd6bd413c099bfb613; card pending (lane ended).
