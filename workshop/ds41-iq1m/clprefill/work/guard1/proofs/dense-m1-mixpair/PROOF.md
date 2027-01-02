# Independent rank-zero M1 work in the same grid

Before code: sealed ram-prove PROVED 6233.274 → 5857.274 us (modelled subset, not step timing). MEASURED exclusive mix 737.5/933.8 us at 16/1200, dense 4679/4767. DERIVED 80 fewer launches x 4.7 us = 376 us per step at either position, no M6 change. Credit once only; no extra overlap, byte reduction or credit from the smaller state kernel. Not additive with CSA overlap, prepmix or pushmix. `csa-overlap-v1` and `stp4` find little overlap on one AQL queue. Unlike changing fence scopes, use one launch per pair, not two. No changes to the loader or multi-card protocol.

Rank 0 already has the streams and 40 x2 partials after post_y. The attention mix writes coefficients[0] needed only after O_B; the FFN mix writes coefficients[1] needed only after shared and routed work. Move them to QA/KV and shared GU respectively. Dense inputs and outputs are disjoint from streams, coefficients, dot and counter storage. No modification to Q_B/O_A/O_B or peer grids. Only contiguous paired QA/KV, 120-group M1 partitions. First 60 groups perform state_mix_m1; next 120 do the original dense work. All 320 threads reach each group barrier. The fifth mix wave does no useful loads or stores. At most 3 groups per CU needed (15 waves). Reuse the last-group arrival reduction, never spin on unscheduled groups.

Price: unchanged 9,748,480 B QA/KV + 5,406,720 B GU + 2 x 1,966,080 B HC weights = 19,087,360 B, 22.67 us at peak, excluding hot activations. Dense loop floors: 9,175,040 Q8 conversions and FMAs each, 7,864,320 Q5 weights at ~75 vector instructions/16, HC 2 x 491,520 FMAs plus reduction and 20 Sinkhorn iterations. At least 286,720 + ~576,000 + 15,360 wave instructions. Pair can lose if the last-group tail, contention or cold text grows. Require strict and compiler gates, same bits including coefficients, clean counters, interleaved comparison against the same separate state_mix_m1, then whole-step validation before promotion.

## Offline handoff, UPDATE 100 — NOT run on a card

Isolated checkout generated from 5de530b8 with make.py. CPU PASS (`clkern/work/pair/cpu.log`) three real layers 0/7/21: dense pre-activation products vs GGML FP64 relL2 9.15e-8..1.38e-7. SIMT mix with guard pages: 256 forward vs 320 reversed twice bitwise, counter reset. Dense groups use block index minus 60, cover 1792 or 768 rows once, ≤15×20 or 7×40 partial floats per group. Dry reads complete fixture and three modules; empty fixture refused. Direct HIP; no KFD helper. Manifest-built mixpair SHA256 48120715c71673a24295aac001ee51bb0652873a2df84b4eeb5fac5b6769205f. Strict PASS 51 VGPR, 4232 B LDS, scratch 0, 5124/4508 B GU/QA. All five compiler contracts VERIFIED_1TO1, candidate caps 15 waves/CU. Baseline modules dense_row1 and state. No engine wiring or loader changes. Future GPU comparison must still check full fused output bits, counters and timing; no speed credit yet.

## Card result: PASS and faster (mixpair1, card 0, 25-12 00:40)
Standalone probe (`clkern/work/pair/probe --gpu in.bin mod`, three real rank
slices layers 0/7/21, alternating arms 150 ms rests):
`PASS all dense outputs and coefficients bitwise, counters reset`.
MEASURED pair_us arm0 (separate state_mix+q8_row1 + state_mix+gu_row1) median
51.24 us vs arm1 (co-dispatch mixpair_qa + mixpair_gu) median 40.15 us:
-11.09 us/layer (forecast 9.4 us/layer = 376 us/step; measured 40x11.09 =
443.6 us/step; measured history expected 331 us). All bits identical to the
separate kernels including HC coefficients, counters reset every arm.
Log dsdense/work/cards/mixpair1.log. Ready for clmega whole-step combined run.
