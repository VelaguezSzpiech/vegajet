# Pre-shifted signed half4 offsets, M6 Down only

## REFUTED — offsets3, card 0

After two queue refusals before grant, 20 alternating pairs on real layer-7 weights, 22 experts and 36 slots, produced bit-identical M6 outputs. MEASURED old 134.297 us [134.274,134.365], new 136.319 [136.285,136.415], median paired saving **−2.062 us** against +12.572 forecast. DERIVED ×26 = −53.612 us, not a whole-step result. The inner-loop bank-service model did not predict elapsed time even with four fewer VALU instructions per loop. It omitted overlap, dependency waits and table initialization. Credit further bank-only rewrites at zero absent measured critical-path evidence. No promotion; temporary gate entry removed.

## Offline receipt (not a speed measurement)

UPDATE 110: merged mega6 f174b892 (M6 33.849 ms at 1200, 26 IQ1_S Down launches). Its baseline Down object is byte-identical to m5 (`948b66062d684def1bee191ac96e0307a55e9aa252b4e4987f3bc2e7518c507f`). No change to the original forecast. The standalone object `68e140ab76f86c310e4a38eb3f271dcafa41793394ac3956ac8c8fea076b41cc` passed strict and compiler gates: 40 VGPR, 63 SGPR, 9872 B LDS, 5012 B code, zero scratch. Inner VALU counts 46/64/82 vs 50/68/86. The GPU guard refused admission before offsets1; no timing.

To reproduce from src (set `OUT` to a private scratch directory and `FIXTURE` to the 48-shard layer-7 dump):

```sh
patch --silent -o "$OUT/down.hip" ops/kernels/vj_ds41_iq1m_down6_iq1s.hip <proofs/iq1-down-offsets/down.patch
nice -n19 g++ -O1 -mfma -ffp-contract=off -std=c++17 -I. -Iinclude -I"$OUT" -fsanitize=address,undefined -no-pie proofs/iq1-down-offsets/replay.cpp -o "$OUT/replay"
"$OUT/replay" "$FIXTURE"
"$OUT/replay" "$FIXTURE" --corrupt  # must exit 1
```

CPU: 64,512 weighted coordinates bit-identical against independent direct GGML decoding (synthetic activations; multiplicities 1..6; four sampled workgroups per shard; 4/40/4 real shards of width 512/768/1024). Swapping the two signed zero-trit patterns fails at shard 0 row 0. Truncation exits 2. Separately, `tests/test_iq1_down_probe.cpp` validates the actual 22-expert, 36-slot, 768-wide standalone shape. That shape alone is intended for timing. No production dispatch yet.

## Original screen

MEASURED mega5-p16 arm 0 file layout 30.269 ms. Last exclusive IQ1_S Down 3.391/3.513 ms at 16/1200 (older trace); mega5-long heat stop not a grade. No change to RAM, placement, order or formats. Iron Rule generic overhead normalization, not an S302 RAM forecast.

v11 maps 4 trits to 8 bits, leaving only nine of sixteen bank pairs accessible. Instead enumerate in radix three, use an 8192 B dword grid containing both byte offsets, and place the second delta at +648 bytes (81 entries). LDS including tacc 9872 B before allocation rounding. Keep v11 grid 320 x 256, unmodified shared triple/pair/single schedule and delta inside every coefficient. xdown v13 used a u16 dictionary, different grid and separate M1 path; shared 146.4→185.02 us. Do not copy its scheduling or count its singleton result as a gain. This is a risk, not proof of speed.

DERIVED: replay 128 B turns, repeated words broadcast, maximum distinct addresses per bank. For ops1.cpp addresses `h=(uint32_t(t*2654435761)>>7)` with t=0..255, u16_rand512, b32_rand2k and b128_rand give 6/4/16 turns vs MEASURED 6.07/4.06/16.09 cycles in main/work/cards/ops1.log. No random b64 timing; check this model against the actual trial. `g++ -O2 -std=c++17 -I. -Iinclude tools/iq1_down_banks.cpp -o ../work/joint/banks`, run on clunlock/work/lut/experts_l7.bin. Old/new LDS cycles per loop = 2 row fields × 2 half waves × (grid+both half4) = 78.077324/56.597576. m5 body counts from llvm-objdump-18 at 3580..3744, 3118..3388, 2a70..2d80 respectively. Hold VALU fixed pending compiler check. With V=1.07 × (50,68,86), compute sum of [max(old,V)−max(new,V)] × (76352,22949,21650)/200 × 1280 waves × 3 blocks /103500 = 304.236+22.637+0 us. Counts from held-out prose, normalized to 768-wide resident tasks. Total 326.873 us M6. Service difference only; dependency waits, initialization, other instructions and routing can hide it. Reject before card if built VALU raises the floor enough to miss the gate or if occupancy drops. Negative controls: truncated fixture, shifted index, sign inversion.
