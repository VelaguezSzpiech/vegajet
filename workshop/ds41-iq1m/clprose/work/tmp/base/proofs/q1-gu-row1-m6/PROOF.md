# Proof `q1-gu-row1-m6`: Single-launch Q1_0 one-row Gate+Up over all flat 36 tasks (m=6)

## Exactness hold against the file-layout control

`gu1q` also changes the arithmetic at M6, even with both planar switches off. In `mega6-exact1200` the control launches the file M1 Q1 table 30 times, while revised uses row1 five times instead. The table uses sequential nibble sums, scaled accumulation over five chunks and XOR32. The dedicated row1 object uses a balanced nibble tree, scaled accumulation over up to three chunks and a 64-lane DPP reduction. Keeping the same precision and decoded signs does not guarantee bit equality.

CPU witness: the 18 experts named by `clint/work/cards/rewind1200.log` at layers 0–2, row 4, M6 p1200 are permanent in S302. Stream all three resident cuts, synthetic inputs seeded at 31 per run (distinct vectors per shard). Before SwiGLU, 31,660/41,472 Gate and 31,586/41,472 Up results differ. This is a counterexample to arithmetic equivalence, **not** attribution of the observed layer-3 window difference to this flag. The other optimized arm also has gu1q enabled.

Build `tests/iq1_q1_shallow_fixture.cpp` with the loader, GGUF reader and quant repacker objects and `tests/iq1_q1_order_cpu.cpp` with `-O2 -mfma -ffp-contract=off`. Run `rg '^FLOWL [012] r4 n6 p1200 ' "$LOG" | VJ_IQ_PLANAR_Q1=0 ./fixture "$GGUF" | ./order /dev/stdin --shallow`. Exit codes 0/0/1 mean input and extraction succeeded and file-layout arithmetic differed; 2 means invalid input. No GPU or new speed claim.

## Structure
The 4 layers 0..3 have Q1_0 gate/up and Q1_0 down, so `per_layer_routed_mode` selects
`OneRowM1`. The existing path launches `vj_ds41_iq1m_gu_m1_f32_q1_0` once per token
(6 launches, 6 slots each, 272.53 us/lane total on Card 1). `M6Phase` already builds
36 flat `IqM6Task` descriptors (`flat_tasks`, each `m_rows=1`, own `tok_idx[0]` and
`ea_base`) contiguous in token order. The stationary Q1_0 kernel
(`vj_ds41_iq1m_gu_row1_m6_f32_q1_0`, 1024 threads, 16 waves, 32 KiB LDS) reads `tok_idx`
and `ea_base` per task, so ONE launch with `gy=36` computes all slots.

## Measurement (Card 1, `experts/work/cards/q1_hybrid1.log`, inter=768, 150 ms rests, 32 launches median)
- current 6 launches table m1 (6 slots each): **272.53 us** (min 270.74, max 301.59)
- new single launch row1 over 36 tasks: **100.11 us** (min 99.81, max 100.44)
- delta **172.42 us/layer** x 4 layers = **689.68 us/step** (-114.95 us/token at rows=6).
- verify row1/hybrid vs table reference: `rel = 1.104e-07` PASS.
- Iron Rule `ram-prove` (`p.json`): baseline -> forecast matches proof.json.

## Refuted if
relL2 >= 1e-6, any gate fails, or row1 over 36 tasks is slower than 6 table launches.
