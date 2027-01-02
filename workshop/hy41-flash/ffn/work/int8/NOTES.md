# ffn/int8 log — 8-bit/FP16 math for the prefill's eight matrix products (largest product first)

Date: 2026-12-26 22:20–23:00. Lane ffn. CPU + simulator only: no card.sh, no gpuq, no /dev/kfd.

## Result: DROP (honest number, no card run requested)

Largest single product = `qa+gate+kv_a` of a 128-token batch, card 0 window layer
(rows 1024 + 5632 + 576 = 7232, cols 3072, chunks 512/512/128).
Simulated with `/srv/dev/projects/irongate/sim/forecast` (version 3d90b9a1ce3b) against
today's kernel `vj_hy41_pre_diag` from `engine_v21/mod/vj_hy41_prefill_dense.hsaco`:

| arm (SIMULATED) | us per launch | us/token over 41 layers | relL2 vs exact FP32 |
|---|---|---|---|
| today `vj_hy41_pre_diag` (FP32 x, Q8 w) | 554.49 | 177.6 | reference |
| new int8 x (per-32 scale) + `v_dot4_i32_i8` + quantiser | 549.52 + 4.55 = 554.07 | 177.5 | 5.336e-3 |

Speedup 1.0008x (no usable gain). Per matrix relL2: q_a 1024 rows 5.333e-3,
gate 5632 rows 5.336e-3, kv_a 576 rows 5.350e-3. Sample rows vs double agree with
today's output (today's diag is exact FP32 to ~1e-7); counters left zero, no NaN.
Quantiser uses one fp32 scale per 32 columns and token (int8 in [-127,127], rint).

## What is built (committed, branch hy41/ffn-int8, base 2cb43c1a)
- Worktree `/srv/dev-bulk/builds/hy41/ffn/int8` (from engine_v21 2cb43c1a), branch `hy41/ffn-int8`.
- Commits: `1031561d` (initial kernel+probe), `5142d1b1` (best variant, parity).
- `ops/kernels/vj_hy41_prefill_i8.hip`:
  - `vj_hy41_pre_quant_i8(VjHy41QuantI8Args)`: x FP32 [grp][cols][32 tok] ->
    xq u32 [grp][cols/4][32 tok] (4 int8 columns per token) + xs f32 [grp][cols/32][32 tok].
  - `vj_hy41_pre_diag_i8(VjHy41DiagI8Args)`: same chunks/scratch/count arrangement as
    `vj_hy41_pre_diag`, 32x32 tile per wave (tile 4096 B per chunk), v_dot4_i32_i8.
    Best variant: lane = tok_grp(4) x row_grp(16), 2 rows x 8 tokens = 16 cells/lane,
    acc of row 1 in 2 KiB LDS to reach 63 VGPR, 0 spills, 16 groups/unit.
- `tools/hy41_int8_probe.cpp`: one-card probe (also runs in simulator) that runs today's
  diag and the quant+diag_i8 on the exact qa+gate+kv_a shape, prints per-matrix relL2
  vs today's exact FP32, sampled vs double, and timings. `--iters 0` for the simulator;
  `--tiny` for a small smoke test.
- Build artifacts (outside worktree): `/srv/dev-bulk/builds/hy41/ffn/int8-out/`
  (`vj_hy41_prefill_i8.hsaco` sha256 d12e6ae3..., `hy41_int8_probe` sha256 177eca75...,
  `full_sim_final.log`).

Reproduce:
```
cd /srv/dev-bulk/builds/hy41/ffn/int8-out
/srv/dev/projects/hy41-flash/sim.sh timeout 600 /srv/dev/projects/irongate/sim/forecast \
  ./hy41_int8_probe /srv/dev-bulk/builds/hy41/prefill/engine_v21/mod/vj_hy41_prefill_dense.hsaco \
  ./vj_hy41_prefill_i8.hsaco --iters 0
```

## Why no gain (and what the variants showed)
Today's diag is arithmetic-bound: 91% arithm busy of 554 us (FP32 FMA floor for this
product is ~429 us). The int8 kernel cuts arithm to 35% (~192 us) and keeps 16 groups/unit,
but is load-bound: 70% loads busy (load 1, 388 us) vs today's 36%. `v_dot4_i32_i8` has no
DPP/SDWA form, so diag's 16-lane weight rotation cannot be reused; the tiled form loads
each weight row separately per token-group and spends its time in the load unit. Counters,
LDS staging, and tile variants tried (all SIMULATED, us per launch + 4.55 quant):

| variant | VGPR / groups | us (kernel) | total | note |
|---|---|---|---|---|
| rows2xt8 VjU4, no LDS (A) | 80 / 12 | 564.65 | 569.2 | loads 68%, arithm 40% |
| rows2xt8 dword w, q nounroll (B) | 61 / 16 | 1027.97 | 1032.5 | loads 61%, 4x weight load instr |
| rows8xt2 dword w/x (C) | 57 / 16 | 1040.52 | 1045.1 | loads 49% |
| rows2xt8 LDS stage w+x (D) | 98 / 8 | 657.28 | 661.8 | local 25%, loads 20% |
| rows4xt4 VjU4, no prefetch (E) | 66 / 12 | 710.79 | 715.3 | loads 40%, stalls |
| rows2xt8 prefetch-1 (H) | 72 / 12 | 566.03 | 570.6 | loads 68% |
| **rows2xt8 acc1 in LDS (I, best)** | **63 / 16** | **549.52** | **554.07** | loads 70%, local 5% |
| I + weights staged LDS (J) | 82 / 12 | 597.37 | 601.9 | loads 55%, local 12%, barriers |

At parity and with relL2 5.34e-3 (vs exact FP32 1e-7; much coarser than 2-plane/3-plane
fixed-point or FP16), there is nothing worth a card run; a quality gate on the whole model
would also be required before promotion. Exact path stays the default; the kernel/probe
are left committed for reference.

## Notes for whoever resumes
- `v_pk_fma_f16`: simulator emu.cpp explicitly implements it and README says it rounds once
  like the card (verified in source; contrary to the task's "not on gfx906?" note). Not
  built here. FP16 needs pre-converted FP16 weights (2 B/weight vs 1.0625 B Q8), which
  doubles weight bytes; with this simulator's load model (16 B loads cost 16 per line,
  scattered lines dominate) that is likely load-bound too; only a card or a careful shared
  layout with less duplication could tell.
- `v_dot4_i32_i8` is supported by the simulator (isa/emu) and our probe validates exact
  bits: 5.336e-3 is purely the int8 per-32 activation quantisation error.
- Best further direction (not built): reduce weight load duplication without LDS and
  without raising VGPR over 64; or W4 weights (v_dot8_i32_i4 / v_dot8_i32_i4) which
  halves weight bytes and doubles dot throughput, but needs a weight repack + loader
  change and adds more quantisation error (owner approved quality-gated W4 in principle).
