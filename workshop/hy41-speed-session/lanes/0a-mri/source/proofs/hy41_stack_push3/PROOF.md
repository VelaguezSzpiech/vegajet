# Proof: hy41_stack_push3 (Pipelined <=40 VGPR streaming stack push + gate)

## Diagnosis from combo1.log (MEASURED)
- `stack_push2` v1 (`b8ce37a6`) beat same-arithmetic replicated on both shapes (40/40 sparse 23.68->20.16 us, 39/40 window 34.24->32.00 us at `cg=180`), bit-exact to `q8_row1_nb12` (`relL2=1.25e-7`).
- However, `12*20.16 + 30*32.00 = 1201.92 us` only saved 127.66 us vs `step8` (1329.58 us) because:
  1. `cg=180` on a 3-wave 44-VGPR kernel gives only 9 waves/CU (2.25 waves/SIMD) — stepping `cg` from 120 to 180 alone saved 3.20/3.52 us.
  2. Phase 2 looped in 16-row chunks with 2 barriers/chunk and serialized `sum16(v)` before the next load, making `stack_push2` replicated 5.6 us slower than `q8_row1_nb12` at the same `cg=120`.

## Structural fix
- Match `q8_row1_nb12`'s pipelined `put(sum16(prev))` inner loop, single Phase-2 barrier (32-row LDS buffer), parallel 3-thread Phase-1 row reduction via warp shuffle, and `<=40` VGPR (6 waves/SIMD).
- Sweep `cg = 180, 240, 300, 360` in one alternating TP3 job (`combo2`), so all 256 window / 342 sparse stack cells push in pass 1 (~1.5 us) while gate streams at >=780-820 GB/s.

## Correctness and addresses
- Exact integer weights and real GGUF Q8 blocks verified bit-exact vs `q8_row1_nb12` and `<=1e-6` vs double (`test_hy41_stack_push2_emu`).
- Guard-page 42-layer address bounds checked across all 3 cards, 6 positions, both parities, and tag wrap (`balance/work/stack-push3.log`).
