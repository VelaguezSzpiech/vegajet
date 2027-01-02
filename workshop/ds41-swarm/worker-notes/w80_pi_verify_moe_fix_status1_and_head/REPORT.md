# W80 — Fix DS41 verify MoE `kernel status 1` + optimize `vj_ds41_head_batch_m6` (offline)

**Strictly offline:** CPU + TheRock 7.12 `hipcc` + Python only. No `/dev/kfd`, no `gpuq`, no
HSACO execution, and `/srv/dev-bulk/vj-ds41-swarm/repo` was **not modified** (it was only read;
`git apply --check` was run read-only). All outputs are staged in this directory. No live timing,
token parity or acceptance is claimed.

## Deliverables

- `hsaco/` — five gfx906 objects + three-column `SHA256SUMS` (`<sha256> <bytes> <name>`):
  `vj_ds41_verify_pmc_{gu4,gu6,down4,down6}.hsaco`, `vj_ds41_head_batch_m6.hsaco`.
- `verify_moe_fixed_and_head.patch` — unified diff (10 files, 1089 lines) against the current
  repo working tree; passes `git -C repo apply --check` (see `logs/`). Includes the W76 clean-slate
  `ld_b96` verify kernels + grid fix, PM pump: `vj_ds41_verify_pmc_down4` wiring, and the new
  `vj_ds41_head_batch_m6` chunked-staging path.
- `tools/`, `logs/`, `final/`, `base/`, `tmp/` — CPU parity harnesses/evidence, strict-gate logs,
  staged sources and base copies used to build/verify everything.
- `build_one.sh` — offline rebuild command used for every object.

## 1. Root cause of `generate: DS41 rank 0 kernel status 1` on 40L

**Exact fault: GU `grid_x` mismatch on verify widths below the selected object's `MaxM`, writing the
sticky status word `1` in `vjverify::pmcgu::compute`.**

- The pre-fix guard in `ops/kernels/vj_ds41_verify_pmc_gu.hiph` was:

  ```cpp
  const uint32_t full_grid = (MaxM * kVerifyRouted + 1u) * kVerifyOutBlocks;
  const bool grid_ok = (gx == vjverify::compact::kGrid) || (gx == full_grid);
  ```

  i.e. `vj_verify_pmc_gu6` accepted only `gridDim.x == 240` or
  `verify_gu_grid(MaxM=6) = (6*6+1)*24 = 888`; `vj_verify_pmc_gu4` accepted only `240` or
  `verify_gu_grid(4) = 600`.

- The tree used for the live run launched the GU step with the **current-M** grid
  `verify_gu_grid(gu.M) = (M*6+1)*24`. The evidence is still in the checkout:
  `core/ds41_dispatch_hot.cpp.orig` (mtime 20:37:20) contains
  `pmc_gu_fast ? vjverify::verify_gu_grid(gu.M) : ...`, while the pre-fix kernel check in the
  delivered object only compares `hidden_block_count_x` (ELF arg offset `0xc0`) against `240` and
  `888` (verified by disassembly of the pre-fix object). The W76 author also had a local
  `tmp/gu_final40.hiph` variant that added a `cur_grid` check, but it was not in the final staged
  `.hiph` / patch.

- A real 40L run uses the `M=6` arena (`verify M=2..6`), but the suffix cascade submits **M=5**
  windows too (live 40L logs show `kept_K={3:1,4:1,5:22}` ⇒ M=4/5/6 steps). For `gu6` on M=5 the
  host sends `verify_gu_grid(5) = 744`, which fails `744 != 240 && 744 != 888`; similarly `gu4`
  rejects `verify_gu_grid(2)=312` / `(3)=456`. The failing guard executes
  `if (!tid && !blockIdx.x) vjverify::v3::mark_status_sticky(g.status);`, which writes `1`.
  `vj_verify_pmc_down6` accepts the patched 360 grid and returns true, so the sticky word remains
  `1` (it is not overwritten by the DOWN wrapper's `2`). That is why the step failed closed
  immediately at the first non-MaxM batch with the exact message `kernel status 1` rather than
  `kernel status 2 (AllReduce timeout)`.

- The same class of mismatch existed for any host/kernel revision skew (legacy 240 host,
  current-M grid host, MaxM-grid host). The fix makes the GU kernel accept **all three valid
  sets**: legacy `compact::kGrid` (240), current-width `verify_gu_grid(g.M)` (`cur_grid`), and
  selected-object `verify_gu_grid(MaxM)` (`full_grid`). The host patch still launches
  `verify_gu_grid(pmc_gu_m)` (600/888), so rebuilt and hot-swapped mixes are both safe. DOWN now
  accepts `160` (`d3::kGrid`), `240` (legacy) and `360` (6 WGs/CU).

- **Real 40L geometry used in the CPU proof:** pack config has model `dim=5120`, `inter=2304`,
  `experts=384` pruned to `kept_experts=136`, `top_k=6`; TP=3 splits each expert's FF rows
  2304/3 = **768 per rank**, so the rank-local verify geometry is `dim=5120`, `inter=768`,
  `q3_stride=160*14=2240`, `w4_stride=160*18=2880`,
  `expert_stride=768*2240=1,720,320 B`, `experts=136`, `top_k=6`, `compact` grid 240.
  (The model-level 2304 must not be passed as `g.inter`; `gu_valid` correctly requires 768.)

### CPU proof (`tools/verify40l_parity.cpp`, `logs/cpu_parity_verify40l.log`)

- Exact mirror of `gu_valid<false,true>` + the kernel grid/geometry guards with the real 40L args
  above for `M=2..6`: fixed guard accepts `240`, `verify_gu_grid(M)` and `verify_gu_grid(MaxM)`;
  rejects garbage grids, wrong rank stride, model `inter=2304`, Q2 stride, wrong blockDim.
- **Negative control:** pre-fix guard reproduces rejection of `verify_gu_grid(M)` exactly for
  `M=2,3` (gu4) and `M=5` (gu6) — the widths that triggered the live status-1.
- DOWN guard accepts `160/240/360` for `M=2..6`.
- GU compact-schedule epilogue with 136-expert ids (6 route patterns incl. duplicates, all
  dropped, mixed) produces bitwise-identical `eaq/eas/easum` and exactly-once writes across grids
  `240`, `cur_grid`, `full_grid`; real-40L GU/DOWN Q3/W4 address equivalence sampled across
  experts `{0,1,67,135}`; DOWN routed/shared task coverage writes every `[M][7][5120]` partial
  exactly once for grids 240 and 360.
- W76 CPU parity harnesses recompiled against the final headers also pass:
  `logs/cpu_parity_gu.log`, `logs/cpu_parity_gu_epi.log`, `logs/cpu_parity_down.log`.

### Verify MoE ISA/resources (BEFORE vs AFTER)

| object / kernel | state | VGPR | SGPR | LDS B | spills | FLAT | `.text` B | insns |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gu4` incumbent (build-gpu) | before | 33 | 76 | 7424 | 0 | 0 | 13216 | 2308 |
| `gu4` W76 delivered | before | 38 | 87 | 7424 | 0 | 0 | 10432 | 1931 |
| **`gu4` this work** | **after** | **40** | 87 | 7424 | **0** | 0 | **10452** | **1937** |
| `gu6` incumbent (build-gpu) | before | 35 | 84 | 9216 | 0 | 0 | 16288 | 2818 |
| `gu6` W76 delivered | before | 38 | 87 | 9216 | 0 | 0 | 11944 | 2189 |
| **`gu6` this work** | **after** | **40** | 87 | 9216 | **0** | 0 | **11964** | **2195** |
| `down4` W76 delivered | before | 38 | 56 | 4488 | 0 | 0 | 10612 | 2068 |
| **`down4` this work** | **after** | **38** | 56 | **4488** | **0** | 0 | 10692 | 2087 |
| `down6` incumbent (build-gpu) | before | 36 | 56 | 9992 | 0 | 0 | 9652 | 1891 |
| `down6` W76 delivered | before | 38 | 56 | 6872 | 0 | 0 | 10612 | 2071 |
| **`down6` this work** | **after** | **38** | 56 | **6872** | **0** | 0 | 10692 | 2090 |

All four remain well inside the 40 VGPR / 0 spill / 16 KiB LDS gates (`logs/final_gate.log`)
with exact ABI `192/112` explicit bytes and hidden `block_count_x` at `192/112`
(kernarg segment 448/368, wave64). GU's +2 VGPR vs W76 is solely the extra `cur_grid` guard;
DOWN's +1 instruction is the extra `160` grid disjunct. The `ld_b96` Q3 codec / `-28%` GU
`.text` / `-31%` DOWN LDS wins are preserved.

## 2. `vj_ds41_head_batch_m6` optimization

### Before / after

| metric | BEFORE (`head_batch.hip` repo / `tmp/head_before_m6.hsaco`) | AFTER (`hsaco/vj_ds41_head_batch_m6.hsaco`) |
|---|---:|---:|
| VGPR / SGPR | 43 / 50 | **40 / 50** |
| LDS B | 15760 | **15760** (unchanged, ≤ 16 KiB) |
| VGPR/SGPR spills | 0 / 0 | **0 / 0** |
| FLAT / BFE64 | 0 / 0 | **0 / 0** |
| static `.text` B | 9456 | **7740 (−18.1%)** |
| static instructions | 1907 | **1573 (−17.5%)** |

M4 and M12 objects compiled from the same source remain **byte-identical** to before
(`1cceef4c…`, `7581e9c5…`), so the change is isolated to the `Cap=6, Cached=64` path.
`math`/indexing for M=4/12 stays on the original code path.

### What was actually slow

The prior kernel kept only the first `Cached=64` of `nb=160` activation blocks in LDS
(`6 × 64 × 40 B = 15,360 B`). For every row and every token, blocks `k >= 64` (96 blocks, 60% of K)
were re-read from global memory: `6 × 96 × 40 B = 23,040 B` per row, i.e. **~993 MB of L2/HBM
activation traffic** per rank-0 call on top of the 124.1 MB LM-head weights (43,093 rows), which
matches the measured 257 GB/s effective (0.483 ms vs 0.174 ms floor). In addition the old LDS
activation layout `q[m][2*k]` / `q[m][2*k+1]` has a 32-byte per-lane stride, giving 8-cycle
bank-conflicted `ds_read_b128` reads instead of the 4-cycle conflict-free minimum.

### New design (bit-exact, same ABI/symbol/grid 240×256)

1. **Chunked activation staging per 8-row WG tile, not per row.** Each WG tile of 8 rows
   (one per half-wave) stages K in chunks of 64 blocks for all M tokens into the existing 15.36 KB
   activation LDS (`q[6][128]` + `meta[6][64]`); the 256 threads split staging by half-wave
   (`hs = tid>>5` owns token `hs`, lanes `ss=tid&31` cover the chunk's blocks). Activation global
   traffic drops from 23,040 B/row to `38,400 / 8 = 4,800 B/row` (**4.8× less**): ~207 MB per call
   instead of ~993 MB. Weights are still streamed once in the same row/token order.
2. **SoA LDS activation planes.** Chunk staging writes the low 16 B code half to `q[m][kk]` and
   the high half to `q[m][64+kk]`; every lane then reads contiguous 16 B vectors across lanes
   (conflict-free 4-cycle `ds_read_b128`) and contiguous 8 B meta (2-cycle `ds_read_b64`), cutting
   per-(token,block) LDS service cycles from 18 to 10 (1.8×).
3. **Tail clamp instead of divergent guards.** For the last partial tile, out-of-range half-waves
   clamp to `rows-1`; the tropical `head_merge` is idempotent for identical `(value,index)` pairs,
   so every row is covered and duplicate last-row merges do not change the result. This removes
   all per-block `ok` predicates from the inner loop.
4. **40-VGPR fit.** Staging addresses are recomputed inside the chunk after a `tid_now()` opaque
   value barrier so LLVM does not keep staging pointers live across the compute barrier; the token
   loop remains `#pragma nounroll` so the register array stays scalarized without spills. Result:
   40 VGPR, 0 spills, `__launch_bounds__(256, 4)` (LDS-limited 4 WGs/CU = 16 waves/CU, 240 WGs =
   4/CU).
5. **Bit exactness.** Per row/lane the K order is still `k = lane, lane+32, …` (chunks 0,64,128
   with `kk = sub, sub+32` visit the same ascending K sequence), the same
   `w4_xor_dot_corr` XOR-8 nibble order, the same `fmaf(float(dot), scale * xd, acc)` chain, the
   same `warp32_sum` XOR butterfly and the same tropical merge. No arithmetic op or order changed.

### CPU parity (`tools/head_parity.cpp`, `logs/cpu_parity_head.log`)

- Chunk staging coverage for `dim = 512/1280/5120/8192`, `M=5/6`: every `(token, block)` staged
  exactly once per chunk schedule.
- Row-tile/clamp coverage for `rows = 1,7,8,9,1919,1920,1921,43093,43094` on a 240-WG grid:
  every row covered, non-last rows exactly once, last row idempotently duplicated.
- Per-row scores for `dim=5120`, `M=5/6` (64 rows, all 32 lanes): new chunked/SoA order is
  bit-identical (`memcmp`) to the old kernel order.
- Local tropical argmax pair (value bits + index) bit-identical to the old kernel order for
  irregular row counts 61 and 64 (exercising the clamped tail) for both M=5 and M=6.
- `logs/final_gate.log` strict gate: VGPR 40 ≤ 40, LDS 15760 ≤ 16384, 0 spills, 0 FLAT,
  0 `s_bfe_i64`, 1 MUL32, wave64; no `vmcnt(>0)`/untracked asm.

## 3. Reproduction (offline)

```bash
cd /srv/dev-bulk/vj-ds41-swarm/w80_pi_verify_moe_fix_status1_and_head
./build_one.sh vj_ds41_verify_pmc_gu4 stage/ops/kernels/vj_ds41_verify_gu_compact.hip hsaco \
  -DVJ_VERIFY_PMC -mllvm -disable-machine-licm -DVJ_VERIFY_MAXM=4
./build_one.sh vj_ds41_verify_pmc_gu6 stage/ops/kernels/vj_ds41_verify_gu_compact.hip hsaco \
  -DVJ_VERIFY_PMC -mllvm -disable-machine-licm -DVJ_VERIFY_MAXM=6
./build_one.sh vj_ds41_verify_pmc_down4 stage/ops/kernels/vj_ds41_verify_down_v5.hip hsaco \
  -DVJ_VERIFY_PMC -mllvm -disable-machine-licm -DVJ_VERIFY_MAXM=4
./build_one.sh vj_ds41_verify_pmc_down6 stage/ops/kernels/vj_ds41_verify_down_v5.hip hsaco \
  -DVJ_VERIFY_PMC -mllvm -disable-machine-licm
./build_one.sh vj_ds41_head_batch_m6 stage/ops/kernels/vj_ds41_head_batch.hip hsaco \
  -mllvm -disable-machine-licm
python3 ../repo/tools/vj_strict_gate.py --max-vgpr 40 --max-lds 16384 \
  --gate-bin-dir "$PWD/tmp/gate_bin" --kernarg-map "$PWD/tmp/abi_all.map" \
  --src "$PWD/final/ops/kernels" hsaco/*.hsaco
```

### Limits

All evidence is static ELF/ISA + CPU simulations of source arithmetic/addressing/scheduling. The
device kernels were not executed (offline mandate), so no live speedup, full-model parity or
acceptance is asserted. Promotion should apply the patch in an isolated build, rebuild all
affected HSACO targets (not only the `vegajet` host binary), and run same-route A/B + exact
output/token comparison on M=4/5/6.
