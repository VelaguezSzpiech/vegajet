# W69 `vj_ds41_sol_dual` — gfx906 offline bandwidth/LDS optimization

Drop-in `vj_ds41_sol_dual.hsaco` for the promoted W59 `tile_pair` baseline
(`repo/build-gpu/hsaco/vj_ds41_sol_dual.hsaco`, sha256 `dc8e5c78…`). The kernel
keeps the exact symbol `vj_ds41_sol_dual`, 104×512 launch, 160-byte by-value
kernarg at offset 0, wave64, `max_flat_workgroup_size=512`, and all arithmetic
operand orders. The modified source is `vj_ds41_sol_dual.hip`; the include path
was written as `ops/kernels/...` so the exact hard-gate `hipcc ... -I repo`
command compiles the staged file directly. `vj_ds41_hc_pre_v2.hip` was not
modified (the packed mix path lives inside `vj_ds41_sol_dual.hip`).

## Before / after

| gfx906 build | VGPR / SGPR | LDS B | `.text` B | scratch/spills | MUL32 / FLAT / BFE64 | hazards | static X4/VMWAIT = x4/wait |
|---|---:|---:|---:|---:|---:|---:|---:|
| Promoted W59 `tile_pair` (build-gpu baseline) | 38 / 88 | 20,720 | 8,572 | 0 / 0 | 0 / 0 / 0 | 0 | 15 / 19 = 0.79 |
| **W69 candidate** | **40 / 83** | **8,192** | **9,568** | **0 / 0** | **0 / 0 / 0** | **0** | **31 / 23 = 1.35** |

Strict gate: `PASS(<=40 6-wave)`; ISA audit drain OK, load-use min 4, avg 14.8,
zero reported hazards. `gate.json` and `verify.log` are the machine outputs.
The static x4/wait ratio is a code-shape diagnostic only; no GPU timing was run.

### Why the baseline used 20,720 B LDS

W59 `collapse()` cached the whole fp32 collapsed row in shared memory:
`__shared__ union { float4 raw[512]; PackedRow pack; }` (8,192 B) plus a separate
`__shared__ float4 tail[768]` (12,288 B) = 20,480 B, plus 236 B of separate
`partial[8]`/mix shared state (rounded to 240 B by alignment) = **20,720 B**.
All shared state in W69 is now one explicit `__shared__ union Shared`
(`raw[512]` = 8,192 B, `pack` = 6,400 B, `MixState` = 200 B), so the ELF reports
**8,192 B** exactly. The 4 B RMS inverse word is supplied from the union tail
through `rms_quant_row_fast_sh` instead of a separate `__shared__ s_inv[1]`.

## What changed, and why it avoids W67's regression

W67 (`w67_sol_dual_bw`) reached 40 VGPR / 8,432 LDS / 11,988 B text and
regressed live (84.68 vs 87.97 tok/s). Its `collapse()` already read H once and
its 8,432 B was still >8,192 B because the exchange union and mix shared state
were not unified. More importantly, W67 unrolled the paired projection loop
(and the mix loop) into much larger code and placed an inline-asm read constraint
on `p.lo`, `q.lo`, and `next.lo`; that constraint forces all three weight loads
to complete before the first accumulator work, defeating the intended prefetch.
It also left `hc_fn` cached in L2.

W69 keeps loops compact and rolled (`9,568 B` text, < 10 KB) and changes the
memory schedules as follows:

* **Collapse (`hc_pre_v2`/projection prologue):** reads `H[4][5120]` once per WG.
  Each thread keeps its 2–3 collapsed `float4`s in registers; only the upper 256
  threads exchange the odd 256-vector stripes through `raw[512]` (8 KiB). The
  ordered 8 half-wave partials are written into the unused union tail after the
  RMS reads finish, so no separate shared array is needed. The five ordered
  `fmaf` chains, ordered-8 sum, Q8 packing, even/odd byte permutation and bounded
  integer sum are unchanged. `PackedRow` is written in the final pass; group 0
  publishes the same `yq8`/`yq8s` bytes.
* **Projection (`wq_a` + `wkv`):** kept the paired two-row mapping (`row` and
  `row+16`) and the `v_mul_u32_u24` 160-row address multiply (zero MUL32).
  Replaced the per-`k` fetch-then-wait loop with a rolled ping-pong software
  pipeline: `p,q` for block `k` are consumed while `pn,qn` for `k+32` are in
  flight; the compiler emits partial `vmcnt` waits and keeps the next weight
  loads overlapped with the current dot. A local `tb_acc_pair` loads the W4A8
  activation `lo/hi/scale/sum` once and applies it to both independent rows,
  halving activation LDS reads/`lgkmcnt` waits while preserving each row's
  `v_dot4_i32_i8` correction and `fmaf` order.
* **Mix (`hc_pre_v2` path):** packed two mix rows per work-group (12 WGs × 512
  active threads instead of 48 WGs × 128 active threads; all 512 threads and all
  four SIMD lanes stay active, and the arrival counter drops 48→12, still
  self-resetting to 0). Each row keeps the exact per-logical-thread FMA chains
  and ordered 8 partial sum. The loop batches **3 stripes (6 × `dwordx4` loads)**
  per iteration (`i=0..17` by 3 plus an `i=18,19` tail), letting the compiler
  schedule partial `vmcnt` waits instead of forcing an all-load fence. Shared
  `x` remains cacheable; the read-once `hc_fn` row loads use `ld_f4<true>`
  (`glc slc` streaming) so they do not evict the reused `x`/H/gamma data from
  L2. This addresses W67's cached-`hc_fn` pollution without its loop unrolling.

## Parity proof (offline CPU)

`oracle.cpp` replays the W59 `tile_pair` baseline and the W69 schedules using
the repository CPU emulation headers, compiled with
`-O2 -ffp-contract=off -fno-strict-aliasing`, and passes:

```
PASS: W69 candidate vs W59 baseline CPU parity (packed 3-stripe mix,
pipelined shared-X projection, collapse PackedRow, 1280 Q + 512 KV,
RMS 0/1/2); one-bit corruption detected
```

`verify.py` runs the strict gate, ELF/ABI checks, source banned-asm checks, and
the oracle. Coverage in `oracle.cpp`:

* Mix partials: compares all `25×256` fp32 partial values (24 rows + HcNorm x²,
  including zero-H) bitwise between W59's split-WG schedule and the candidate's
  12-WG packed 3-stripe schedule; then compares the ordered-8/Sinkhorn
  `pre/post/comb` outputs against repository `vjhcv2::cpu::run` for gamma
  on/off and zero/random H.
* Collapse/PackedRow: compares register/odd-exchange RMS values against the
  contiguous layout and repository CPU `collapse`, rebuilds the 6,400-byte
  `PackedRow` (lo/hi/scale/sum) and compares bitwise, including published
  `yq8`/`yq8s`; corrupts one bit and confirms detection.
* Projection: for 1,280 Q + 512 KV rows and all 32 lanes, compares the baseline
  paired W4A8 loop vs the candidate pipelined shared-activation loop
  (`tb_acc_pair_cpu`) at every lane; over the four gamma/zero cases this is
  229,376 accumulator comparisons plus the reduced row totals. RMS modes 0/1/2
  are checked against the repository CPU helper.

No GPU execution was performed (strictly offline). Device execution, live
latency and end-to-end token parity remain unverified.

## Reproduce

```sh
export VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1
bash build.sh          # exact hipcc + bundler + strict gate + audit + dual.isa
python3 verify.py      # gate, ELF/ABI, ISA, source checks, CPU oracle
```
