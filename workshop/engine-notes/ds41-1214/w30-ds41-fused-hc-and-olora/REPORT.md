# w30 — DS41 Fused mHC + LDS `wo_a`/`wo_b` kernels: build, gates, parity

**Hardware target:** 3× AMD Instinct MI50 (`gfx906`), TP = 3.
**Toolchain:** TheRock 7.12 (`hipcc 7.12.60610`, `AMD clang 22.0.0git`), `--offload-arch=gfx906`, `-O3`, compile-only.
**Mode:** ZERO GPU execution. No device was opened, no `/dev/kfd`, no `gpuq`, no `rocm-smi`, no external tree edited
(`w24`, `w28`, `$EXP` were read only). Every number below comes from the offline compiler, the offline ISA readers, or a
CPU harness.

**Reference pinned for parity:** `$MNT/e/models-test/deepseek-v4.1-flash-1214/inference/model.py` +
`inference/kernel.py` (the checkpoint's own `model.py`, `hc_split_sinkhorn_kernel`, `act_quant`) and
`w24/src/ops/kernels/vj_ds41_hc_math.hpp` (copied byte-for-byte, `sha256 816448eb…`).

---

## 1. What was delivered

| # | kernel | replaces | gate |
|---|---|---|---|
| 1 | `src/vj_ds41_hc_pre_fused.hip` | `HcNorm` + `hc_*_fn` GEMV launch, `vj_ds41_hc_split_sinkhorn`, `vj_ds41_hc_pre`, and the following `RMSNorm` + Q8_1 quant → **1 launch / hc site** | **PASS** |
| 2 | `src/vj_ds41_hc_post_ar_fused.hip` | the `ArTile` phase + `vj_ds41_hc_post` → **1 launch / hc site**, residual updated in place | **PASS** |
| 3 | `src/vj_mla_olora_fused_wob.hip` | `vj_ds41_f32_to_bf16(o)`, `vj_mla_olora_wo_a`, `QuantizeF32(oa)`, `GemvQ4Dot8(wo_b)` → **1 launch / block** | **PASS** |
| 3b | `src/vj_mla_kv_ring_f32in.hip` | `vj_ds41_f32_to_bf16(kv)` + `window_ring_write_kernel` → **1 launch / block**, byte-identical ring rows | **PASS** |

Shared numerics live in `src/vj_ds41_fused_math.hpp` as `host __device__` functions, so the CPU parity harness compiles
**the kernels' own arithmetic** instead of a re-implementation.

Objects are in `hsaco/`; `./scripts/run_all.sh` reproduces everything from a clean tree (`logs/run_all.log`).

---

## 2. Hard HSACO gate table (TheRock 7.12, 100 % PASS)

| kernel | VGPR | SGPR | VGPR spills | SGPR spills | scratch (B) | LDS (B) | `.text` (B) | `lds_dword` | `s_bfe_i64` | `buffer_wbinvl1` | system fence | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `vj_ds41_hc_pre_fused` | **46** | 59 | **0** | **0** | **0** | 20,712 | **13,544** | **0** | **0** | **0** | 0 | **PASS** |
| `vj_ds41_hc_post_ar_fused` | **61** | 66 | **0** | **0** | **0** | 16,392 | **4,028** | **0** | **0** | **0** | 1 | **PASS** |
| `vj_mla_olora_fused_wob` | **53** | 67 | **0** | **0** | **0** | 13,056 | **19,716** | **0** | **0** | **0** | 1 | **PASS** |
| `vj_mla_kv_ring_f32in` | **50** | 52 | **0** | **0** | **0** | 0 | **6,712** | **0** | **0** | **0** | 0 | **PASS** |

Limits: `VGPR ≤ 64`, spills `0/0`, `private_segment_fixed_size == 0`, `lds_dword == 0`, `s_bfe_i64 == 0`,
`.text ≤ 24 576 B`. Sources of each column: `llvm-readelf --notes` (VGPR/SGPR/spills/scratch/LDS),
`llvm-readelf -S` (`.text`), `vj_isa_scan` (`lds_dword`), `llvm-objdump -d` (`s_bfe_i64`, `buffer_wbinvl1`),
`vj_hsaco_gate` (scratch/`.text`/class limits). Raw JSON: `logs/gates.json`.

**`buffer_wbinvl1_vol` is not a gate failure.** The gate regex is `\bbuffer_wbinvl1\b`, which does **not** match
`buffer_wbinvl1_vol` (the `_` continues the word). That distinction is load-bearing: `buffer_wbinvl1_vol` is exactly the
instruction `__threadfence_system()` lowers to on gfx906, i.e. the ledger's mandatory BAR0 fence. Anyone who "cleans
up" the gate by matching the substring will start failing the fence that fixed ledger bug F2.

Two register-pressure landmines were hit and recorded (each of them held a kernel over the 64-VGPR gate):

* 32 **scalar** `glc` inline-asm loads in one unrolled 32-element block cost **+30…+40 VGPR** (their `"memory"`
  clobbers stop address CSE). `ld4_f32` (one `global_load_dwordx4`) took `vj_mla_olora_fused_wob` from **90 → 53**.
* in the AR kernel, four `F4` residual words plus a fully unrolled 4×4 `hc_post` tie held too much live state for the
  asm loads to schedule around (93 → 114 VGPR on the way). Neither hoisting `post[4]+comb[16]` (20 permanent VGPR) nor
  a `__launch_bounds__(256, 4)` hint helped — the hint capped VGPR at 64 but bought **22 spills + 92 B of scratch**,
  which fails the gate on two other columns. What worked was staging each thread's 4×4 residual block in its own 16 KiB
  LDS slot (one `glc` word at a time) and reading it back with `ds_read_b32`: **61 VGPR, 0 spills, 0 B scratch**.

---

## 3. CPU parity vs float64 `model.py` — 21 / 21 PASS

`test/test_fused_parity` (g++, `-O2`) drives the shared `VJ_FHD` arithmetic with the kernels' own thread mapping and
canonical reduction order (4-way lane partials, 32-lane xor tree, lane-ordered warp sums) and compares against an
**independent float64 transcription** of `model.py`/`kernel.py`. `relL2 = ‖got−want‖₂ / ‖want‖₂`.

| case | relL2 | tol |
|---|---|---|
| `hc_pre_fused`: mixes GEMV (5120×24) with HcNorm rsqrt | **3.40e-07** | 1e-06 |
| `hc_pre_fused`: `pre = sigmoid(·)+eps` | **5.48e-08** | 1e-06 |
| `hc_pre_fused`: `post = 2·sigmoid(·)` | **8.93e-08** | 1e-06 |
| `hc_pre_fused`: `comb` (Sinkhorn-20) | **1.59e-07** | 1e-06 |
| `hc_pre_fused`: `hc_pre` 4-stream collapse | **4.43e-08** | 1e-06 |
| `hc_pre_fused`: RMSNorm (`rms_norm_eps = 1e-20`) | **5.58e-08** | 1e-06 |
| `hc_pre_fused`: Q8_1 dequantized image (int8 codes × scale) | 4.84e-03 | 1.5e-02 (8-bit) |
| **`hc_pre_fused`: all-zero stream finite (no NaN/Inf)** | **0.00** | 1e-06 |
| **`hc_pre_fused`: all-zero stream collapses to 0** | **0.00** | 1e-06 |
| **`hc_pre_fused`: `rms_norm_eps=1e-20` → 1e10, not the 1e-6 value 1e3** | **0.00** | 1e-06 |
| `hc_post_ar`: AllReduce + `hc_post`, 4 streams | **5.02e-08 … 5.56e-08** | 1e-06 |
| `olora_fused`: `wo_a` → LDS intermediate → W4A8 `wo_b` (4 KiB fp32) | **7.74e-08** | 1e-06 |
| `olora_fused`: same, 2 KiB **bf16** intermediate | **7.52e-08** | 1e-06 |
| `kv_ring_f32in`: e4m3 codes == float64 reference (512 values) | **0 byte diffs** | exact |
| `kv_ring_f32in`: e8m0 scale bytes == float64 reference | **0 byte diffs** | exact |
| `kv_ring_f32in`: `f32→bf16` idempotent (equals `vj_ds41_f32_to_bf16` then ring write) | **0 byte diffs** | exact |

Machine-readable: `logs/parity.json`. `--json` exits non-zero on any failure.

**The `rms_norm_eps = 1e-20` safety case is proven, not asserted.** `rsqrt(0 + 1e-20) = 1e10` exactly (fp32 normal,
`= 1.0e10` printed by the harness), the mixes GEMV then contributes `0 × 1e10 = 0`, the collapse is 0, the second
RMSNorm is 0, and every Q8/Q8_1 output is 0 with no NaN and no Inf. Flooring the eps the way a 1e-6 path does would be
a **1.0e7× error on that row** — the harness prints both values side by side.

**Measured cost of the two "lossy" choices the prompt asked for** (reported, not hidden):

* Q8 activation of the `wo_b` input (the W4A8 requirement) costs **relL2 5.33e-03** against the same int4 weights with
  fp32 activations. That is the activation-quantisation error, not an arithmetic error — the same kernel matches float64
  at 7.7e-08 with the operands held equal.
* The 2 KiB **bf16** intermediate costs nothing measurable here (7.52e-08) because `wo_a`'s output feeds a Q8 quantiser
  anyway; the fp32 (4 KiB) intermediate is the default because it is the faithful choice for the reference.
* fp16 wire on the AllReduce is implemented (`kWireF16`) but **not** parity safe (~2e-4 from the 11-bit mantissa).
  The default is fp32 wire. The campaign's existing M=1 AR path uses fp16 wire and therefore cannot hit 1e-6.

---

## 4. Launch reduction: 748 → 508 (net −240), full plan 803 → 539

The 748 baseline was **reconstructed** from the launch structure of `w24/src/core/vm_lower_ds41.cpp` and cross-checked
against every standalone dispatch count `w24/REPORT.md` publishes — all nine match, so the number is not folklore
(`scripts/launch_accounting.py`, `logs/launch_accounting.json`):

```
31 plain layers × 18            = 558
layer  1 (+engram)              =  19
layers 2, 8, 14 (index source)  =  20 + 20 + 21   (14 also has an Engram)
layers 20,24,28,32,36 (+2-level)= 110   (22 each: Index split + Cand select/apply)
backbone total                  = 748   ← matches w24/REPORT.md
+ 3 MTP blocks × 18 + head      = 803   full plan, M = 1  (803 AQL packets < 2 048-packet ring)
cross-check: router 43, hc_split 86, hc_pre 86, hc_post 86, wo_a 43, ring_write 43, f32_to_bf16 86,
             cand_select 1, cand_apply 4   → 9/9 match
```

| fusion | launches removed | launches added | net |
|---|---|---|---|
| `vj_ds41_hc_pre_fused` + `vj_mla_kv_ring_f32in` (2 sites/layer × {HcNorm+GemvF32, hc_split, hc_pre} → 1; kv cast folded into the ring store) | 280 | 80 | **−200** |
| `vj_ds41_hc_post_ar_fused` (1 fused launch replaces the standalone `hc_post`; the `ArTile` phase moves into it, the producing launch keeps its GEMV phases) | 80 | 80 | **0** |
| `vj_mla_olora_fused_wob` ({`f32_to_bf16(o)`, `wo_a`} → 1) | 80 | 40 | **−40** |
| **total** | **440** | **200** | **−240** |

**748 → 508 launches/token (−32.1 %)**, and **803 → 539** for the full plan (each MTP block carries the same −8).
If `hc_post` is instead folded into the `wo_b` / MoE-down *epilogue* (the w29 megakernel plan, i.e. not a standalone
ABI), the other 80 disappear too: **428**.

**Reconciling the prompt's −320 / −80 / −80 with these numbers:** those are *raw elimination* budgets, not net
launches. 320 + 80 + 80 = 480 raw, minus 200 new fused launches = 280 net, not 320 + 80 + 80. Two further corrections:
(i) the prompt's 320 counts the `wo_a` `f32_to_bf16` cast **twice** (once in "hc_pre eliminates the bf16 casts" and
again in "olora eliminates the bf16 cast") — 440 unique launches are actually eliminated; (ii) each fused kernel is
itself a launch, so a standalone-ABI fusion can never be net-zero-added.

---

## 5. Ledger rules — evidence, not assertion

`scripts/ledger_audit.py` (aliases stripped, so a comment naming a banned intrinsic cannot pass a check) — 9/9 PASS.

1. **Single writer.** `hc_pre_fused` runs one workgroup per token and every buffer it writes (`pre[t]`, `post[t]`,
   `comb[t]`, `y[t]`, `yq8[t]`, `yq8s[t]`, `yq1[t]`) is indexed by its own token; **the 24 mixes are LDS-only — there is
   no global mix buffer at all**, so 512 workgroups cannot race on one. The AR kernel is `(tile, split)`-owned: a
   workgroup pushes/reduces exactly `i = slice·256 + tid`, stride `splits·256`, publish only on the last arrival per
   tile. The olora kernel's two phases are `wg`-strided over disjoint work items (rows `[rb·64, rb·64+64)` of group `g`;
   output tile rows). No `if (wg == 0)` clamp is needed anywhere because nothing is shared.
2. **BAR0 publish.** Exactly one system-scope fence, inside `if (s_last) { if (tid < nranks) { … } }` at
   `vj_ds41_hc_post_ar_fused.hip:182`, i.e. on ≤ 3 threads of ≤ 1 workgroup per tile. Verified in the ISA
   (`hsaco/vj_ds41_hc_post_ar_fused.s:287-289`):
   `s_cbranch_execz` (the `tid < nranks` guard) → `s_waitcnt vmcnt(0)` → `buffer_wbinvl1_vol` → `global_store_dword`
   (the UC peer flag). **`__atomic_thread_fence(__ATOMIC_RELEASE)` is not sufficient on this toolchain** — see §6.
3. **No L1 wipe.** `buffer_wbinvl1` count is 0 in all four objects; peer payloads/flags and every mutable buffer are
   read with `glc` (+`slc`) loads (6 load sites: `ld_f32`, `ld4_f32`, `ld16`). Read-only operands (weights, gammas,
   bases) keep the plain path.
4. **A/B toggle ready.** Each kernel is one `extern "C" __global__` with a by-value args struct (kernarg image size
   enforced by `static_assert`) and a `flags` word (the ring variant selects bf16 vs fp8 through `fmt`). The intended
   `VmEngine` mapping:

   | env | 0 | 1 |
   |---|---|---|
   | `VJ_DS41_FUSE_HC` | current plan (`HcNorm`+`GemvF32` launch, `hc_split`, `hc_pre`, `ArTile`, `hc_post`) | kernel 1 replaces {`HcNorm`+`GemvF32`, `hc_split`, `hc_pre`}; kernel 2 replaces {`ArTile` phase, `hc_post`} |
   | `VJ_DS41_FUSE_OLORA` | `f32_to_bf16(o)` + `wo_a` + `QuantizeF32` + `GemvQ4Dot8` | kernel 3 |
   | `VJ_DS41_KV_RING_F32IN` | `f32_to_bf16(kv)` + `ring_write` | kernel 3b (bit-identical ring rows) |

   Kernel 1 and 3/3b have independent flags (`kSkipMixes`, `kMidBf16`, `kNoGridBar`, `kWireF32/16`, `kOutF*`) so a
   single site can be isolated before the whole layer is switched over (ledger rule #4: one kernel at a time).

---

## 6. Findings for the w24 / w28 / w29 owners (read-only; nothing here was edited)

1. **`__atomic_thread_fence(__ATOMIC_RELEASE)` emits no system ordering on gfx906.** Probed with TheRock 7.12
   (`logs/fence_probe.txt`): `__threadfence_system()` → `s_waitcnt lgkmcnt(0); buffer_wbinvl1_vol`;
   `__atomic_thread_fence(__ATOMIC_RELEASE)` → `s_waitcnt lgkmcnt(0)` **only**; `__ATOMIC_SEQ_CST` → the `_vol` fence.
   `vj_vm_bar0_ar_batch.hip` relies on `__atomic_thread_fence(__ATOMIC_RELEASE)` and its comment states "system scope:
   the peer BAR writes are visible". On this toolchain that comment is wrong — the AR batch kernel is exposed to ledger
   bug F2 exactly as `vj_ling_straight_ar.hiph` was before Pass-Ling-5a. It costs one line to make it
   `__threadfence_system()` on the publishing lane only.
2. **The mHC coefficient wiring in `vm_lower_ds41.cpp` differs from `model.py` in two places.**
   `model.py:992` (`x = self.hc_pre(x, attn_pre)`) collapses the FFN input with **`attn_pre`**, the coefficients *this*
   block's attention produced, and returns `ffn_pre` for the *next* block to consume (`model.py:997`, `1271`);
   `vm_lower_ds41.cpp:452` emits `hp.phase({{vm::HcReduce, "", "fc<$hc,fpre"}})` — this site's own `fpre` — and the head
   collapse at `vm_lower_ds41.cpp:503` uses no coefficients at all (`hcur<$hc`) where `model.py:1271`
   (`h = layer.hc_pre(h, pre_mix)`) passes the last block's `ffn_pre`. (The attention collapse,
   `vm_lower_ds41.cpp:344`, is correct: `ac<$hc,apre`.) `vj_ds41_hc_pre_fused`
   takes `pre_in` as an explicit operand precisely so the caller owns this ordering — but the `VJ_DS41_FUSE_HC` truth
table in §5.4 needs a one-token golden check against `w17/realslice_golden.npz` before the toggle goes live.
3. **fp16 AR wire cannot meet a 1e-6 parity gate** (~2e-4 relL2 from the 11-bit mantissa). `kWireF32` is the default
   here; the M=1 `exchange()` path is fp16 and is fine for *coherence*, not for *parity*.
4. **`splits = 1` is the safe AR configuration** (20 × 1 workgroups for `dim = 5120`): the workgroup that pushed the
   tile also fences and publishes it, so the system fence runs in the same CU whose write-combine path carried the
   payload. `splits > 1` reproduces the campaign's existing last-arrival contract and is supported, but it is a
   different (weaker) guarantee and should be justified, not assumed.
5. **AQL ring headroom**: the full plan is 803 packets for one token's chunk, comfortably inside the 2 048-packet ring.
   Whether `M > 1` still fits depends on whether `VmEngine` emits one plan per token in the chunk or widens each launch
   — 803 × 3 > 2 048 only in the first case. Re-derive it with the DSpark M-batch work instead of assuming this fusion
   bought the headroom (it buys 264 packets, which is real but not decisive).

---

## 7. What is proven and what is not

**Proven (executed offline, output read):** all four objects compile with TheRock 7.12 for gfx906 and pass every hard
gate with margin (max VGPR 61 of the 64 allowed, largest `.text` 19 716 of the 24 576 B allowed, 0 spills, 0 B scratch); 21/21 CPU parity cases against a
float64 transcription of the checkpoint's own `model.py`/`kernel.py`, including the all-zero-row `rms_norm_eps = 1e-20`
case; byte-exact ring rows; the launch accounting reproduces 748 and every documented standalone count.

**Not proven:** no kernel ran on silicon. Not measured: real `µs/launch`, the AR tile latency, the grid-barrier cost in
kernel 3, and end-to-end correctness of the *wiring* (finding §6.2). Per ledger rule #5 no `tok/s` figure is claimed
here — the launch reduction is an AQL-packet count, and the `µs` it buys depends on the launch gap that
`VJ_VM_OP_PROFILE=1` measures on the live plan.

## 8. Files

```
src/vj_ds41_hc_pre_fused.hip          fused HcNorm + mixes GEMV + Sinkhorn-20 + hc_pre + RMSNorm + Q8_1/bf16/fp32
src/vj_ds41_hc_post_ar_fused.hip      fused BAR0 dual-BAR AllReduce + hc_post (in place, 4-stream)
src/vj_mla_olora_fused_wob.hip        fused block-diagonal wo_a -> 2/4 KiB LDS intermediate -> W4A8 wo_b, one launch
src/vj_mla_kv_ring_f32in.hip          fp32-input sliding-window KV ring store (no f32_to_bf16 launch)
src/vj_ds41_fused_math.hpp            shared host/device numerics (bf16, e4m3/e8m0, Q8/Q8_1, canonical reductions)
src/vj_ds41_hc_math.hpp               verbatim copy of w24/src/ops/kernels/vj_ds41_hc_math.hpp (sha256 816448eb…)
hsaco/*.hsaco                         the four TheRock 7.12 gfx906 code objects (+ .s listings, .cc.log)
test/test_fused_parity.cpp            CPU parity harness (21 cases, --json)
scripts/build_one.sh                  hipcc --genco --offload-arch=gfx906 + unbundle + disassemble
scripts/gate_audit.py                 the hard gate table (readelf notes / vj_isa_scan / objdump counts)
scripts/ledger_audit.py               static audit of the four ledger rules + toggle surface
scripts/launch_accounting.py          748 reconstruction + fused scenario
scripts/run_all.sh                    everything, from a clean tree
logs/{gates,parity,launch_accounting}.json, logs/*.md, logs/fence_probe.txt, logs/run_all.log
build-tools/vj_hsaco_gate             the reference gate binary rebuilt against this work dir's kernel manifest
                                      (w24's copy hard-codes its own manifest and would reject any new kernel name)
```
