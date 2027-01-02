# VegaJet / Genesis Optimization Ledger — Full Transparency Log (2026-12-14)

**Purpose:** Permanent, brutally honest record of **every** optimization attempted on our 3× AMD Instinct MI50 (`gfx906`, TP=3) rig across **Ling-3.2-Air-Q4_K_M (`bailingmoe3`)**, **HY4-Flash (IQ2)**, and the **offline research/pilot campaign** — what **actually worked** (with live silicon numbers), what **failed / diverged / regressed / stalled**, and the **exact root cause** of every failure so no future session ever repeats them.

---

## 1. Ling-3.2-Air-Q4_K_M (`bailingmoe3`, TP=3, 75 GiB) — Live Silicon Tries

### ✅ What WORKED (Verified Coherent on 3× MI50)

| # | Optimization | Live Measured Result | Parity & Hardware |
|---|---|---|---|
| **L1** | **Full `bailingmoe3` TP=3 bring-up + standalone `vj_ling_kq_*` (Q4_K/Q6_K MoE with sub-wave row packing on `ffn_down` `K=256`) + `vj_kda_recur_chunk_kernel` + `vj_ling_group_router_top8_kernel` + fast host input batching (`VJ_BATCH_INPUTS=1`)** (`Pass-Ling-2`) | **73.1 tok/s** CLI (`13.68 ms/tok`) / **71.58 steps/s** corrected (`13.97 ms/step`), `355` launches (`195` standalone), host `pre_us` cut **`884 µs → 7.9 µs`** | ✅ **3/3 runs 48/48 bit-identical** (`13 198 32 3782 42669 198 33 5402 ...` = `.\nA.Paris\nB.London\nC.Berlin\nD`, matching `llama.cpp`). `HBM 44/46/49 °C`, `39/41/39 W`, `0 UE / 0 CE / 0 DE`. |
| **L2** | **Hardware Op-Profile X-Ray (`VJ_VM_OP_PROFILE=1` + `VJ_XRAY_JSON`)** (`runs/ling32-pass2-opprof.json`) | Proved exact breakdown of `13.77 ms` GPU time: `standalone+launch` `5.15 ms` (37.4%), `GemvQ8` `2.633 ms` (19.1%, `1,143.6 MB/GPU @ 434 GB/s`), `Norm/HC/Q` `2.610 ms` (19.0% — 160 tiny `2560`-elem ops on 240 WGs), `ArTile` `1.398 ms` (10.2% — 77 ARs @ `18.2 µs`), `ActMul` `1.046 ms` (7.6% — 42 tiny `768`-elem ops on 240 WGs), `GridBar` `0.428 ms`, `Other` `0.304 ms`, `MoeComb` `0.200 ms`. | ✅ Directly exposed why raw M=1 was stuck at `73.1 tok/s` (NOT HBM bandwidth — 30% was tiny `Norm/ActMul/GridBar` on 240 WGs and 37% was `355` AQL launch gaps). |
| **L3** | **Built-in `blk.42` `nextn` MTP Head — End-to-End Execution Wiring** (`Pass-Ling-3k`) | Executes cleanly at **`1.57 ms/call`** (`RC=0`, `status=0`) after fixing 7 live wiring bugs (row-slice `@a:b` parsing in `m_resolve`, `MlaAbsorb`/`RmsF32(512)` sizing, `serial_side_va` GPU VA staging + `ed.experts`, `qk_rope=64` + `PagedKvStore`/`LatentAttention` fields, `128 B` distinct `GridBarrier` slots + `64 B` `serial_next_va` stride, `blk.42` expert upload format `VJ_Q4_DOT8`, serial-prefill KV sync). | ✅ **3/3 runs 48/48 bit-exact** to Pass-Ling-2, `0 UE/CE/DE`. **⚠️ BUT `accepted = 0/47` (see Failure F1 below).** |
| **L4** | **Inline BAR0 `__threadfence_system()` Fix in `vj_ling_straight_ar.hiph`** (`Pass-Ling-5a`, `Pass-Ling-5b`) | Fixed non-determinism & GPU hang completely: **`3/3` runs 48/48 token-identical** (`Pass-Ling-5a`: `89.7 tok/s` / `11.15 ms/tok`; `Pass-Ling-5b`: `90.5 tok/s` / `11.05 ms/tok`). | ✅ Restored 100% determinism and zero timeouts (`RC=0`). **⚠️ Output tokens still deterministically wrong (see Failures F2 & F3 below).** |

---

### ❌ What FAILED / Broke / Stalled on Ling-3.2-Air — and EXACTLY Why

| ID | Attempt | What Happened | Exact Root Cause (No Sugarcoating) | Status |
|---|---|---|---|---|
| **F1** | **Built-in `blk.42` `nextn` MTP Acceptance (`Pass-Ling-3` through `3k`)** | Ran 11 passes (`3`..`3k`). Passes `3`..`3i` failed with `r0.mtp.ready == false` or `status=1 (bad descriptor)` (7 bugs fixed one by one). Pass `3k` finally ran cleanly (`RC=0`, `1.57 ms/call`), **but `accepted = 0/47` (`mean_accept = 0.00`)** — every single draft token was wrong! | First worker (`oc-ling-blk42-parity` on `opencode` Free tier) hit its free API quota limit before finishing diagnosis. Suspected root causes in `r0.mtp` for `bailingmoe3`: `nextn.eh_proj` concat order (`[enorm;hnorm]` vs `[hnorm;enorm]`), `r0.mtp.hid_va` source/timing, `shared_head_norm` vs `output_norm`, rank-0-only `output.weight` vocab shard, or `blk.42` MLA/MoE wiring. | 🔄 `ds-ling-blk42-parity` (`vibe`) has patched `work/src` and is compiling `build-check` right now. |
| **F2** | **3-Kernel Straight-Line KDA+FFN (`vj_ling_straight.hsaco`: `kda_pre`, `kda_post`, `ffn_pre` + BF16 router, `Pass-Ling-4` through `4g`)** | **6 consecutive broken live runs:**<br>• `Pass-Ling-4/4b`: timed out (`status=2`) because `tl.direct_kernarg` re-uploaded frozen setup `ar.epoch=0` every token.<br>• `Pass-Ling-4c`: cut GPU time `13.77 → 11.80 ms` (`-1.97 ms`), but `push_slot()` in `vj_ling_straight_ar.hiph` wrote to local `d.rx` instead of peer `d.peer_rx[c]`! Garbage output.<br>• `Pass-Ling-4d`: fixed `push_slot()`, but `StepUploads::word()` silently dropped `ar_epoch_mirror` writes when `!capacity`! Still diverged.<br>• `Pass-Ling-4e`: fixed `StepUploads::word()`, STILL non-deterministic (`1/3` identical, `32 16 ...`).<br>• `Pass-Ling-4f` (`VJ_LING_STRAIGHT_KDA=0`, FFN-pre only): **2/2 deterministic** (`76.2 tok/s`), coherent `\nA.London\nB...` instead of `.\nA.Paris\nB.London` — exposed a bug in `vm_engine.cpp:3714` where dense layers `blk.0`/`blk.1` matched absorbed `attn_norm.weight` instead of `ffn_norm.weight`, skipping `ffn_norm` gamma on layers 0–1!<br>• `Pass-Ling-4g`: fixed `ffn_norm` + `in.k = w->cols`, changed `post_flags()` to `store4(glc slc)`, **STILL non-deterministic (`run0=[A]` vs `run1=[B]`) AND hung GPU 2 on run 2** → BACO reset → tripped `gpuq` `HOLD` + `mi50-guard` `TRIPPED`! | **Root cause of non-determinism + GPU 2 reset:** `vj_ling_straight_ar.hiph` omitted `__threadfence_system()` (mistakenly believing `vj_isa_scan` banned `buffer_wbinvl1_vol`). Because BAR0 payload is `COH-WC` (write-combining) and flags are `UC` (uncached), peer `UC` flags arrived before `COH-WC` payloads drained over PCIe, so peers reduced stale bytes from prior epochs. Adding `fence_system()` (`s_waitcnt vmcnt(0); __threadfence_system();`) in Pass-Ling-5a completely eliminated non-determinism and hangs. | ✅ Non-determinism & hang **FIXED**. ⚠️ Deterministic numerical mismatch in `kda_pre`/`kda_post` still open. |
| **F3** | **4-Kernel FFN-Fused (`vj_ling_ffn_post_q8` + `fn,fs` export in `vj_ling_ffn_pre_q8`, `Pass-Ling-5a` & `5b`)** | `Pass-Ling-5a` (`kda+ffn`): **3/3 deterministic**, `89.7 tok/s` (`11.15 ms/tok`, `357` launches), but **deterministic garbage** (`90121 3876 27702 41787 ...`).<br>`Pass-Ling-5b` (`VJ_LING_STRAIGHT_KDA=0`, FFN pre+post ONLY): **2/2 deterministic**, **`90.5 tok/s` (`11.05 ms/tok`)**, STILL **deterministic garbage** (`363 551 551 551 ...`). | **Two separate issues exposed:**<br>1. **Correctness:** `ffn_pre` (with `fn,fs` export) and/or `ffn_post` has a deterministic math/pointer bug (in `Pass-Ling-4f`, `ffn_pre` alone without `fn,fs`/`ffn_post` was coherent, whereas `Pass-Ling-5b` with `fn,fs` + `ffn_post` produced `363 551 551 ...`).<br>2. **Speed shortfall (`89.7–90.5 tok/s` vs `171–202 tok/s` sim projection):** Launches only dropped `397 → 357` (not `315`), `vj_ling_ffn_pre_q8` had all 512 WGs redundantly writing `fn_q/fn_sc`, `kda_pre + kda_post` actually *slowed* decode slightly (`90.5` without KDA vs `89.7` with KDA!), and `120` `vj_ling_kq_*` launches + `35` `kda_recur` + `40` `router` + bytecode LM head still dominate. | 🔴 **OPEN** — needs X-Ray + offline CPU diff of `ffn_post`/`fn,fs` & `kda_pre/post` before more GPU runs. |
| **F4** | **Projected `171–202 tok/s` Raw M=1 from `calibrated_ds41_sim.py`** | Simulator predicted `4.94–5.82 ms` (`171–202 tok/s`) once `vj_ling_straight` + BF16 router + straight LM head were wired. Live silicon hit `11.05–11.15 ms` (`89.7–90.5 tok/s`). | Simulator assumed straight-line LM head, zero redundant `vj_ling_kq` launches (`gu+rq` fused), and full HBM2 saturation on `vj_ling_straight`, whereas live `Pass-Ling-5` still has **357 launches/tok** (each AQL launch gap + `vj_ling_kq` 3-launch chain + `kda_recur` + bytecode LM head + 77 BAR0 ARs). | ⚠️ Simulator must be recalibrated once Pass-Ling-5 is coherent & X-Rayed. |

---

## 2. Earlier Campaign (HY4-Flash IQ2 + Offline Math/Compression Research) — Full Summary

### ✅ What WORKED (Verified on 3× MI50 or Real Weights)
- **HY4-Flash raw M=1 decode**: lifted from ~30 tok/s → **81 tok/s** on 3× MI50 using specialized kernels (`165/171` specialized), BAR0 push-only dual-BAR AllReduce (`~18–19 µs/AR`), `rmsnorm_absorb`, `VJ_BATCH_INPUTS=1`, and DP4A/IQ2 optimizations.
- **PW-10 Combined Reduction**: bit-identical on real-weight CPU tests.
- **IQ2 Delayed Rescaling (Astra)**: 66.67% fewer logical rescaling groups (`580M → 193M`), relative diff `~1.1e-7` on 73,728 real rows, fits in `int32` (`max 5.4M`). *(CPU verified; not yet live-benchmarked on GPU.)*
- **Four Russians Signed Pair LUT (576 B/tile) & Magnitude LUT (192 B/tile)**: mathematically fits in LDS (reopened vs rejected 324–972 KiB full LUT). *(Offline only.)*
- **Order-Preserving Paired Loads (PW-RL5)**: 0/755,712 bitwise mismatches on CPU arithmetic check. *(Offline only.)*
- **NF4 Hadamard Compression (PW-23)**: beat linear Hadamard Q4 on 24/24 real `attn_gate` vectors (`8.467%` vs `9.552%` error, 4.5 bpw). *(Lossy experimental track only.)*

### ❌ What FAILED / Dead-Ended — and EXACTLY Why

| ID | Attempt | Why It Failed / Was Rejected |
|---|---|---|
| **D1** | **Unified Synthetic Pilot ("200–300 tok/s" early projections)** | Astra's audit proved the pilot only executed **323.5M** scalar expert weight products vs **4,643.1M** required by real HY4 selected experts (**14.35× workload discrepancy**). Synthetic numbers were invalid for real-model speed claims. |
| **D2** | **HY4-Flash M=64 Batched Prefill (`Pass-28c` / `Pass-28d`)** | `kfd_runtime.cpp:1330` allocates a **2,048-packet AQL ring**. At `M=64`, `hy4_hybrid` emitted >3,300 packets in one chunk (2,624 `MoeIq` dispatches alone), overflowing the ring. Even at `M=6`, `Pass-28d` froze the PC (hard reboot required). |
| **D3** | **HY4-Flash `Pass 21c` Batched Prefill** | Never actually activated — all 3 ranks rejected `EngramDesc.x` at op 56 and silently fell back to serial prefill. |
| **D4** | **HY4-Flash IQ2 Bandwidth Ceiling** | Fundamental format bottleneck: GGUF `IQ2` LUT dequant burns ~12 VALU/byte on `gfx906`, capping real streaming to ~150 GB/s vs ~550–680 GB/s for native `v_dot8_i32_i4` (`W4A4_dot8` / `VJ_Q4_DOT8`) or `Q8_DP4A`. Led to pivoting test focus to Ling-3.2-Air (`Q4_K_M`) and next to DeepSeek-V4.1-Flash-1214 (`VJ_Q2/Q3_DOT8`). |
| **D5** | **Rank12 / Tile12 / Dict8 Router Compression (Relay)** | • **Dict8 (`DE-RL1`)**: exception payload alone was 76.14 MB → **18.43% LARGER than BF16**.<br>• **Rank12**: saved 31.75 MB vs BF16 offline (`97.23 MB` vs `128.97 MB`), but **regressed in actual GPU hardware bakeoff** due to popcount/addressing overhead. BF16 router remains the winner. |
| **D6** | **Adjacent Paired Reduction (`DE-RL2`) & Reordered Accumulation (`PW-OM2`)** | Changed **7,856 / 7,872** normalized router expert weights (even when expert IDs matched!) and changed **1,074 / 3,072** FP32 components in `PW-OM2`. Rule: **always preserve exact reduction trees**. |
| **D7** | **Independent Q8 Entropy Coding (`DE-RL3`)** | Full 84-tensor `attn_gate`/`attn_output` census proved ideal Shannon bound is only **6.89%–7.47%** reduction before indexing/decompression overhead — cannot hit double-digit savings. |
| **D8** | **Full Four Russians LUT (324–972 KiB)** | Exceeded MI50's 64 KiB LDS per CU. |
| **D9** | **Attention-Output Dynamic Sparsity (`DE-FL2`) & Tensor-Train Folding (`DE-FL1`)** | Insufficient block sparsity / excessive accuracy loss & overhead on real activations. |
| **D10** | **Full Persistent Megakernel + Unbounded GPU Polling** | Violates `gfx906` code-size/occupancy gates (VGPR spills) and risks unpreemptible GPU hangs (KFD queue preemption failure → BACO reset / PC freeze). |

---

## 3. Hard Engineering Rules Learned (Mandatory for All Future Sessions)

1. **NEVER omit `__threadfence_system()` in BAR0 AllReduce (`COH-WC` payload + `UC` flag)** — `vj_isa_scan` does NOT ban `buffer_wbinvl1_vol`, and without it peers read stale payload bytes over PCIe (causing non-determinism and hangs).
2. **NEVER rely on CPU-only unit tests of isolated kernels to assume end-to-end plan wiring is correct** — always check `rms_absorb` ordering, `in.k == w->cols`, `tl.direct_kernarg == nullptr` when `epoff >= 0`, and `StepUploads::word()` `!capacity` fallback.
3. **NEVER exceed the 2,048-packet AQL ring in a single chunk** (`kfd_runtime.cpp:1330`).
4. **ALWAYS isolate 1 kernel at a time with A/B toggles** (`VJ_LING_STRAIGHT_KDA=0`, `VJ_LING_STRAIGHT_FFN=0`) AND run **`VJ_VM_OP_PROFILE=1` X-Ray** before writing the next optimization — never stack 4 unverified kernels in one pass.
5. **ALWAYS report raw M=1, prefill, and speculative MTP separately**, with both CLI `tok/s` (`N / decode_ms`) and corrected `(N-1)`-step `steps/s`, and **NEVER present simulator projections as measured speeds**.

---

## 4. DS41 Session Audit — 6 Concrete Traps & Fixes (2026-12-14)

1. **Single-thread `fence_system()` (why `kda_pre+post` slowed `90.5 → 89.7 tok/s`)**: Calling `fence_system()` (`__threadfence_system()` / `buffer_wbinvl1_vol`) inside `push_tile()` flushed L1/L2 across all 256 threads × 54 WGs redundantly. **Fixed** in `vj_ling_straight_ar.hiph`: `push_tile()` uses `wait_vm0()` only; `fence_system()` runs on `tid == 0` ONLY in `post_flags()` and `wait_tile()`. Verified `0 B` spill, `max vgpr_count=42`, `lds_dword=0`.
2. **Single-writer `fn_q/fn_sc` in `vj_ling_ffn_pre_q8`**: All 512 WGs were racing on the same global `fn_q/fn_sc` buffer without a barrier. **Fixed** in `vj_ling_straight.hip`: restricted `fn_q/fn_sc` writes to `if (wg == 0u)`.
3. **`blk.42` MTP `0/47` acceptance top 2 suspects**: (a) Rank-0-only `argmax` over 1/3 shard of `output.weight` (52,395 of 157,184 vocab) instead of TP=3 Tropical Argmax or replicated head; (b) `rope_pos` / `(h_t, embed_{t+1})` off-by-1 pairing.
4. **Why `Pass-Ling-5b` hit `90.5 tok/s` vs `171–202 tok/s` sim**: `120` `vj_ling_kq` + `40` router + `35` `kda_recur` + bytecode LM head (`142.75 MB/GPU`) + `77` ARs were still untouched; fusing FFN alone can only remove `~2.5 ms` (`13.7 → 11.1 ms`, matching measured `11.05 ms`). Highest-ROI next win on Ling is **straight-line LM head** + cutting the 3-launch `vj_ling_kq` chain.
5. **Hard 2,048-packet AQL ring guard (`kfd_runtime.cpp:1330`)**: At 357 launches/tok, `M=1..3` fits (`<= 1,071 < 2,048`), but `M >= 6` (`2,142 > 2,048`) silently overflows the ring and hard-freezes the PC. Must add an explicit assert/ring-flush guard before ever increasing `M`.
6. **`gpuq` & `vegajet` CLI footguns**: `gpuq --cards` takes physical IDs (`--cards 0,1,2`), NEVER a count (`--cards 3` is rejected); `vegajet bench` uses `--n-predict`, not `--tokens`.

---

## 5. Opus Wall #2–#4 Isolated Silicon A/B Results (2026-12-14)

- **Pass-Ling-6a (`opus-ling-straight-lmhead`: `vj_vm_head_straight_b32`, `VJ_LING_STRAIGHT=0`)**:
  - **Parity:** ✅ 3/3 runs 48/48 bit-identical to Pass-Ling-2 (`13 198 32 ...`).
  - **Speed:** `66.2 tok/s` CLI (`15.10 ms/tok`, `64.8 steps/s`) vs Pass-Ling-2 `73.1 tok/s` (`13.68 ms/tok`) → **`+1.42 ms` regression** (62 VGPR lower CU occupancy + extra split dispatch `355 → 356`). **Verdict: Keep OFF (`VJ_LING_STRAIGHT_HEAD=0`).**
- **Pass-Ling-6b (`opus-ling-fuse-kq`: `vj_ling_kq_gu_q8_*`, `-40` launches `355 → 315`, `VJ_LING_STRAIGHT=0 VJ_LING_STRAIGHT_HEAD=0`)**:
  - **Parity:** ❌ **Non-deterministic (`1/3` runs token-identical)** (`13997 13 ...` vs `30 198 ...` vs `13 198 32 5187 ...` — coherent text, indicating a subtle LDS/warp reduction race in `gu_q8_body`).
  - **Speed:** `45.8–59.7 tok/s` CLI (`16.76–21.85 ms/tok`) vs Pass-Ling-2 `73.1 tok/s` (`13.68 ms/tok`) → **`+3.1 to +8.2 ms` regression** (54 VGPRs + in-kernel LDS sync per expert WG crushed CU occupancy). **Verdict: Keep OFF (`VJ_LING_KQ_FUSED=0`).**
- **Pass-Ling-5e (`ds-ling-straight-parity-fix`: `load16` `=&v` + `vmcnt(0)` fix in `vj_ling_straight_ar.hiph`, all 4 `vj_ling_straight` kernels)**:
  - **Parity:** ❌ Still deterministic garbage (`90121 3876 27702 41787 ...`, bit-identical to Pass-Ling-5a) even with the real `load16` ISA fix verified live (`3/3` identical, `90.0 tok/s` / `11.11 ms/tok`). Upstream bug in `vj_ling_straight` remains unisolated.
- **Pass-Ling-3m (`ds-ling-blk42-parity`: 5-bug fix for `blk.42` `nextn` MTP, `VJ_LING_STRAIGHT=0 VEGAJET_MTP_K=1`)**:
  - **Parity / Acceptance:** ❌ Still **`accepted = 0/47` (`mean_accept = 0.00`)** and `2/3` runs identical (`45.1–65.3 tok/s`). Next suspects: `eh_proj` format (`Q8` vs `W4`) and `VEGAJET_MTP_EXPERT_Q8`.
- **Unapplied deliverable ready offline:** `opus-ling-fuse-router` (`genesis-v2/opus-ling-fuse-router/ling_fuse_router.patch`, fuses `vj_ling_group_router_top8_kernel` into `vj_ling_ffn_pre_q8`, `-40` launches, `38` VGPRs, `0` spills) — NOT applied yet because `vj_ling_ffn_pre_q8` / `vj_ling_straight` is still producing garbage.

---

## 6. Final Checkpoint Verdict — Why We Are NOT Hitting `150+ tok/s` Yet

**Best verified coherent live baseline on Ling-3.2-Air-Q4_K_M (`bailingmoe3`, TP=3, 3× MI50):**
- **Pass-Ling-2 (`VJ_LING_STRAIGHT=0 VJ_LING_STRAIGHT_HEAD=0 VJ_LING_KQ_FUSED=0 VEGAJET_MTP_K=0`)**: **`73.1 tok/s` CLI** (`13.68 ms/tok`) / **`71.58 steps/s` corrected** (`13.97 ms/step`), **`3/3` runs 48/48 bit-identical** to `llama.cpp`, `0 UE / 0 CE / 0 DE`.

**Why every single follow-up optimization attempt failed to beat `73.1 tok/s` coherently:**
1. **Occupancy vs. Fusion trap on `gfx906` (MI50)**: MI50 has 64 KiB VGPRs/SIMD; jumping from `<= 40–48` VGPRs to `54–62` VGPRs (as happened in `vj_vm_head_straight_b32` at 62 VGPRs and `vj_ling_kq_gu_q8` at 54 VGPRs) cuts active waves/CU in half and **slows** HBM2-bound kernels down by `+1.4 to +8.2 ms`, completely erasing the saved AQL launch gaps.
2. **Offline CPU-emulated parity != Live gfx906 silicon parity**: Every worker (`ds-ling-wire-straight`, `ds-ling-wire-ffn-fused`, `ds-ling-straight-parity-fix`, `ds-ling-blk42-parity`, `opus-ling-fuse-kq`) passed offline CPU tests and `vj_hsaco_gate`, yet broke on live 3× MI50 silicon (PCIe BAR0 `COH-WC` vs `UC` fencing, LLVM machine scheduler hoisting `v_cvt_f32_f16` above `s_waitcnt`, subtle warp/LDS races, or `r0.mtp` weight-format mismatches).
3. **Architecture ceiling of `bailingmoe3` on 3× MI50 without a unified super-kernel**: Even when `vj_ling_straight` ran at `90.7 tok/s` (`11.03 ms/tok`, non-coherent), **357 launches/tok** + **77 PCIe BAR0 AllReduces (`1.40 ms`)** + **bytecode KDA/MLA/LM-head** kept it nowhere near the simulator's `171–202 tok/s` projection (which assumed zero launch-gap tax and full HBM2 saturation).
4. **Recommendation for next session**: Do NOT keep bolting individual patches onto `bailingmoe3` without a single-layer GPU tensor-dump diff (`VJ_DUMP_LAYER=0`) against `llama.cpp`. For `DeepSeek-V4.1-Flash-1214`, enforce: (a) **strict `<= 44` VGPR ceiling** on all streaming kernels so fusion never regresses occupancy, (b) **live 1-layer tensor diff** before full-model runs, and (c) **zero stacked unverified patches**.


---

## 2026-12-15 Wave 6–8 Blitz Update (`Ling-3.2-Air-Q4_K_M`, 3× MI50 TP=3)

### Verified Live 3× MI50 Winners
- **`verified-src-v15`** (`ds-v5-07-top8-fast-dpp`): Wave64 DPP bitonic `fused_router_top8` (`-0.40 ms` / `+4.1 tok/s`) → **Raw W4 `110.3 tok/s`** (`9.07 ms/tok` CLI, `9.114 ms` GPU, `2/2` bit-identical), **MTP W4 `122.5 tok/s`** (`K=2, VERIFY=3`, `0.60` accept).
- **`verified-src-v16`** (`ds-v7-06-ffn-pre-shared-only-48wg`): Kept `router=128` fast + `n_gu=64` resident in `[router | n_gu | shared]` order and shrunk **only** `shared` `192 → 48 WGs` (`240 WGs` total = 100% CU-resident at `t=0`, zero device-code change) → **Raw W4 `111.2 tok/s`** (`8.99 ms/tok` CLI, `9.059 ms` GPU, `259.9 ms` prefill, `2/2` bit-identical — broke the `9.00 ms` barrier!).

### Diagnosed Dead-Ends & Mechanical Safety Upgrades (Do NOT Repeat)
- **3-for-3 Inline-Asm `buffer_load_*` + manual `s_waitcnt vmcnt(>0)` Ban:** `ds-v5-08` (hang), `ds-v6-02` (`8.994 ms` then `NaN` at step 28 — `gfx906` has no separate `vscnt`, so prior-row stores increment `vmcnt`), and `ds-v6-05` (UTCL2 page fault `0x0000a02080b30000` on all 3 GPUs). Mechanically hard-banned in `tools/vj_strict_gate.py` (auto-scans `vj_ling_*.hip*`, verified red on `ds-v6-05`, green on LLVM-builtin `ds-v7-03`).
- **`ds-v6-04-shared-order-only` (moving `n_gu` LAST):** `2/2` bit-identical, zero hang, regressed `+0.217 ms` (`108.2 tok/s`) — `[router | n_gu | shared]` MUST be preserved so `n_gu` fires immediately at `t=router+top8`.
- **`ds-v7-01-ffn-pre-240wg-resident` (halving `router` 128→64 WGs):** `2/2` bit-identical, regressed `+0.093 ms` (`109.9 tok/s`) — halving `router` delays `top8` + `routed_gu`.
- **Flat `--raw --warm-arms` / MTP W4 candidates (reverted cleanly):** `ds-v7-03` (MLA W4 LLVM-builtin row2, `109.8 tok/s`), `ds-v7-07` (`kda_pre` two-row, `108.2–111.0 tok/s`), `ds-v8-04` (`kda_recur` wide, `111.0–111.6 tok/s` vs flanking `111.5–111.8`), `ds-v7-04` (`ffn_down` subwave, `111.2–112.3 tok/s` vs flanking `111.7–112.1`), `ds-v8-02` (`router+shared` 2-row, `109.8–110.1 tok/s`, `+0.15 ms` regression), `ds-v7-05` (ballot expert-union, `120.4 tok/s`), `ds-v8-06` (`blk.42` 2-row draft, `121.6 tok/s`).

### Staged & Ready for Immediate 3× MI50 Verification Once `gpuq` Clears
- **`ds-v7-08-mtp-fr-spec-cascade` (built into `$EXP/build/vegajet`):** `VEGAJET_MTP_SHORTLIST=32768` (4.8× smaller `blk.42` draft head, ~0.9–1.0 ms/cycle saved + W4 tropical head on all 3 ranks) + `VEGAJET_SPEC_CASCADE=1` (Zero-Tax Suffix Cascade, `min_confidence=0.0`, `min_confident=1`, deferred `blk.42` catch-up; `test_spec_cascade` 1592/1592 PASS, `test_fr_spec` 275/275 PASS).
- **`--raw --warm-arms` Batch #3 ready:** `ds-v8-09` (`lm_head_w4` 35V 6-wave), `ds-v8-10` (`mla_latent` 26–39V 6-wave), `ds-v8-03` (`pre_gu.hsaco` / `kq_gu` 31–36V 6-wave).
- **Still cooking offline:** `ds-v8-01` (`routed_gu` 6-wave builtin), `ds-v8-05` (`M=4..6` batched verify), `ds-v8-08` (`kq_gu` Q4_K/Q6_K inner dot4 dequant).

## Final Ling-3.2-Air Verified Release (`verified-src-v25-final`, 2026-12-16)
All numbers live-verified on 3x MI50 (TP=3, `gpuq managed`, `0` GPU faults, `3/3` token-identical, hardened `vj_strict_gate.py` 0 spills / 0 banned asm):
- **Raw M=1 Dense W4 (`VEGAJET_DENSE_W4=1` + `VEGAJET_MOE_W4_DOT8=1` + `VEGAJET_ROUTER_Q8=1`):** **`121.5 tok/s`** (`8.23 ms/tok`, `8.292 ms` GPU MRI) — up from `102.3 tok/s` (`+19.2 tok/s` / `+18.8%`).
  - `ds-v11-10` Fast MLA W4 (`27–39 VGPR` 6-wave): `115.4 → 116.6 tok/s` (`-0.18 ms` on just 7 MLA layers → **~8× multiplier on DS4.1-1214**!).
  - `ds-v11-02` `VEGAJET_ROUTER_Q8=1` (`v_dot4_i32_i8` router on `s_q`): `116.6 → 116.7 tok/s` (clean M=1 opt-in).
  - `ds-v11-01` `VEGAJET_MOE_W4_DOT8=1` (Q4_K routed MoE → native 4.5 bpw XOR-8 `VJ_Q4_DOT8`, `ffn_post_kq_w4_12 = 31 VGPR` 6-wave): **`116.7 → 121.5 tok/s`** (`+4.8 tok/s` / `-0.34 ms` single-shot jump!).
- **Code/Agent MTP + Zero-Tax Suffix Cascade (`K=2, V=3`, `VEGAJET_SPEC_CASCADE=1`):** **`136.9 tok/s`** (full sharded 3-GPU head, `58/76 = 0.76` mean accept) / **`129.9 tok/s`** (`3/3` token-identical with `VEGAJET_MTP_SHORTLIST=32768` + `/srv/dev-bulk/vj-swarm/ling_fr_spec_32k.txt` + `ds-v11-07` solo rank-0 fused `blk.42` + `ds-v10-02` direct BAR0 verify-M).
- **Prose MTP (`K=2, V=3`):** **`122.5 tok/s`** (`0.60` mean accept, full sharded head) / **`108.2 tok/s`** (solo rank-0 32K shortlist).
- **Audit Fixes & Key Lessons Locked In:**
  1. `kVerifyMaxM=6` bumped `vj_ling_verify_m.hsaco` LDS `12 KB → 16.1 KB`, costing `+2.5 ms/step` (`-16.3 tok/s` on `M=3`). Reverted cleanly to lean `M<=4` + `ds-v10-02` direct BAR0 (`12.0 KB` LDS, recovered `+9.3 tok/s` immediately).
  2. `VEGAJET_MTP_SHORTLIST=32768` MUST use a real English+Code frequency table (`VEGAJET_FR_SPEC_TABLE=/srv/dev-bulk/vj-swarm/ling_fr_spec_32k.txt`, restored `mean_accept 0.43 → 0.76`) AND be sharded across 3 GPUs (`10,944` rows/GPU) rather than solo Rank 0 (`32,768` rows on 1 GPU) on TP=3.
  3. Fixed `mtp_sync_slot(pos0)` off-by-1 (`p0 - 1 → p0`) for non-serial batched drafters (`ds-v11-13`) — directly prevents chained MTP drift on **DeepSeek-V4.1-Flash-1214**.

## DeepSeek-V4.1-Flash-1214 Overnight Safe Mode Bring-Up (`feat/ds41-1214-v25` @ `dc20445`, 2026-12-16)
- **Track A (40L Recipe D Pack + Engram) — 100% Complete & Verified:**
  - `$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d/`: `87.948 GiB` (`pack-0000.vjdata`), `pack.json`, `pack.idx` (`--write-index` + `--verify-index` + `--verify-pack` PASS: `13.29B` weights checked, **`0.991125` end2end cosine**, `0.134118` relL2, `136/384` RAZOR experts, `2.377 GiB` 3-layer DSpark preserved, `4` external Engram tables `188.83 GiB` on `$MNT/h/models-engram/deepseek-v4.1-flash-1214/`, symlinks for `tokenizer.json` + `encoding/`).
  - Fixed `vj_fp8_pack.cpp:1213` external-table bug (removed `Kind::Embed` filter + externalized companion `.scale`, eliminating `std::bad_alloc` on 101.5 GB Engram shards).
- **Track B (Engine Integration, AGY1 Gates & Live Silicon Proof):**
  - Ported DS41 onto `verified-src-v25-final` (`feat/ds41-1214-v25` @ `dc20445`), eliminated `VJ-E0019` (`models/ds41_pack_binder.cpp`), wired Opus §3 parity-clean CSA attention (`vj_ds41_csa.hsaco` + `vj_ds41_csa_attn.hsaco`, closing A1–A15), Opus §4 Engram (`vj_ds41_engram.hsaco` 18 VGPR + `EngramHost` two-region `io_uring(O_DIRECT, READ)` bit-exact `192/192` on real shards 47–48, closing E1–E11), and all 5 `AGY1-DEEP-AUDIT` mechanical gates (`s_bfe_i64 == 0`, ELF `hidden_block_count_x` vs host `kernarg_bytes`, `dispatches*M < 2048`, `grid_x % wg_x == 0`, `VA != 0`, per-launch `SHA256SUMS`, 13/13 red-then-green PASS).
  - **First Live 3x MI50 DS4.1 Run (`ds41-mini13/pack-d-w4`, `task-944`, `exit 0`):** `2/2` bit-identical sweeps, `0.003–0.007 ms` 3-card tail skew, `102/102` SHA-256 HSACOs verified, `0` GPU faults, `0` UE/CE/DE ECC, `43 °C` HBM.
  - **40L VRAM Fit Solved Offline (`43757d9` / `dc20445`):** Replicated BF16 `wo_a` (`2.500 GiB/rank`) pushed Rank 0 to `31.755 GiB > 30.5 GiB` arena (`30.9 GiB` KFD cap). Native FP8 `wo_a` (`VJ_DS41_WOA_FP8=1`, `fp8_mt1` 40 VGPR, bit-exact `relL2=0`) cut `-1.249 GiB/rank` -> **`30.506 GiB/rank`**, proven offline by `test_ds41_40l_vram_fit` to fit `VEGAJET_VRAM_ARENA_GIB=30.8` with **`301 MiB` free per rank** (`gpuq` left idle & `managed` per Overnight Safe Mode 2-failure stop rule).
- **Staged Offline Wave-1 Gated Optimization Suite (Ready for Morning):**
  - `w1-moe-k7-q3-opus-spec` (`vj_ds41_k7_gu` 38V + `vj_ds41_k7_down` 47V `tile_rows=88` `direct_push_3()`), `s0g-dpp-router-384` (34V Wave64 DPP bitonic), `w1-prefill-and-splitkv-port` (14 gated kernels: Q8 GEMM, 7-WG Split-KV V=K MLA, Flash-MLA prefill, grouped Q3+W4 MoE prefill), `w1-dspark-verify-m4-m6` (separated `M<=4` `<=9.9 KB` LDS vs `M=5..6` `<=14.8 KB` LDS), `s0f-frspec-ds41-table` (`ds41_fr_spec_32k.bin`, 98–99% coverage), `s0c-dspark-golden-lower` (`dspark_golden.npz` 77/77 bit-exact on real shards 44–46), `s0d-w30-w31-gate-bench` (`bench_op_ds41.cpp`).

## DeepSeek-V4.1-Flash-1214 (40L Recipe D + Real 203 GB Engram, 3x MI50 TP=3) — Live Silicon Progression (2026-12-16)
| Tag / Commit | Key Levers Added | 40L Raw M=1 | Step Wall / GPU / Host | VRAM / Rank | Parity |
|---|---|---:|---:|---:|---|
| `verified-src-ds41-v1` (`5b8f589`) | Coherent 40L baseline + FP8 `wo_a` + real `io_uring` Engram | **7.66 tok/s** | 134.74 / 130.02 / 4.72 ms | 30.51 GiB (`30.9` arena) | 3/3 bit-identical (`151 B`) |
| `verified-src-ds41-v2` (`1b801b4`) | `VJ_DS41_K7_MOE=1` + `VJ_DS41_ROUTER_DPP=1` + `VJ_DS41_ENGRAM_T0=1` | **8.03 tok/s** | 124.50 / 124.21 / 0.27 ms | 30.51 GiB (`30.9` arena) | Coherent `"Paris."`, `-94%` host Engram |
| `verified-src-ds41-v4` (`6a6d094`) | `39V wo_a` + `37V VJ_DS41_TRUNK_GEMV=1` + `VJ_DS41_HC_FUSED=1` | **19.13 tok/s** | 55.27 / 54.40 / 0.87 ms | 30.51 GiB (`30.9` arena) | 2/2 bit-identical, matches `v1` first 10 tok |
| `verified-src-ds41-v5` (`5921af7`) | 240-WG `hc_pre_fused` (`40V`) + `rmsnorm_absorb` fix + `40V k7_moe-a` + `VJ_DS41_WOA_TP3=1` + `24V VJ_DS41_RMS_QUANT=1` + chunked AQL submit | **30.88 tok/s** (**4.03×**) | **32.38** / 32.94 / 0.72 ms (`0.036 ms` skew) | **29.11 GiB** (fits stock `30.5` arena, `+1,425 MiB` free!) | **2/2 & 151/151 byte-identical to `v1`**, 0 UE/DE |
| `verified-src-ds41-v6` (`e2c08bd`) | `36V` 4-way Split-KV `vj_ds41_csa_attn` (`+21.2%` @ `ctx=256`) + Wave-4 fusions (`RMS_PAIR`, `K7_HC_POST`, `RING_FUSE`, `ROPE_FUSE`, `912 -> 736` dispatches) + AMDA pre-baked AQL | **33.51 tok/s** (**4.37×**) | **29.84** / 30.19 / 0.63 ms (`0.045 ms` skew) | **29.11 GiB** (stock `30.5` arena) | **2/2 & 151/151 byte-identical to `v1`**, 0 UE/DE |
| `verified-src-ds41-v7` (`1bef720`) | `wo_b` trunk GEMV (`0 vj_vm_mla_block`) + `VJ_DS41_FAST_HEAD=1` (`0 vj_vm_attn_block`, `0.248 ms` vs `0.58 ms`) + `VJ_AQL_PREBAKED=1` + `VJ_DS41_TAG_MRI=1` (`s_memrealtime()` zero-sync profiler) | **33.81 tok/s** (with TAG_MRI on; **28.0 ms** GPU) | **29.58** / **28.02** / 0.63 ms | **29.11 GiB** (stock `30.5` arena) | **2/2 & 151/151 byte-identical to `v1`**, 0 UE/DE |

- **First True Zero-Sync 40L `s_memrealtime()` MRI (`v7` @ `1bef720`, `pos=6`, `total = 28.02 ms`):**
  1. `vj_ds41_csa_attn` (40×): **4.95 ms** (`123.8 µs/call`, 17.7%) — loops `640` slots even at `pos=6` + 4-way split-KV global barrier!
  2. `vj_ds41_trunk_gemv_b` (162×): **3.57 ms** (`22.0 µs/call`, 12.8%)
  3. `vj_ds41_hc_pre_fused` (80×): **2.89 ms** (`36.2 µs/call`, 10.3%) — `245 KB` L2-resident data taking `36.2 µs`!
  4. `vj_router_sqrtsf_topp_r3k6` (40×): **2.50 ms** (`62.5 µs/call`, 9.0%) — `1.39 MB` BF16 at `22 GB/s`!
  5. `vj_ds41_k7_gu` (40×): **2.37 ms** (`59.2 µs/call`, 8.5%) — `22.4 MB` at `378 GB/s`
  6. `olora_wo_a_fp8_kernel` (40×): **2.06 ms** (`51.5 µs/call`, 7.4%) — `11.9 MB` at `231 GB/s` (note: `VJ_DS41_WOA_37V=1` was `-3.8%` slower than `39V`, keep `WOA_37V=0`)
  7. `vj_ds41_hc_post_ar_fused` (40×): **2.01 ms** (`50.3 µs/call`, 7.2%)
  8. `vj_ds41_k7_down` (40×): **1.64 ms** (`41.0 µs/call`, 5.9%)
  9. `vj_ds41_ring_fuse` (40×): **1.16 ms** (`29.0 µs/call`, 4.1%)
  10. `vj_ds41_head` (1×): **0.25 ms** (`0.9%`) — `< 0.8 ms` threshold, so Plasm 2-bit LM-head screen is skipped.
| `verified-src-ds41-v8` (`0844d78`) | 6 Wave-7 wins: single-pass online-softmax CSA (`2.24×`), 25-WG `hc_pre_fused` (`1.86×`), DPP bitonic router (`1.94×`), 38V 512T `k7_gu` (`1.37×`), coalesced BAR0 `hc_post_ar_fused` (`1.68×`), 23V `float4` `ring_fuse` (`1.69×`) | **46.52 tok/s** (**6.07×** over `v1`! With `TAG_MRI=1` on) | **21.50** / **21.26** / 0.63 ms | **29.11 GiB** (stock `30.5` arena) | **2/2 & 151/151 byte-identical to `v1`**, 0 UE/DE |
| `verified-src-ds41-v9` (`e5b9dd8`) | `w8-csa-attn-ultra` (`31beda9`: `csa_attn` `55.8 -> 31.1 µs/call`, `3.72×` over `v7`, `+63.3%` @ `pos=256`!) + uninstrumented `TAG_MRI=0` | **50.11 tok/s** (**6.54×** over `v1`!) | **19.96 ms/tok** (prefill `101.5 ms`, decode `638.6 ms` / 32 tok) | **29.11 GiB** (stock `30.5` arena) | **2/2 & 151/151 byte-identical to `v1`**, 0 UE/DE |
| `verified-src-ds41-v10` (`0b88a8b`) | `v7` `k7_down` restored (`8a59c23`) + `VJ_DS41_FUSE_QKV=1` (`be311eb`) + `VJ_DS41_FUSE_ROPE_RING=1` (`0b88a8b`) (`776 -> 696` dispatches/tok) + `w9-dspark-live-40l` (`1cd0581`, `VERIFY=4 + K7_HC_POST=1`) | **51.48 tok/s** (**6.72×** over `v1`!) | **19.42 ms/tok** (prefill `98.4 ms`, decode `621.6 ms` / 32 tok) | **29.11 GiB** (stock `30.5` arena) | **2/2 bit-identical (`153 B`)**, 0 UE/DE |
- **Hardware Safety Stop (2026-12-16 16:15):** First live test of `VJ_DS41_FAST_PREFILL=1 VJ_DS41_PREFILL_M=16 VJ_DS41_K7_HC_POST=0` (`a83c1ab`) on `ds41-mini13` hung GPU 1 (`amd-smi` `EDGE/HOTSPOT/MEM: N/A`, `0` ECC UE/DE) and tripped `gpuq` (`closed: HOLD: safety latch`, `$HOME/local-ai/run/TRIPPED`, `gpuq recover --dry-run --json` -> `refused-unsafe`). **Do NOT re-run `VJ_DS41_FAST_PREFILL=1` on live GPUs** until `prefill_chunk_ds41`'s per-token `hc_post_ar_fused` BAR0 epoch / `system_collective` fence ordering is audited offline.
- **Offline Post-Halt Sprint (`verified-src-ds41-v10` `0b88a8b` -> `feat/ds41-1214-v25` `d5d4848`, 2026-12-16, ZERO GPU Touch):**
  - **Root Cause & Permanent Fix of GPU-1 Hang (`0687092` + `8b130a8`):** `submit_batch_dispatches` allowed KFD to chunk rank 0's `M=16` prefill (`>1536` packets) and wait on chunk 0 BEFORE ranks 1 & 2 submitted chunk 0 (classic 3-rank BAR0 AllReduce deadlock), plus missing `system_collective=1` fence scope and reused-VA `value_sizes` lookup in `k7_hc_post`. Fixed with lockstep multi-rank AQL chunks (`<1536` packets), `system_collective=1`, monotonic epochs, and `ar_tiles <= 64` across prefill, verify, and decode (`test_ds41_prefill_safety` + `test_ds41_verify_bar0_safety` PASS).
  - **Recalibrated Simulator & Roadmap:** `calibrated_ds41_sim.py` recalibrated to live 40L `v8`/`v9`/`v10` (`+1.81% / +2.20% / +1.91%` fit; all 10 real 3x MI50 runs within `±0.0%–4.1%`), ablations documented in `/srv/dev-bulk/vj-ds41-swarm/SIM_ROADMAP.md`.
  - **All 10 Offline Priority 1–3 Lanes Merged, Strictly Gated & CPU-Verified (100% opt-in toggles, `122` HSACOs in `SHA256SUMS`, `38/38` `ctest` PASS, `tools/privacy_audit.sh` PASS):**
    - Priority 1 (DSpark + Suffix): `VJ_DS41_VERIFY_DEDUP=1` weight-major expert-union dedup (`vj_ds41_verify_m4` `<=10.2 KB <= 12 KB` LDS, `vj_ds41_verify_m6` `<=15.3 KB < 16.1 KB` LDS, `abebd89`), `VEGAJET_DSPARK_P_MIN=0.65` + 3-way striped 32K FR-Spec + Suffix Cascade `M<=6/8` (`d391d7d`), `VJ_DS41_SCRATCH_ALIAS=1` (`d5d4848`, `29.97 GiB/rank` with DSpark fits `30.5 GiB` arena with `+542 MiB` free).
    - Priority 2 (Raw `M=1`): `VJ_DS41_K7_FUSE_Q=1` + `VJ_DS41_FUSE_WO_Q=1` (`3c2bf03`, `38V/37V`, `-80` launches), `VJ_DS41_FUSE_BOUNDARY=1` (`8b8fea4`, `40V`, `-40` launches), `VJ_DS41_FAST_MISC=1` (`b9e50f6`, `13V/27V`), `VJ_DS41_ROUTER_FUSED=1` (`4252152`, `33V`, kills `vm_ffn_block`), `VJ_DS41_WOA_W4=1` + `VEGAJET_DS41_TOPP=0.92` (`dac578e`, `40V`, `worst cosine 0.9973 >= 0.995`), `VJ_DS41_MINIMAX_TP3=1` (`d5d4848`, bit-exact on CPU, note: overflows `30.5 GiB` on 40L Recipe D Q3 due to `+1.34 GiB` on ranks 0 & 2 -> disabled in 40L script, ready for Q2/smaller packs).
    - Priority 3 (Serving & Post-Reboot Automation): `test_server_sse`, `test_tool_call_parser`, `test_server_tools`, `test_serve_cli`, and Recipe D `encoding/encoding.py` chat/tool/thinking checks all PASS (note: DS4.1 DSML tool tags will need a small parser hook in `tool_call_parser.cpp` or `encoding.py` proxy when serving tools). Staged `/srv/dev-bulk/vj-ds41-swarm/READY_POST_REBOOT.sh` (isolated A/B ladder, `FAST_PREFILL` LAST).
  - **Wave-12 Pure-Speed Offline Sprint (`d5d4848` -> `5a6fe4d`, 8/8 Pi DeepSeek-V4.1-Flash Lanes, ZERO GPU Touch):**
    - Real-tensor probes on Recipe D: `wq_a` (`0.9957–0.9963`), `wkv` (`0.9952–0.9961`), `wo_a` (`0.9954–0.9962`), `L1.engram.wkv` (`0.9956`), `mtp.0.main_proj` (`0.9960`) all PASS `>= 0.995` in W4 (`L14.engram.wkv` `0.9883` stays FP8); 40L Q3->Q2 scan saved in `/srv/dev-bulk/vj-ds41-swarm/Q2_SENSITIVITY_REPORT.md` (mean `0.9554/0.9549/0.9560`; `L31/L39 >= 0.960`). Calibrated `P_MIN x M` sweep appended to `/srv/dev-bulk/vj-ds41-swarm/SIM_ROADMAP.md` (Prose optimal `M=3..4 P_MIN=0.55–0.65`, Code optimal `M=4 P_MIN=0.55`).
    - **Track 1 (Raw `M=1`):** `VJ_DS41_QKV_W4=1` + Dual Split-K `vj_ds41_trunk_gemv_sk` (`35V` 6-wave, `-184 MiB/rank`, `3fbf7ba`), `VJ_DS41_FUSE_ATTN_BOUNDARY=1` (`vj_ds41_hc_attn_boundary_fused` `40V` 6-wave, `39` fused boundaries, `5a6fe4d`), `VJ_DS41_MINIMAX_AUTO=1` (`505c4f2`, auto-selected `34.3/31.3/34.3%` at `29.68 GiB/rank` WITH DSpark loaded — `838 MiB` free in `30.5 GiB` arena!), staged `38V` 6-wave zero-LUT `vj_ds41_k7_q2.hip` + TOP-P verify (`963c72b`).
    - **Track 2 (DSpark/Verify/Suffix):** `VJ_DS41_DSPARK_FAST_DRAFT=1` single pre-baked `AGENT`-fenced 3-stage AQL replay (`f2a637b`, 0 host roundtrips), raw toggles mirrored into `vj_ds41_verify_m4/m6` with `4x/6x` weight-once dedup (`273c704`, `m4 <= 10.2 KB`, `m6 <= 15.3 KB` LDS), batched `M=2..6` Engram `io_uring` prefetch + `M=8..12` Suffix Cascade bursts (`28a6a9a`), and `test_strict_gate_negatives` proving 6/6 crash gates fail closed (`178985a`).
    - **Final Offline Certification:** `124/124` HSACOs in `SHA256SUMS` PASS, `43/43` offline `ctest` PASS, `test_ds41_40l_vram_fit` PASS, `privacy_audit.sh` PASS (`634` commits). Upgraded `/srv/dev-bulk/vj-ds41-swarm/READY_POST_REBOOT.sh` (resumable, fault-tolerant, decoded coherence preview, Prose+Code DSpark `M=3..6` + `M=8..12` Suffix, auto-exports `BEST_DS41_ENV.sh`).
  - **Wave-13 Symmetric 841/841/841 GB/s Correction + Plasm Turbo Sprint (`5a6fe4d` -> `9199eb3`, 5/5 Pi DeepSeek-V4.1-Flash Lanes, ZERO GPU Touch):**
    - **Hardware Premise Fixed:** All 3 MI50s run symmetric `1140 MHz / ~841 GB/s` HBM2 (`2.52 TB/s`, `33.3/33.3/33.3%`, only card `<pci-45>` PCIe is Gen3 x8). Disabled `VJ_DS41_MINIMAX_AUTO=1` in `READY_POST_REBOOT.sh` and `SIM_ROADMAP.md`; banked freed W4 VRAM as extra KV/verify headroom.
    - **Plasm Mining (`/srv/dev-bulk/ref/plasm`):** Wrote 120-line `gfx906`-legal transfer spec `/srv/dev-bulk/vj-ds41-swarm/PLASM_TRANSFER_IDEAS.md` (strict gate load-use/terminal-drain checks, `<1 ms` AQL `kernel_object` hot-swap, Fused Split-HC comparison, 2-bit Draft LM Head).
    - **4 Coding Lanes Merged, Gated & Verified:**
      - `w13-aql-kernel-hotswap` (`8dad01f`): `<1 ms` (`0.0401 ms` for 700 packets) in-place pre-baked AQL `kernel_object` hot-swap wired into `Device::reload_hsaco()` for `--warm-arms`.
      - `w13-trunk-all-w4-and-audit` (`4f04a02`): `VJ_DS41_TRUNK_ALL_W4=1` (`WOA_W4 + QKV_W4 + L1.engram.wkv + mtp.0.main_proj`, keeping `L14.engram.wkv` FP8); symmetric 40L VRAM headroom jumped `301.1 -> 1,112.3 MiB/rank` with DSpark loaded (`29.59 GiB/rank`); `trunk_audit` verified `162/162` replicated calls (`wq_b = 943.7 MB/rank`).
      - `w13-moe-turbo-maxexp-and-q2` (`cb59e7f`): `VEGAJET_DS41_MAX_EXPERTS=4|5`, `TOPP=0.88/0.90`, and load-time `VJ_DS41_HYBRID_Q2_LAYERS` (`vj_ds41_k7_q2` `38V`, `vj_ds41_router_fused` `33V`, `test_ds41_moe_turbo` PASS).
      - `w13-dspark-head-q2` (`9199eb3`): Plasm 2-bit Draft LM Head `VJ_DS41_DSPARK_HEAD_Q2=1` (`vj_ds41_head_q2.hsaco` `39V` 6-wave, `0` spill, `~65.8 MiB/rank`, lossless target verify untouched) + `VJ_DS41_DSPARK_W4_MTP=1` (`test_ds41_head_q2_cpu` PASS).
    - **Final Wave-13 Certification (`9199eb3`):** `125/125` HSACOs in `SHA256SUMS` PASS, `46/46` offline `ctest` PASS, `privacy_audit.sh` PASS (`638` commits), `READY_POST_REBOOT.sh` updated & syntax-checked.


---

## Swarm Sub-Agent Routing Policy (2026-12-16 — Permanent Default)
- **Default Engine = Pi DeepSeek-V4.1-Flash** (`HOME=$HOME $HOME/.local/bin/pi -p --model opencode-go/deepseek-v4.1-flash --thinking high "<prompt>"`, NEVER `codeaf`): owns ALL routine implementation, feature porting, worktree completion, static ISA stall fixes, and Best-of-3 kernel races in isolated offline worktrees (`VJ_ALLOW_GPU=0`, 4-slot `flock` compile lock, `>= 16 GiB` free RAM).
- **Hydrogen (Gemini Ultra) = Rare, High-Intelligence Escalation ONLY (Exact Opus Rules):** NEVER spawn for routine porting. Reserve strictly for (1) 2-strike parity/gate/BAR0 escalation, (2) hard live coherence/BAR0 root-cause debugging (`VJ_DUMP_LAYER` / `VJ_PARITY_TRACE=1`), and (3) architectural / plateau fusion specs from fresh `VJ_SUBPHASE_MRI=1` traces. Full spec: `/srv/dev-bulk/vj-ds41-swarm/SWARM_ROUTING_POLICY.md`.


---

## DeepSeek-V4.1-Flash-1214 Autonomous Overnight Ultraspeed Run (Waves 22–29, 2026-12-17 — `verified-ds41-integrated`)

- **Rig & Safety Record:** 3x MI50 (`gfx906`, symmetric 1140 MHz / ~841 GB/s HBM2 = 2.52 TB/s, TP=3, 33.3/33.3/33.3%), 65+ live exclusive solo runs with **ZERO GPU faults, ZERO hangs, `0 UE / 0 DE`, `42–52 °C` HBM**. Every new kernel passed `tools/vj_strict_gate.py`, CPU parity tests, and an independent **Astra-Low Pre-GPU Safety Audit** before silicon, tested strictly one toggle at a time behind `amd-smi` + `sleep 10`.
- **Live 40L Recipe D + Real Engram Silicon Scoreboard (`/srv/dev-bulk/vj-ds41-swarm/post_reboot_results_20261216-230508/`):**
  - **Raw `M=1` Lossless Spine (597 dispatches/tok):** **`65.25 tok/s`** (`15.32 ms/tok`) on `PROSE_PROMPT` (`S2Q_csa_olora_ultra_solo`), **`60.29 tok/s`** on `CHAT_CODE_PROMPT` (`S2S_chat_code_lossless_65tps_ref`, clean C++20 code).
  - **Pure 100% Lossless Batched Verify `M=6` Waterfall (`2.47×` speedup, `146/146` accepted, 2/2 bit-identical `1033 B`):**
    1. `117.01 ms/step` (pre-MoE-v2) -> `100.59 ms` (`+ VERIFY_MOE_V2=1, REG_TILE=0`)
    2. `78.66 ms` (`+ VERIFY_HOST_FAST=1, VERIFY_DENSE_V2=1, VERIFY_GU_WOA_V3=1`)
    3. `68.13 ms` (`+ VERIFY_AR_POST_SPLIT=1`, **`-10.53 ms`**, zero-atomic 20V BAR0 AR+post)
    4. `63.44 ms` (`+ VERIFY_BATCH_ATTN=1`, **`-4.69 ms`** even before template caching)
    5. `61.37 ms` (`+ BATCH_ATTN` template-cached in `Ds41VerifyTemplateCache`, `0641c82`, **`59.16 ms` = `101.4 tok/s` verify**)
    6. `60.14 ms` (`+ VERIFY_ROUTER_V2=1`, `max_d 1430 -> 1030`, `58.30 ms` = `102.9 tok/s` verify)
    7. `56.43 ms` (`+ VERIFY_DENSE_V3=1`, `7aa567c`, 30–39V 6-wave narrow-K 2-deep burst prefetch: `w4a4 7.825 -> 3.816 ms`, **`54.42 ms` = `110.2 tok/s` verify**)
    8. `51.76 ms` (`+ VERIFY_DOWN_V3=1`, `d3b4274`, 160-WG 39V/41V split down GEMV `3.995 ms` + proven `ar_post_m`, **`49.53 ms` = `121.1 tok/s` verify**, `98.21 tok/s` e2e `-n 96`)
    9. `52.26 ms` avg on `-n 192` (`+ VERIFY_BATCH_ATTN_LONG=1`, `a88515a`, 30/40/20V 6-wave Split-KV at `pos>=128`: `max_d 1710 -> 1110`, `-7.4 ms/step` long-ctx, **`105.41 tok/s` pure lossless e2e**)
    10. **`48.83 ms/step` avg / `47.36 ms` steady M=6 (`126.7 tok/s` verify-only) / `111.57 tok/s` END-TO-END PURE 100% LOSSLESS** (`+ VERIFY_GU_V5=1`, `cd98e0d`, 37V/38V 6-wave, `1.5 KB` LDS, `x4/wait=2.50–2.75`, `14.95 -> 11.46 ms`, verified out-of-the-box via zero-env CLI defaults in `S4H_default_cli_verify_m6_192_cert.log`!).
  - **Batched Verify `M=4` Waterfall:** `142.29 ms` -> `49.10 ms` (`+ AR_POST_SPLIT`) -> **`43.83 ms/step`** (`S3X`, `3.25×` faster).
  - **3-Stage Neural DSpark (`mtp.0/1/2`):** Fixed RAZOR-pruned 44-expert MTP gate in `core/vm_dspark_straight.hpp` (`615d044`, was hardcoded `ed->experts != 128`). Draft time cut **`13.19 ms -> 9.26 ms` (32K FR-Spec) -> `6.88 ms/submission`** (`255 -> 212` dispatches, `VM 76 -> 0`, `first_matches` `2% -> 47–71%`, end-to-end on high-entropy `<thought>` `23.54 -> 42.65 tok/s`).
  - **LuckySpec CoPrune (`KMIN=2, MAX_UNIQUE=8..10`):** Worked cleanly (`0` faults, `146/146` accepted, `109.15–109.60 tok/s` on `-n 192`), while our 6-wave `GU_V5` made pure 100% lossless (`111.57 tok/s`) even faster on low-unique windows. Kept cleanly opt-in (`=0`).
  - **Stage 4 Prefill (`VJ_DS41_FAST_PREFILL=1 M=16`, `1ecace6` -> `56e07b2`):** BAR0 hang **100% eliminated** (0 hangs, 0 GPU faults, `0 UE/DE`, prefill `1110 -> 883 ms`, `+25.7%`), but `FUSE_QKV=0` + W4/HC_MEGA stack showed `0.0 MiB moe scratch` numeric mismatch -> kept cleanly opt-in (`=0`) until prefill supports the promoted W4/HC_MEGA standalone tags.
  - **Rejected Toggles (Kept `=0`):** `VEGAJET_DS41_TOPP=0.92` (degenerated output), `VJ_DS41_VERIFY_GU_V4` (`+1.09 ms`, 48V + 12.7 KB LDS), `VJ_DS41_HEAD_Q2_SCREEN` (`+0.67 ms` on M=6), `VJ_DS41_RAW_ROUTER_136_V2` (`-3.9 tok/s`), `VJ_DS41_TRUNK_B_V2` (`-2.1 tok/s`), `VJ_DS41_K7_V3` (`-5.2 tok/s`), `VJ_DS41_VERIFY_BATCH_BOUNDARY` (`+54.8 ms` global atomic), `VJ_DS41_VERIFY_BATCH_ROUTER` (`+59.8 ms`).
  - **Default Promotion & Artifacts:** All live-verified 100% lossless winners promoted to real CLI defaults in `cli/bench.cpp` (`overwrite=0`, `VJ_DS41_NO_DEFAULTS=1` opt-out) + authoritative `<｜User｜>...<｜Assistant｜></think>` chat template fix; exported `/srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh`; tagged `verified-ds41-integrated`.
