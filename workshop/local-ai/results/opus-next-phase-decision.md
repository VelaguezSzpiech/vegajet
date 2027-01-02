# Next-phase decision: the path to "the smartest, fastest model at full context of Flash-Next"

Written 2026-11-08 by a read-only Opus agent (`NextPhase`). I started no servers, loaded no model and ran no GPU work.
The sources are: the files in `results/` plus `FINDINGS.md`, `NOTES.md` and `AGENTS.md`; `scripts/ab_compare.py`
run over existing artifacts; the b12171 source tree at `~/src/llama.cpp` (`80088fa`), read only; GGUF headers read
locally with a stdlib parser; and public pages fetched by public identifier only (Hugging Face model-tree API,
GitHub issues API). No private context was sent anywhere.

**Evidence grades:** **A** = measured on this box. **B** = measured elsewhere (external). **C** = inference or
arithmetic. **ext** marks every external number.
**Dispositions** (per owner steering): **ADOPT** = proven elsewhere, no port needed. **ADAPT** = proven elsewhere,
needs a port or rebuild. **INVENT** = nobody has measured it.
**Verdicts:** `DO NOW` / `DO AFTER X` / `PARK` / `REJECT`.

---

## 0. New facts found during this analysis

These facts change the decisions below. Each was checked, not assumed.

| # | Fact | Evidence |
|---|---|---|
| N1 | **Disk is not the quant constraint.** `$MNT/d` has 18 G free, but the root NVMe (`/`, Samsung 970 EVO Plus) has **409 G free**. | `df -h`, today [A] |
| N2 | **`UD-Q2_K_XL` is complete** (F63/F63a). Shard 1 is a genuine metadata-only header. Its sha256 `297e174d…20af` equals upstream's LFS oid. The byte sizes of all four shards equal upstream's sizes. Shard 4 is ISTA's engram, relabelled. Upstream's shard 4 has a different sha (`5de8b5…`), so equal *content* is unverified. | HF tree API for `unsloth/Qwen3.8-Flash-Next-GGUF` [B]; local `sha256sum` [A] |
| N3 | **ISTA's `IQ3_XXS` reuses our engram shard byte for byte.** Its shard 2 has LFS sha256 `316b46f3…e113`, identical to our `Q2_0` shard 2. So the upgrade is **one 47,039,860,096 B download** (shard 1, sha256 `219ea929…6d15`). | HF tree API for `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` [B] |
| N4 | **The publisher measured the quality of these exact files** (ext, vs BF16). Task avg: **Q2_0 89.07**, IQ2_XS 89.16, **IQ3_XXS 92.57**, IQ3_S 93.26, BF16 93.12. LiveCodeBench v6: **Q2_0 81.14**, **IQ3_XXS 86.29**, IQ3_S 86.86, BF16 87.43. GPQA-D: 89.39 / 91.41 / 92.93 / 91.92. | ISTA model card, eval table [B] |
| N5 | **"IQ3 is RAM-blocked" was a Strata constraint**, not a llama.cpp one. Strata's arena wants the whole pack in RAM (corpus §42). llama.cpp `-lm mmap` keeps only the CPU-assigned tensors hot. This box has already **loaded and decoded the 74.11 GiB `UD-Q2_K_XL`** on 62.7 GiB of RAM. | benchmarks.md §A2 (21.12 t/s at `-ncmoe 20`) [A] |
| N6 | **On the MI50, QSA attention runs as dense masked flash-attention over the entire KV cache.** The sparse-FA path requires NVIDIA MMA or AMD MFMA (`fattn.cu:164`). gfx906 has neither. `build_qsa_sel` builds a full-`n_kv` `-inf` mask (`qwen4exp.cpp:888-949`) that feeds `build_attn_mha` (`:1003`). The indexer's top-2048 selection therefore saves **no attention work on our card**, and attention cost grows linearly with depth. | source [A] |
| N7 | **Prior art for N6 exists, measured on our model.** Upstream PRs **#28130 / #28213 / #28244**, "gather-based sparse attention for QSA decode", were closed unmerged once MMA sparse-FA (#28770) landed. That left non-MMA GPUs on the masked path. Results (spec-off, ext): **129.6 K 16.9 → 23.8–24.7 t/s (+41–45 %)**, 61.8 K +19 %, 30.8 K +6 % (2× A6000). 60 K **+26 %** (3090+CMP rig). 101 K **+19 %** (3090 desktop with CPU experts). 50 K **+8 %** (RTX PRO 6000). With `draft-mtp` the decode-only gate never fires. A per-token extension cut the verify step **114.3 → 106.5 ms (−6.8 %)** at 101 K. | GitHub PR bodies/comments [B] |
| N8 | **Context checkpoints are partial (recurrent-only) states of 112.571 MiB each**, measured in our own log. They live in the slot's host RAM and are independent of `--cache-ram`. `--cache-ram` bounds only the *prompt cache*, which saves an idle slot when another request takes it. That is exactly OMP's subagent case under `-np 1`. A cache entry is the full state + draft state + **all** checkpoints, and is skipped if it is larger than the limit. Checkpoint restore also restores the MTP draft state. | `flash-20261108-162253-audit-graphs.log:4885`; `server-task.cpp:1767-1780`; `server-context.cpp:4263-4313`; defaults `common.h:641-644` [A] |
| N9 | **`llm_arch_supports_rs_rollback()` includes `LLM_ARCH_QWEN4EXP`** at `80088fa` (`llama-arch.cpp:1399`). The brief's "not in the list" is stale, as benchmarks.md already notes. `-np 1` stays mandatory because of #28286. | source [A] |
| N10 | **F48 risk is already mostly retired by existing telemetry** (see Q6). | `/tmp/f48_check.py` over the CSVs; `ab_compare.py` [A] |
| N11 | **The 3070 unlock, before vs after (the reboot straddles it):** 68 K MTP prefill 218.42 → 219.99 (+0.7 %), decode 29.88 → 29.78 (−0.3 %). `ab_compare` exit 4 (peak 151 vs 172 W). This is consistent with ~0. | `…172909-mtp-n3-68k` vs `…181801-postreboot-mtp-n3-68k` [A] |
| N12 | **Our binaries link ROCm-6 sonames** (`libamdhip64.so.6`, `librocblas.so.4`, `libhipblas.so.2`). A ROCm 10.x test is therefore a pull **plus a rebuild**, not a pull alone. | `readelf -d build/bin/libggml-hip.so` [A] |

---

## 1. The answer in one paragraph

**What we do next.** Three things, in order. **(1) Today:** fetch ISTA's `IQ3_XXS` onto the root NVMe. That is one 47.04 GB shard; the engram shard is byte-identical to the one we already have. This is the honest "smartest" answer, and it costs $0. It buys **+3.5 task-average points and +5.15 LiveCodeBench v6 points** over our Q2_0 (ext, publisher, same bytes). The price is an estimated −15…−25 % decode, because more experts spill to CPU [C]. **(2) In the first GPU window:** prove that the cache machinery we already run survives a subagent slot-steal at 68 K under `-np 1` (`--ctx-checkpoints 8`, prompt cache). Then screen `IQ3_XXS` against `Q2_0` with MTP n3. **(3)** Port the closed upstream **gather-based QSA decode** (#28130 / #28213 / #28244, extended to MTP verify batches). In b12171 on gfx906, QSA attention is dense masked FA over the whole cache (N6), and that is the structural reason "full context" is slow here. After the port, run the 262 K allocation and decode test.

**What we stop doing.** Fork rebases (mx-llama.cpp / Martin1701 / S1). Using S1 or Vulkan as an engine. KVMem windowing. 3070 role experiments. Power-cap and `-ngl` trades. Re-litigating KV type under MTP. Treating "18 GB free" or "IQ3 is RAM-blocked" as constraints.

**Hardware.** A second MI50 is the only way to have all three properties at once without trading one for another. It would hold IQ3_XXS + 262 K KV + MTP, about 51 GiB, in 64 GB [C]. It is the first purchase *if* the owner wants that end state. It is not the next step, and it needs approval.

**Expected one-card end state [C, falsifiable in §3]:** 262,144 ctx at **~19–28 t/s decode with Q2_0**, or **~15–24 t/s with IQ3_XXS**, with MTP n3 and the gather path. Without the gather path the same config extrapolates to ~12–14 t/s.

---

## 1b. The eight questions, answered

**Q1 — "Smartest" vs Q2_0.** Get a better quant. "Q2_0 + speculation is good enough" is not honest for a coding agent: Q2_0 gives up **6.29 LCB-v6 points** vs BF16 (81.14 vs 87.43, ext). IQ3_XXS gives up 1.14.

What is obtainable:

| Quant | Download needed | Disk (on `/`) | Main weights | Publisher quality (task avg / LCB v6) | Placement at 68 K with MTP [C] |
|---|---:|---|---:|---|---|
| Q2_0 (current) | 0 | — | 35.04 GiB | 89.07 / 81.14 | `-ncmoe 6` (A) |
| **ISTA IQ3_XXS** | **47.04 GB** | fits (409 G free) | 43.81 GiB | **92.57 / 86.29** | `-ncmoe` ~14–16; ~12–13 GiB of experts on CPU |
| UD-Q2_K_XL (on disk) | 0 | — | 47.29 GiB | none published per quant | `-ncmoe` ~18–20 (measured 20 at d0, MI50-only) |
| ISTA IQ3_S | 54.8 GB | fits | ~51 GiB | 93.26 / 86.86 | `-ncmoe` ~22+; +0.7 pt over IQ3_XXS for ~+8 GB more on CPU |

- RAM: llama.cpp keeps only the CPU-assigned experts plus the touched engram pages hot. UD at 74.11 GiB already ran here (N5).
- Decode-cost anchor: UD at `-ncmoe 20` decoded 21.12 vs Q2_0 at `-ncmoe 10` 25.98, i.e. −18.7 % for ~10 more CPU layers (A, confounded with format).
- VRAM is unchanged by a quant switch. The KV, MTP and buffers stay the same; only the expert residency moves.

**Q2 — Is windowing the answer?** No, not on this card.
- A fully resident 262,144-cell window costs **+3.37 GiB** over today's 73,728. Main KV q8 is 12.75 KiB/cell and the indexer is 6.0 KiB/cell (432 MiB / 73,728, measured), giving 4.69 vs 1.32 GiB.
- That is about 5 expert layers, i.e. `-ncmoe` ~12–15 with MTP, at an estimated −8…−20 % decode [C].
- A 32 K window would save ~3 GiB, worth about 4 layers or +6–12 % [C]. Against that it loses ~1 pt of accuracy (ext, measured on a *dense-attention* 27B).
- It is not implementable without a fork: KVMem's support for qwen4exp is unverified.
- Windowing also misses the real problem. Capacity is not what makes full context slow here; dense masked attention over every cell is (N6). The gather path removes that without any quality loss.

**Q3 — What does the unlocked 3070 buy?** Nothing in its current role.
- Before/after across the reboot: prefill +0.7 %, decode −0.3 % (N11, A).
- Decode is int8 MMQ/dp4a, which the unlock leaves at 1.00× (ext, gpuunlock.com).
- Prefill is bounded by the 42-layer MI50 stage, and #27763 caps qwen4exp at ≤ 8 CUDA layers.
- The only role that turns BF16 TFLOPS into end-to-end speed is a **prefill card in a PD split**. In the reference design the 3070 runs expert GEMMs dequantized to FP16/BF16 (ext: +33–38 % prefill from the unlock on GA10x). That needs card #2 plus Strata (llama.cpp #21266 is open).
- What would have to be measured first: the CUDA0 stage time vs the ROCm0 stage time during an 8 K prefill, and the cuBLAS-BF16 share of CUDA0's prefill kernels (nsys on the CUDA side). If CUDA0 idles waiting on ROCm0, no unlock gain is possible in the chain.

**Q4 — The fork question.** Rebase nothing. Here is what transfers from each.

- **S1 fork (`vahpetr`).**
  - Kernels: Vulkan/RDNA3.5. They do not transfer. Vulkan on our MI50 measured 5.64 t/s [A]; MoE pays an 8.7× penalty on RADV [B].
  - Algorithms: transfer, but **most are already in b12171**. Context checkpoints carry draft state (N8), the prompt cache exists, and the pooled-key indexer cache exists (`indexer_kpool_row = 2`, incremental `new_pool_*` inputs).
  - The one missing piece is **indexed/sparse attention on our hardware**. Upstream already wrote it as the gather PRs (N7), which is a smaller port than any fork.
- **Martin1701 / mxxm-t mx-llama.cpp** (b10760-class).
  - The GQA6 one-read kernel targets dense attention with GQA ratio 6. Ours is **GQA 12** (24 Q / 2 KV heads, D = 256) with QSA.
  - Its "90 % retained to 64 K" solves a dense-attention depth cost. Gather removes ours more directly.
  - Q2_0 is absent from the fork family's repack lists. The milpster fork **aborts in MMQ on Q2_0 here** [A].
- **exabit-io / mx-llama.cpp kernel set.** Median **+6.1 % prefill / +5.0 % decode** (ext, 35 models, F50).
  - A rebase of ~1,400 builds would put at risk MTP for qwen4exp (+81 % [A]), our local `#30860` kpool fix and the Q2_0 type, all for ~5 %.
  - Cherry-pick individual kernels only after attribution names the op.
- **Verdict.** A rebase is not worth it. The fork that *is* worth porting is three closed upstream PRs.

**Q5 — Are cache-ram/checkpoints and prefix discipline the next step?** They are the next *measurement*, and the flags are near-free.
- From source plus the measured 112.571 MiB checkpoint size (N8): an idle-slot entry at 73,728 is ≈ 1.45 GiB of state + draft + up to 32 × 0.11 GiB ≈ 5 GiB. At 131 K it is ≈ 6.1 GiB, both under the 8,192 MiB default. At 262 K with 32 checkpoints it is ≈ 8.7 GiB, which **would** be skipped, forcing a full reprocess [C].
- F42's "fails at 128 K" used a dense 27B's 150 MiB/checkpoint and 39 MiB/1 K-token figures. It is pessimistic for our model.
- **Right flags:** `--ctx-checkpoints 8`. That is the ext minimum that keeps compaction at 14.7 s (F39), it saves ~2.6 GiB of host RAM per slot, and it brings 262 K under the default. Raise `--cache-ram 12288` only if the log shows `exceeds cache size limit`.
- **Expected value.** These options are binary. If OMP subagents steal the single slot, every steal at 68 K costs 313 s [A], and ~25–30 min at 262 K [C]. No decode percentage competes with that.
- The exotic options are worth +5–50 % decode. This one is worth ×20 on the turns it hits (313 s → 13.6 s, ext).
- Prefix discipline costs nothing and is ADOPT (F59). Do both, but they do not make the model smarter or faster per token.

**Q6 — F48 throttling asymmetry.** It changes how we report, not what we do. Existing telemetry already retires most of it [A]:
- **Equal cold starts.** Startup junction median 46 °C (no-draft) vs 45 °C (MTP) at 68 K; 41 vs 43 °C at 8 K.
- **The slower arm clocked higher, not lower.** 68 K decode turns 2/3: sclk median **1459 / 1422 MHz (no-draft) vs 1387 / 1361 MHz (MTP)**. 8 K: 1494 / 1493 vs 1422 / 1380.
- Both arms peaked at 65 °C junction (8 K: 59 °C). That is far from the ~100 °C passive-throttle point (ext, DByte308). The 100 W cap binds both arms equally.
- **Cold replication.** The post-reboot run (junction 32 °C at start) gave **29.78 vs 29.88 t/s**, turns 2–3 within 0.4 %.
- The external +71 % → +13.5 % collapse happened on a card that throttled thermally. Ours is power-capped with ≥ 25 °C of margin.
- Report the result as: "+81 % at matched 100 W cap, equal cold start, the slower arm clocked ~5 % higher". The peer's `cold_start_pair.py` closes the residual (equal wall-clock).

**Q7 — Hardware, in value per dollar.**
1. **Second MI50 (~$200–250, ext).** Unlocks full residency of Q2_0, and of IQ3_XXS + 262 K + MTP (~51 GiB in 64 GB) [C]; Strata full-residency rows at 50–75 t/s (ext); and PD split.
   - Necessary only for the *simultaneous* end state. Each axis alone is reachable on one card with trade-offs.
   - Approval required (purchase). PSU headroom is unverified. Keep each card at the 100 W cap.
2. **2×16 GB DDR4 → 96 GB.** Comfortable, not necessary.
   - Clears only the PD-split amdgpu-SVM gate (corpus §74), which also needs card #2. It also adds page-cache room for IQ3_S-class CPU residency.
   - No local price quote exists, so none is given.

**Q8 — ROCm 10.x.** Worth one test, later.
- It is ADOPT-class: it runs on gfx906 in production (exabit since 2026-09-19; sebastianhaas on TheRock 10.1 with a GDN hybrid) [B].
- But it is a pull **plus a rebuild** (N12), and the gain is unmeasured (#19442's "significant boost" is a claim).
- The run-path Tensile gap is already closed (F62). The 10.x image must also carry gfx906 Tensile.
- Schedule it after the config freezes.

---

## 2. Decision table

| Option | Disp. | Expected end-state gain | Cost (time / money / risk) | Evidence | Verdict |
|---|---|---|---|---|---|
| **Prefix discipline**: frozen system prompt, tool-schema order and skills; never drop reasoning; OMP's declared ctx = server `-c` (F40) | ADOPT | Avoids a 313 s re-prefill per break at 68 K (cold 68,267 tok = 313 s vs turns of 1.2–1.4 s) [A]; ~25–30 min at 262 K [C] | Harness configuration only; 0 GPU | A (cost) + B (OpenAI cookbook, #22354) | **DO NOW** |
| **`--ctx-checkpoints 8`** + prompt-cache sizing + slot-steal round trip | ADOPT | A slot-steal or compaction costs ~14 s instead of 313 s at 68 K (ext 313 → 13.6 s on GDN hybrids). 8 checkpoints save ~2.6 GiB of host RAM vs 32 × 112.6 MiB | Flags + ~25 min GPU; risk: draft-state size unmeasured | A (checkpoint 112.571 MiB, source) + B (joanmedina) | **DO NOW** (first GPU window, §3 A2) |
| Disk slot persistence `--slot-save-path` (S1's 0.6 s vs 209 s idea) | ADOPT | Resume a 262 K session across server restarts | Flag; risk: #26676 (old) reported restore as a no-op; b12171 has a slot-file checkpoint path (`server-context.cpp:4291`) | B / C | **DO AFTER A2** |
| **Gather-based QSA decode on gfx906**: port #28130/#28213/#28244 plus the per-token verify-batch extension | ADAPT | Spec-off ext: **+6 % @31 K, +19–26 % @60 K, +41–50 % @130 K**. Spec-on ext: −6.8 % verify step @101 K. On gfx906 there is *no* sparse fallback (N6), and the no-draft f16-vs-q8 proxy is +31 % @68 K [A, provisional]. Predicted here: **+5–15 % @68 K and +25–50 % @262 K with MTP** [C] | ~110 lines + verify loop, ~1 dev day, rebuild; risk: not bit-identical at depth (PR: retrieval byte-identical) | B (4 independent operators, our model) + A (N6 source, proxy) | **DO AFTER A2** (code today, build when the CPU is idle) |
| QSA indexer score fusion (F30) | ADAPT (algorithm from S1; #29050 is the MFMA/gfx90a kernel). Needs a new gfx906 kernel: INVENT-grade effort | Removes the residual O(n_pool) scoring. Ext: ~14 ms/token @131 K on a 3090 in the indexer pipeline; S1 24.4 → 19.9 ms/tok @1 M | Days of HIP work; needs a profiler (rocprofv3 libdw fix, or port PrismML #323 op timing: `GGML_CUDA_OP_TIMING` is **absent** from our tree) | B / C | **DO AFTER gather + attribution** |
| Windowed KV / KVMem | ADOPT (principle) / ADAPT (fork) | VRAM only: saves ~3 GiB ≈ 4 layers ≈ +6–12 % decode [C]; −1.0 pt (ext, dense 27B) | Fork with unverified qwen4exp support | B / C | **PARK**: revive if, after gather, the 262 K-resident decode is > 15 % below 131 K |
| **Quant → ISTA IQ3_XXS** | ADOPT | **+3.50 task avg, +5.15 LCB v6, +2.02 GPQA-D** vs Q2_0 (ext, same bytes); decode −15…−25 % [C, anchored on A −18.7 %] | 47.04 GB download to `/`, ~1.5–2 h, $0; ~12–13 GiB of experts on CPU | B (quality) + A (runs at this size class) + C (speed) | **DO NOW** (fetch) → adopt after A3 |
| Quant → UD-Q2_K_XL (on disk) | ADOPT-test | Quality unpublished. Main weights 3.48 GiB *larger* than IQ3_XXS, so it must spill more. Measured 21.12 t/s @`-ncmoe 20` d0 [A] | One 8 K arm, ~10 min | A (load/decode) / none (quality) | **DO AFTER A1** (as a speed-proxy arm in A3 only) |
| Quant → IQ3_S | ADOPT | +0.69 task avg over IQ3_XXS (ext) for ~+7 GiB more CPU experts | 54.8 GB download; −30 %+ decode [C] | B / C | **PARK** until card #2 |
| Fork rebase: Martin1701 / mxxm-t mx-llama.cpp (b10760) | ADAPT | GQA6 kernel targets dense GQA-6 attention; ours is GQA-12 + QSA. Typical fork value +5 % (ext) | Rebase ~1,400 builds; risks MTP-qwen4exp (+81 % [A]) and the Q2_0 type | B + A (milpster Q2_0 MMQ abort) | **REJECT** |
| S1 fork as engine (Vulkan/RDNA3.5) | — | Its transferable pieces are already upstream except sparse attention, which is the gather row above | — | A (Vulkan 5.64 t/s) + B (8.7×) | **REJECT** |
| exabit / iacopPBK gfx906 kernel cherry-picks | ADAPT | +6.1 % prefill / +5.0 % decode median (ext) | Hours per kernel after attribution | B | **PARK** (after a per-op profile) |
| ROCm 10.x image | ADOPT (runs on gfx906) | Unknown; claimed boost unquantified | Pull + rebuild (N12) ~1–2 h; Tensile check (F62) | B (runs) / C (gain) | **DO AFTER A3–A5** (config freeze) |
| Second MI50 32 GB | — | Full residency of IQ3_XXS + 262 K + MTP (~51 GiB of 64) [C]; Strata 50–75 t/s at full residency (ext); unblocks PD | ~$200–250 (ext); **purchase approval**; PSU unverified; 100 W cap each | B / C | **PARK** (approval) |
| 96 GB RAM (+2×16 GB) | — | Clears the PD SVM gate (needs card #2); more page cache for IQ3_S | Purchase approval; price not sourced | C | **PARK** |
| PD split (3070 prefill + MI50 decode) | ADOPT (MarcoTool) | 32 K TTFT ~80 → 22.5 s (ext) | Needs card #2 + Strata 0.2.7+ (two engines) + `/dev/shm` 48 G + SVM fix | B | **PARK** (card #2) |
| 3070 prefill role inside the current chain | — | ≈0: unlock before/after +0.7 % prefill [A]; MI50 stage bounds the pipeline; ≤ 8 CUDA layers (#27763) | — | A | **REJECT** (revive with PD split) |
| 3070 as independent dense-model server | ADOPT (PAIR / router) | Additive capacity only; costs the main model −9.3 % decode / −11.3 % prefill to free it [A]; slot isolation is better served by the prompt cache (A2) | Owner workflow change | A / B | **PARK** (revive if A2 shows the prompt cache cannot restore) |
| `-ngl` < 99 | ADOPT (F46, dense) | Negative here: output head on CPU −13 % [A]; capacity is cheaper via `-ncmoe` at 1.5–3 %/layer | — | A | **REJECT** |
| `-ub 2048` (prefill) | ADOPT | +7.6 % prefill measured here (+18 % vs 512, ext); decode flat | Needs ~VRAM freed by `--spec-draft-n-ubatch` (peer A5); at 262 K use `-ub 512` (FA workspace > 90 K, ext) | B (power-gate fail) / B | **DO AFTER peer A5** |
| F48 re-check | ADOPT (sebastianhaas method) | Reporting only; telemetry shows no asymmetry (Q6) | 0 extra runs (peer's `cold_start_pair.py` is already running) | A | **DO NOW** (reporting) |
| KV type at depth | — | Under MTP f16 vs q8 = −0.7 % [A]; after gather, KV reads fall to ~2.3 K cells | — | A | **REJECT** f16 at 262 K (+~3.2 GiB) |
| Indexer `top_k = 1024` override (#28591) | INVENT (quality) | Prefill +8 % @29 K / +25 % @120 K on Vulkan (ext) | Quality unmeasured | B / C | **PARK** |
| Power cap > 100 W | — | 100 → 150 W = +4.3 % decode [A]; 225 W reaches 90 °C junction in 88 s [A] | **Approval required** | A | **REJECT** (without approval) |
| MTP n-max 4/5, ngram-mod on edits, `--spec-draft-n-ubatch` | ADOPT | Peer queue A3–A5 (triage) | Already queued | B / C | **DO** (peer-owned, not repeated here) |

INVENT items are a minority: the gfx906 fused-indexer kernel and the top-k override. For the indexer kernel I checked S1 (Vulkan), #29050 (MFMA gfx90a) and Strata #3987 (a Strata kernel, not llama.cpp). None covers llama.cpp HIP on a non-MFMA gfx906. For the top-k override, the only number is an ext Vulkan prefill figure, with no quality data.

---

## 3. The next five actions, in order

Common preconditions for GPU actions: `scripts/guard.py` running with a heartbeat < 5 s; `power1_cap` = 100 W; the
peer has released the GPU; the harness is `scripts/mi50-flash-test.py`. Every A/B goes through
`scripts/ab_compare.py` (exit 4 = inadmissible).

### A1 — Fetch and verify the smarter quant (startable today; no GPU, no purchase, no approval)

```bash
mkdir -p $HOME/models/flash-next-iq3xxs && cd $HOME/models/flash-next-iq3xxs
# memory-capped cgroup so the 47 GB of written pages cannot evict the peer's mmap'd model
systemd-run --user --scope -p MemoryMax=4G -- curl -L --fail -C - \
  -o Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
# engram shard is byte-identical (LFS sha256 316b46f3…): relative link, resolves through the $MNT/d bind below
ln -s ../flash-next/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
systemd-run --user --scope -p MemoryMax=1G -- sha256sum Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
python3 $HOME/local-ai/scripts/gguf_meta.py Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
# expose it to the harness's existing -v $MNT/d/LocalAI/models:$AI_MODELS mount (docker -v binds recursively)
sudo mkdir -p $MNT/d/LocalAI/models/flash-next-iq3xxs
sudo mount --bind $HOME/models/flash-next-iq3xxs $MNT/d/LocalAI/models/flash-next-iq3xxs
# optional, same session: verify UD-Q2_K_XL shards 2/3 against upstream LFS oids
cd $MNT/d/LocalAI/models/flash-next-unsloth && systemd-run --user --scope -p MemoryMax=1G -- \
  sha256sum Qwen3.8-Flash-Next-UD-Q2_K_XL-0000{2,3}-of-00004.gguf
```

If the user scope has no memory controller, use `sudo systemd-run --scope --uid=1000 --gid=1000 -p MemoryMax=4G -- …`.

- **Prediction:** sha256 = `219ea929900dfa9ef091f3aa473fdba6874b65fcb36526d7d851ac9e95856d15`. `gguf_meta.py` reports slack 0. UD shards 2/3 hash to `a4782511…d16d` and `4dffc4a1…662e`.
- **Gate:** all hashes match. `ls -l $MNT/d/LocalAI/models/flash-next-iq3xxs/*00002*` resolves to a 28,800,138,432 B file.
- **Falsified if** a hash differs. Then re-fetch with `-C -`. Do not load a mismatched file.
- **Runtime:** ~1.5–2 h unattended. The earlier unsloth shard implies ≥ 7.5 MB/s, from `list.txt` 16:17 to shard-2 mtime 18:10 for 49.73 GB [C]. Hashing takes ~2–4 min of single-thread CPU; run it between the peer's arms.

### A2 — 68 K slot-steal and prompt-cache round trip under MTP n3 (first GPU window after the peer's queue)

This extends the peer's queued divergent-history gate (8 K, `-c 12288`) to the case that matters for OMP: a foreign request taking the only slot at depth.

Server: the post-reboot winner (`results/flash-20261108-181801-postreboot-mtp-n3-68k.command.json`) with three changes: `--port 18113`, add `--ctx-checkpoints 8 --cache-ram 8192 -lv 3`, and send output to `/tmp/a2-steal.log`.

Client:

```bash
python3 - <<'EOF'
import json, time, urllib.request
U = 'http://127.0.0.1:18113/v1/chat/completions'
def call(b):
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(U, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=3600))
    return r, time.time() - t
R = '$HOME/local-ai/results/'
main = json.load(open(R + 'flash-20261108-68k.request.json'))
r1, w1 = call(main)                                                           # T1: cold 68K
foreign = json.load(open(R + 'flash-20261108-8k.request.json')); call(foreign)  # T2: steals slot 0
main['messages'].append({'role': 'assistant', 'content': r1['choices'][0]['message']['content']})
main['messages'].append({'role': 'user', 'content': '[quote removed]'})
main['max_tokens'] = 256
r3, w3 = call(main)                                                           # T3: back to the main session
t = r3['timings']
print('T1 wall', round(w1), 's | T3 prompt_n', t['prompt_n'], 'cache_n', t.get('cache_n'),
      'prefill_ms', round(t['prompt_ms']), 'tg', round(t['predicted_per_second'], 2), 'wall', round(w3, 1))
EOF
grep -E "exceeds cache size limit|forcing full prompt|restored context checkpoint|prompt cache|created context checkpoint" /tmp/a2-steal.log | tail -12
```

- **Prediction:** T3 `prompt_n` ≤ 2,000 and T3 prefill ≤ 15 s (vs 313 s cold). The log shows the 68 K state saved and reloaded, with no `exceeds cache size limit` and no `forcing full prompt`. T3 decode is within 5 % of 29.78 t/s. The log's checkpoint sizes show the draft-state share (unknown today).
- **Gate:** all four hold, and `check_quality.py` gives PASS on T1.
- **Falsified if** T3 `prompt_n` ≈ 68 K. Then read the state size from the log and retry once with `--cache-ram 16384`. If that also fails, prompt-cache restore does not work for qwen4exp + draft in b12171. In that case revive the "3070 independent server for subagents" row and open an upstream issue.
- **Runtime:** ~25 min (one 313 s cold prefill, an 8 K foreign turn, load and cooldown).

### A3 — Quant screen: Q2_0 vs IQ3_XXS with MTP n3, 8 K then 68 K (after A1)

Interleave the arms: `q2-mtp-rep` → `iq3xxs-mtp` → `q2-mtp-rep2` → *(optional)* `udq2kxl-mtp`. The Q2_0 arms use triage A3's 8 K config, with `--ncmoe 5`.

```bash
DRAFT="-md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max 3"
python3 scripts/mi50-flash-test.py --mode server --mixed --label iq3xxs-mtp3-8k \
  --model $AI_MODELS/flash-next-iq3xxs/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ncmoe 13 --split 42,6 --ctx 10240 --cap 100 --request results/flash-20261108-8k.request.json \
  --extra "--moe-cache-mib 0 -ub 1024 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp $DRAFT"
# UD-Q2_K_XL speed-proxy arm (same flags, its own fit):
python3 scripts/mi50-flash-test.py --mode server --mixed --label udq2kxl-mtp3-8k \
  --model $AI_MODELS/flash-next-unsloth/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf \
  --ncmoe 16 --split 42,6 --ctx 10240 --cap 100 --request results/flash-20261108-8k.request.json \
  --extra "--moe-cache-mib 0 -ub 1024 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp $DRAFT"
python3 scripts/ab_compare.py results/flash-<stamp>-q2-mtp-rep results/flash-<stamp>-iq3xxs-mtp3-8k
```

- **Fitting rule:** if a load OOMs on ROCm0, add +1 to `--ncmoe`. If CUDA0 OOMs, use `--split 43,5`. Record the first config that loads.
- **68 K follow-up:** repeat the winner with `--ctx 73728 --request results/flash-20261108-68k.request.json` and `--ncmoe` +2 from the 8 K fit.
- **Prediction:** IQ3_XXS 8 K decode 30–35 t/s (−15…−25 % vs 40.63). Prefill −10…−30 %. MTP acceptance ≥ Q2_0's (0.78 / 0.93 / 0.93). The 68 K decode is 22–25 t/s.
- **UD falsifier:** if UD decodes ≥ 5 % below IQ3_XXS, UD has no remaining case without a published or measured quality advantage. Park it.
- **Gate:** the two Q2_0 reps agree within 5 %; `ab_compare` is admissible; `check_quality.py` PASS on every arm.
- **Decision rule (owner's trade):** adopt IQ3_XXS as the default if 68 K MTP decode is ≥ 24 t/s (≤ −20 %). Otherwise keep Q2_0 as the default and run IQ3_XXS as "smart mode". Re-decide after A4, which helps both quants equally.
- **Falsified if** IQ3_XXS decodes < 26 t/s at 8 K (< −36 %). Then IQ-format kernels on gfx906 cost more than the placement model predicts, and the quant upgrade waits for card #2.
- **Runtime:** ~4–5 min per 8 K arm × 4, plus ~9 min at 68 K → ~30 min.

### A4 — Port gather-based QSA decode to b12171 for gfx906 (code today; GPU after a build)

**File change, `src/models/qwen4exp.cpp`:**

- Always build `sel_idx` (`:902-907`), not only in the non-fused branch.
- In `build_attn_qsa`, when `n_kv >= 4*n_sel` and `n_tokens <= 8`: for each token, gather its K/V rows with `ggml_get_rows` on the cache views by that token's `sel_idx` row. Then run `build_attn_mha` over the `n_sel` gathered rows with a `[n_sel]` live-mask row (dead slots −inf, per `:931-937`), and concatenate.
  - The per-token loop follows the #28213 comment thread. It keeps MTP verify batches on the fast path; the original decode-only gate never fires under `draft-mtp`.
  - Alternative to test: one union list through `ggml_flash_attn_ext_rows` (present in b12171, `ggml.h:2527`, read by the generic `launch_fattn`).
- Kill switch: `QWEN4EXP_QSA_GATHER=0` (same name as upstream). The masked path stays for prefill.

**Commands (same binary, the env var toggles the arm):**

```bash
python3 scripts/mi50-flash-test.py --mode bench --mixed --label gather-on-d131k --ncmoe 6 --split 42,6 --depth 131072 --nbench 128 --pbench 0 --cap 100
MI50_ENV="QWEN4EXP_QSA_GATHER=0" python3 scripts/mi50-flash-test.py --mode bench --mixed --label gather-off-d131k --ncmoe 6 --split 42,6 --depth 131072 --nbench 128 --pbench 0 --cap 100
python3 scripts/mi50-flash-test.py --mode server --mixed --label gather-on-mtp-68k --ncmoe 6 --split 42,6 --ctx 73728 --cap 100 \
  --request results/flash-20261108-68k.request.json --extra "--moe-cache-mib 0 -ub 1024 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp $DRAFT"
MI50_ENV="QWEN4EXP_QSA_GATHER=0" python3 scripts/mi50-flash-test.py … --label gather-off-mtp-68k …   # same flags
```

The 131 K bench may need `-ub 512` and a higher `--ncmoe` to fit. Keep the two arms identical.

- **Prediction:** spec-off tg at d131072 **+30–60 %**. 68 K MTP decode **+5–15 %** (≥ 31.4 t/s vs 29.78). Prefill unchanged (±3 %). `check_quality.py` PASS on both arms.
- **Gate:** `ab_compare` admissible, run ABAB, peak power within the gate.
- **Falsified if** the spec-off d131072 gain is < +10 %. Then masked attention is not the depth term on gfx906. Move straight to indexer attribution (rocprofv3 with the libdw mount fix, or port PrismML #323 op timing) before any more kernel work.
- **Runtime:** port ~4–8 h [C]. Build ~10–15 min (run it only when the peer's CPU-expert runs are idle). GPU: ~12 min prefill per d131072 bench arm × 2, plus 2 × 9 min at 68 K → ~45–55 min.

### A5 — 262,144 context: allocation, then populated decode (after A3 + A4)

- **Step 1 (2 min per config, no tokens; corpus §90).** Start the server with the A3 winner quant + MTP n3 + gather at `-c 262144 -ub 512 -ctk q8_0 -ctv q8_0 --ctx-checkpoints 8`. Try `-ncmoe 12`, then 14, then 16 (Q2_0; add ~+2 for IQ3_XXS). Read the loader lines: main KV, indexer and the draft-context indexer plane (#30005: the MTP draft carries its own indexer plane).
- **Step 2.** `--mode bench --depth 196608 --nbench 128` with gather on (spec-off depth curve), then a server session that grows by appends with prefix reuse.
- **Prediction:**
  - Q2_0 + MTP fits at `-ncmoe` 12–15.
  - Loader main KV ≈ 3.19 GiB (12.75 KiB × 262,144) and indexer ≈ 1.5 GiB.
  - Spec-off tg at d196608 ≥ 60 % of tg at d32768 with gather.
  - Server decode at > 200 K with MTP is **19–28 t/s (Q2_0)** or **15–24 t/s (IQ3_XXS)**.
  - A cold 262 K prefill takes ~25–30 min, once per session.
- **Gate:** no OOM; no guard trip; `check_quality.py` PASS on the populated turn; no `exceeds cache size limit` at 262 K with 8 checkpoints.
- **Falsified if** decode at > 200 K is < 15 t/s with gather on (Q2_0). Then the residual indexer O(n_pool) cost dominates, and the indexer-fusion row moves to DO NOW.
- **Runtime:** ~10 min for allocation; ~25 min for the d196608 bench prefill; populated session ~40 min.

After A5: the ROCm 10.x pull + rebuild A/B, then indexer fusion if attribution supports it.

---

## 4. What I deliberately reject, and the fact that kills each

- **Rebasing onto mx-llama.cpp / Martin1701 (b10760).**
  - Their depth win is a GQA-6 dense-attention read kernel. Our model is GQA-12 with QSA, and its depth cost is masked attention over the whole cache (N6), which the gather path removes directly.
  - The family's typical value is +5 % (ext, F50). The milpster fork **aborts in MMQ on Q2_0 here** [A].
  - A rebase risks the +81 % MTP path [A].
- **S1 fork / Vulkan as an engine.** Vulkan on our MI50 measured **5.64 t/s** [A]; MoE decode pays **8.7×** on RADV (ext).
- **KVMem / 32 K windowing.** It trades **−1.0 pt** accuracy (ext, dense model) for ~3 GiB on a card where full residency costs only **+3.37 GiB** [C]. It does not touch the real depth cost (N6). Fork support is unverified.
- **f16 KV for depth.** Under MTP it measured **−0.7 %** vs q8 [A]. It would add ~3.2 GiB at 262 K [C].
- **3070 prefill role in the chain.** The unlock measured **+0.7 % prefill / −0.3 % decode** before/after (N11, exit 4). The 42/48-layer MI50 stage bounds prefill, and #27763 caps CUDA at 8 layers.
- **3070 as a separate server now.** Freeing it costs the main model **−9.3 % decode / −11.3 % prefill** [A]. Isolation is better done by the prompt cache (A2).
- **`-ngl` < 99.** Output head on CPU measured **−13 %** [A].
- **Power above 100 W without approval.** 150 W = **+4.3 %** decode [A]; 225 W reaches a **90 °C junction in 88 s** [A].
- **Turbo KV types.** They cost **+222–232 MiB more than f16** on gfx906 (ext, F45).
- **Strata on one card.** **21.96 vs 27.8 t/s** decode [A].
- **Treating `UD-Q2_K_XL` as the "smarter" quant by default.** It is **3.48 GiB larger than IQ3_XXS** (so more CPU spill) and has **no published per-quant quality**. IQ3_XXS has a publisher eval on the exact bytes. UD stays only as a speed-proxy arm.
- **Reopening the rocBLAS/Tensile workaround.** The run path carries **156 gfx906 Tensile entries** (F62).

---

## 5. What I could not determine, and the observation that would close each gap

| Gap | Closing observation |
|---|---|
| Gather gain on gfx906 **under MTP verify batches** (NVIDIA ext: −6.8 % step @101 K; gfx906 has no sparse fallback, so it could be larger) | A4, 68 K MTP pair, same binary |
| Share of the 68 K depth term that is masked attention vs indexer scoring (verify round 123.8 ms @68 K vs 87.5 ms @8 K; slope ~0.6 ms per 1 K tokens per round [A, triage N4]) | A4's spec-off d131072 delta; then a per-op profile (rocprofv3 libdw fix, or port PrismML #323) |
| IQ3_XXS kernel efficiency on gfx906 at equal placement (cannot be equalised: capacity) | A3 8 K arms; tokens/s per GPU-resident layer |
| Local quality of IQ3_XXS vs Q2_0 on *our* coding workload (publisher evals are external; `check_quality.py` is coarse) | A fixed 20–30-problem public coding subset at temp 0 on both quants, scored by tests (INVENT-level effort; until then, ADOPT the publisher table) |
| Whether UD's substituted engram (ISTA bytes) equals unsloth's (sha differs: `5de8b5…` vs `316b46f3…`, same size) | Compare the tensor data section of unsloth's `engram/…IQ4_NL` (sha `69b47…`) against ours. Equal data ⇒ only the split header differs |
| Draft-state size inside checkpoints and prompt-cache entries | A2 log lines (`created context checkpoint … size`, `prompt cache` state MiB) |
| Whether prompt-cache restore works for qwen4exp + draft in b12171 | A2 T3 `prompt_n` |
| Exact 262 K allocation including the draft context's indexer plane (#30005) | A5 step 1 loader lines |
| Quality at 131–262 K for any quant (no long-context eval exists here) | Needle/retrieval at 131 K and 262 K on the A3 winner, after A5 |
| Download bandwidth (the 1.5–2 h estimate is derived from file mtimes) | A1 `curl` progress |
| PSU headroom for card #2 | PSU label plus measured wall power under the current load |
| ROCm 10.x effect on our binaries | Pull + rebuild in the 10.x image (confirm gfx906 Tensile present), then one 8 K + one 68 K arm |
| Whether the owner accepts model storage on the OS NVMe | Owner preference; the alternative is freeing ≥ 47 GB on `$MNT/d` |
| F48 residual (equal wall-clock comparison) | Peer's `scripts/cold_start_pair.py` result |
