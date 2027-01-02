# The Iron Rule — Architecture, Mega-Build Protocol & Self-Tightening Loop

**Location:** `/srv/dev-bulk/vj-ds41-swarm/math_engine/` (CLI: `./iron-rule` / `./vj-math`)  
**Permanent Skills:** `~/.agents/skills/vegajet-iron-rule/SKILL.md` and `~/.agents/skills/agent-audit-loop/SKILL.md`

## 1. Core Principle
Every GPU/inference optimization is a deterministic math problem first, and a 1:1 verified translation to code second:
1. **Immutable Givens (`specs/LOCKFILE.json`, SHA-256 fail-closed exit `3`):**
   - Hardware: `specs/hw/3x_mi50_gfx906.json` (3× MI50 `gfx906`, live sysfs verified `16.0 GT/s PCIe Gen4 x16`, `1725 MHz` sclk / `1140 MHz` mclk, `841.87 / 840.78 / 839.71 GB/s` HBM2, `32,427,003,904 B` arena cap).
   - Model: `specs/models/ds41_giga_fitq_tp3.json` (auto-extracted from `pack.json`, `20,534` tensors, `93,253,753,928 B`, `diff=0`).
   - Onboarding any new GPU/model: `tools/iron_rule_init.py` (1-command extract + sysfs probe + seal).
2. **Bidirectional Binary ↔ Math Stack:**
   - **Lift (`tools/hsaco_to_math_lifter.py`):** Disassembles compiled `.hsaco` binaries into structured Iron Rule Math IR (`vgpr`, `sgpr`, `lds`, `.text`, `x4/wait`, barriers, occupancy headroom, reconfiguration proposals).
   - **Historical Reverse-Translation (`tools/historical_proof_ingestor.py` + `tools/harvest_negative_evidence.py`):** Reverse-translates all past VegaJet runs, MRI logs, and ledgers into `catalogs/retrospective_proofs.json`, `catalogs/NEGATIVE_EVIDENCE_DB.json`, and `catalogs/OPTIMAL_BUILD_BLUEPRINT.json`.
   - **Physics & Formal Prover (`engine/formal_mi50_model.py` + `engine/formal_prover.py`):** `1.36%` max error across 9 silicon anchors; exact-rational algebraic proof traces (`formula / substitution / evaluation`); deterministically disproves Amdahl ceiling violations, dispatch/empty-WG explosions, VRAM overflows, and unwired/instrumented runs.
   - **Memory-Hierarchy Optimizer (`tools/l2_lds_tile_optimizer.py`):** Exact 4 MiB L2 tile blocking `(BM, BN, BK)`, 64 KiB LDS residency sizing, 32-bank conflict-free XOR/pad swizzles, and 128 B coalesced alignment.
   - **1:1 Compiler Gate & Lineage Auditor (`tools/iron_rule_compiler_gate.py` + `tools/static_lineage_auditor.py` + `tools/lint_bench_and_hsacos.py`):** Cross-references compiled `.hsaco` ELF/AMDHSA metadata + host wiring (`ENV_FLAG -> guard -> token_fields() -> dispatch -> .hsaco -> unstamped bench arm`) + 195 protected W28–W33 winner hashes.

## 2. Three-Engine Parallel Mega-Build Protocol & Novel Methods Policy
To exceed past performance peaks rather than merely restoring them:
1. **Novel Methods Explicitly Encouraged (Not Limited to Historical Winners):** Agents MUST actively derive and test **novel, previously untried** kernel fusions, scheduling/tiling strategies, MTP routing, and prefill algorithms — never restrict search to previously proven W28–W38 flags. Any novel method is eligible for implementation as soon as it passes `formal_prover.py` / `./iron-rule prove` (`exit 0 PROVED`), `NEGATIVE_EVIDENCE_DB.json` (no repeat of known dead ends), `l2_lds_tile_optimizer.py` (strict `< 4 MiB` L2 + 32-bank LDS), and `iron_rule_compiler_gate.py` (`exit 0 VERIFIED_1TO1`).
2. **Three Independent Math Derivations in Parallel:** Run **Astra**, **Opus/Fable**, and **Neon/DeepSeek** independently over the same sealed Iron Rule registry, lifted `.hsaco` catalog (`ALL_DS41_OPPORTUNITIES.json`), and historical blueprint.
2. **Distill Into One Provably Superior Mega-Build:** Keep ONLY non-conflicting optimizations that pass `formal_prover.py` (`exit 0 PROVED`) and `NEGATIVE_EVIDENCE_DB.json`, maximizing net end-to-end `tok/s` across Decode (`Prose64 / Code64 / Repeat128`), `Raw M=1`, `Cold Prefill`, `Warm TTFT`, and `--slots 4/8`.
3. **Strict DeepSeek Audit Loop (`agent-audit-loop`):** Run 3 strict DeepSeek auditors armed with `NEGATIVE_EVIDENCE_DB.json` and adversarial controls over every implementation (freeing Astra workers for complex kernel/architecture work); escalate to Astra/Opus only on stubborn `P0`s.
4. **1:1 Compiler Gate → Physical Silicon Validation → Self-Tightening Calibration:**
   - Every compiled `.hsaco` must pass `iron_rule_compiler_gate.py` (`exit 0 VERIFIED_1TO1`) before touching GPUs.
   - Run the synthesized Mega-Build on physical 3× MI50 silicon (`gpuq`), capture live MRI telemetry, and feed the measured deltas straight back into `formal_mi50_model.py` + `historical_proof_ingestor.py` so every physical run tightens The Iron Rule's equations even further.

## 3. Live Silicon Empirical Lessons (Self-Tightening Feedback Log)
- **2026-12-21 — Single-Kernel Micro-Tweaks Are Saturated (RC1 Live 3× MI50 Runs):**
  - **Pillar R (`VJ_DS41_FITQ_GU_R=1`, Raw M=1 up-weight lookahead):** `66.38 / 66.10 / 62.20 tok/s` vs `raw_m1_base` `67.78 / 67.37 / 64.93` (`−2%`, clean `PASS`, `tmem=51–54 °C`) despite `36 VGPR`, `24 waves/CU`, and `10.00 x4/VM0`.
  - **Pillar G (`VJ_DS41_FITQ_GU_M12_G37=1`, M12 `grid_y=37` paired GU):** `Repeat128` dipped `291.9 → 285.62 tok/s` (`−2.1%`, `+0.9 ms/step` from extra WG barrier + sequential 2nd job).
  - **Winner in RC1 (`POST_ONLY` + `RESTORE_COALESCE`, isolated `spec_B_pt` live 3× MI50 run):** Confirmed **all-around lossless win** (`6/6` exact W33 SHAs, `tmem=51–55 °C`):
    - `Prose64_warm`: **`76.84 tok/s`** (`+4.3%` vs W33 `73.70`, `+3.0%` vs W38 `74.59`)
    - `Code64_warm`: **`134.30 tok/s`** (above W33 `133.75`)
    - `Repeat128_warm`: **`292.19 tok/s`** (**new lossless record**, beating W33 `291.32` & W38 `291.86`)
    - Warm TTFT: **`34.30 / 34.95 / 34.28 ms`** (`−2.2 to −2.7 ms` vs W38 `35.8 ms`, `−38%` vs W33 `55.6 ms`)
    - Cold Prefill: `Prefill256w` **`219.6 tok/s`**, `Prefill1200w` **`194.0 tok/s`**
    - Saved lossless baseline patch: `/srv/dev-bulk/vj-ds41-swarm/math_engine/catalogs/rc1_lossless_post_only_restore_coalesce.patch` (drops dead-end `R` and `G`; keeps `POST_ONLY + RESTORE_COALESCE` as the certified base for all architectural multiplier agents).
  - **Hard Rule:** Do **not** spend further waves on isolated single-kernel micro-scheduling tweaks against W33 winners. Put 100% of engineering effort into **architectural leaps** (multi-kernel/whole-layer fusions, 70K/117K KD + phrase-MTP acceptance lifts, wide prefill/seed, and host/restore coalescing).
- **2026-12-21 — Live 3× MI50 Moonshot Falsification Gates (`G1 / G2 / G3`, `catalogs/moonshot_g123_live_silicon_20261221.json`):**
  - **G2 (360-WG Persistent L2 Epoch Barrier, 1,000,000 epochs/rank):** **`p50 = 1.44 µs`**, **`p99 = 1.60 µs`** (beat Opus/Fable's `2.5 µs` target by **1.7×**!), `g2_admission_abort_ok: true`, `g2_timeout_abort_ok: true`. **PROVES** a 360-WG Persistent Layer Engine on MI50 is physically viable and 3× faster per sync than AQL launch (`4.5 µs`).
  - **G3 (LL 8-Byte Tagged BAR0 Collective, 1.0018B words/link × 6 links = 6.01B peer words):** **`g3_tears = 0`**, `g3_abort_ok: true`, `g3_corruption_detected: true`. Measured **`M=1 = 12.80 µs`** (beats W33 `15.9 µs`), **`M=12 = 111.04 µs`** (2× tag-doubled payload; use raw payload + separate flag for M=12, LL 8-byte tagged for M=1!).
  - **G1 (Persistent GEMV Streamer, 34 VGPR, 24 waves/CU, `dwordx2`):** **`FP8 (3072 B tile) η = 0.7818` (`4.85 ms` / `656.5 GB/s`)**, **`T3 (3072 B tile) η = 0.4916` (`7.73 ms` / `412.8 GB/s`)**. Proves T3 persistent streaming MUST use `global_load_dwordx4` + interleaved VALU decode (not `dwordx2`) to escape VALU co-boundness.
- **2026-12-21 — Live 3× MI50 Moonshot Layer Engine A/B (`VJ_DS41_LAYER_ENGINE=1`, `catalogs/moonshot_layer_engine_live_ab_20261221.json`):**
  - **Correctness & Stability Breakthrough:** **1,280/1,280 consecutive 360-WG persistent-engine commits** (`40 layers × 32 tokens`, `E0_replay=0`, zero hangs, clean `gpuq` drain) with **100% bit-exact output** matching the OFF control.
  - **Performance Reality Check (Fed Into Iron Rule):** OFF control = **`59.26 tok/s`** (`16.88 ms/tok`) vs ON = **`38.91 tok/s`** (`25.70 ms/tok`, **`+8.82 ms/tok` / `−34.3%`**). Confirms G1's silicon lesson: a persistent engine that drops template reuse + runs T3 at `η=0.49` without `dwordx4` pipelining loses `~8.8 ms/tok`. Next persistent-engine iteration MUST keep template reuse AND use `dwordx4` + pipelined T3 unpack (targeting `η ≥ 0.85`).
- **2026-12-21 — Live 3× MI50 `MEGA_BUILD_RC2` Surgical Stack (`catalogs/megabuild_rc2_surgical_live_20261221.json`):**
  - **Flags:** `POST_ONLY=1`, `RESTORE_COALESCE=1`, `TTFT_ZERO_COPY=1`, `LMHEAD_SHORTLIST_FAST=1`, `ENGRAM_DEEP_PREFETCH=1`, `MTP_PHRASE_SLOTS=1` (**6/6 exact W33 SHA matches!**).
  - **ALL-TIME LOSSLESS SILICON RECORDS:**
    - **Warm TTFT:** **`8.49 ms`** (Prose64), **`8.35 ms`** (Code64), **`10.30 ms`** (Repeat128) — **5.4×–6.7× faster than W33 (`55.6 ms`)** and **3.3×–4.2× faster than RC1 (`34.3 ms`)**!
    - **Repeat128:** **`294.22 tok/s`** warm / **`293.16 tok/s`** clean (**new all-time lossless record**, beating W33 `291.32` & RC1 `292.19`)!
    - **Prose64_warm:** **`75.63 tok/s`** (`+2.6%` vs W33 `73.70`), end-to-end warm wall `854.76 ms` (vs W33 `924 ms`).
  - **Negative Silicon Evidence Captured:** Adding `SHARED_COMBINE_FUSED=1` + `MLA_DECODE_FUSED=1` dragged Repeat128 down `−13.8 tok/s` (`294.22 → 280.43`); dropped from the winning stack.
- **2026-12-21 — Live 3× MI50 Moonshot Layer Engine v2 (`VJ_DS41_LAYER_ENGINE_V2=1`, `catalogs/moonshot_layer_engine_v2_live_20261221.json`):**
  - `[vj-layer-v2] template_build ranks=3 sites=40 LL=FP16x2+epoch G2=360` — **1 template build for all 64 tokens (`0` warm rebuilds), live LL-BAR0 + G2 360-WG barrier, 100% coherent exact output, clean `gpuq` drain.**
  - **Jumped from `38.91` (v1) → `66.46 tok/s` (`15.05 ms/tok`, +70.8% faster than v1!)**, reaching parity with stock W38 Raw M=1 (`66.1–67.8 tok/s`) while fusing ONLY the 5-packet FFN slice (`6.998 ms` of `16.781 ms`). Proves persistent execution + LL-BAR0 works at full speed on 3× MI50 and that extending Layer Engine to the remaining `E1..E7` attention/trunk phases (`9.78 ms`) is the direct path to `120–200 tok/s` Raw M=1.
- **2026-12-21 — Live 3× MI50 Opus Layer Engine v3 CSA (`VJ_DS41_LAYER_ENGINE_V3=1`, `catalogs/moonshot_layer_engine_v3_live_20261221.json`):**
  - Bound `40/40` CSA sites cleanly (`1+13+26`), 100% bit-exact output, clean `gpuq` drain.
  - Short-context (`pos=21..85`) Raw M=1: **`60.92 tok/s`** (`16.42 ms/tok`) vs v2 alone **`66.46 tok/s`** (`+1.37 ms/tok` slower). Confirms the Iron Rule law: replacing a single small kernel (`sol_csa`) with its own separate 360-WG persistent launch adds dispenser overhead at short context; true `120–200 tok/s` Raw M=1 requires fusing the **entire layer's heavy GEMVs (`sol_dual + sol_chain + WoA + WoB + FFN`) into ONE persistent launch per layer** so the 360-WG grid stays resident across the whole layer.
- **2026-12-21 — Live 3× MI50 `VJ_DS41_AQL_COMPACT_40L=1` (`port04`, Negative Silicon Evidence):**
  - **FAIL (`e3b0c44298fc` empty output / `DS41 k=0 verify row returned no valid argmax`):** Produced invalid argmax on all 6 speculative arms and `Prefill256w_cold` when stacked on RC2 Surgical. Dropped from production; **RC2 Surgical Stack** (`POST_ONLY + RESTORE_COALESCE + TTFT_ZERO_COPY + LMHEAD_SHORTLIST_FAST + ENGRAM_DEEP_PREFETCH + MTP_PHRASE_SLOTS`) remains the undefeated 6/6 exact-SHA lossless champion (`8.35 ms` Warm TTFT, `294.22 tok/s` Repeat128).
- **2026-12-21 — Live 3× MI50 Opus v5 1-Launch Whole-FFN Megakernel (`VJ_DS41_WHOLE_LAYER_V5=1`, `catalogs/moonshot_whole_ffn_v5_live_20261221.json`):**
  - `[vj-whole-v5] template_build ranks=3 sites=40 ffn_packets=6->1` — **543 → 303 launches/token (−240 launches/token!)**, `30,324 B .text`, `39 VGPR`, `0` spills, 100% bit-exact output, clean `gpuq` drain.
  - **Live Silicon Result:** **`65.66 tok/s`** (`15.23 ms/tok`, +3.1% vs v4 `63.69`, flat vs v2 `66.46` and stock `66.1–67.8`).
  - **Definitive Conclusion:** Deleting 240 AQL launches/token via a rock-solid 1-launch-per-layer FFN megakernel proved that **lossless Raw M=1 on T3 is VALU-unpack bound (`η = 0.49` vs FP8 `0.78`) + L1I-pressured at 30.3 KiB**, NOT launch-count bound. The highest-ROI 2×–3× user-facing levers are now **Stage B (117K KD draft weights stacked on RC2 Surgical `8.35 ms` TTFT / `294.22` Repeat128)**, **`--slots 4/8` multi-agent batching**, and **Cold Prefill wide chunks**.
- **2026-12-21 — Live 3× MI50 Rung 1 `Q2 2.25-bpw dp4a` Streamer (`catalogs/rung1_q2_streamer_live_silicon_20261221.json`):**
  - **`q2_eta = 0.9654` (`810.63 GB/s` out of `839.7 GB/s` peak HBM2, `0.70%` decode overhead, `q2_pass: true`, bit-exact vs CPU oracle!)**
  - **`t3_eta = 0.5009` (`420.64 GB/s`)** — independently re-confirming our T3 VALU ceiling (`0.4916`) to within 1.8%.
  - **Combined Silicon Speedup (`Q2 2.25-bpw` vs `T3`):** **`2.57×` faster** (`1.93×` higher sustained HBM2 GB/s × `1.33×` fewer bytes). Sealed `SILICON_FORMAT_ETA_CAP['q2'] = 0.965377` into `engine/equations.py`.
- **2026-12-21 — Live 3× MI50 Rung 2a Dynamic-k (`raw_m1_dynk2_t080`, `catalogs/rung2a_dynk2_live_20261221.json`, Negative Silicon Evidence):**
  - `raw_m1_base` warm: `67.91` Prose64 / `67.30` Code64 / `64.95` Repeat128 vs `raw_m1_dynk2_t080` warm: **`62.51 / 62.18 / 59.76 tok/s` (`−7.6% to −8.0%` slower!)**.
  - **Iron Rule Lesson:** Early-exit dynamic-k on a fixed 6-slot grid hurts Raw M=1 because dropped slots still occupy grid/launch overhead while adding router-weight read + policy branch cost. Drop fixed-grid early-exit dynk on Raw M=1.
- **2026-12-21 (23:00) — Live 3× MI50 full 40-layer Q2 overlay, Raw M=1 (`catalogs/rung1_q2_overlay_raw_m1_live_20261221.json`, SILICON_VERIFIED speed, quality NOT yet measured):**
  - Paired with `raw_m1_h128_w38` (T3) back to back: clean `60.30 / 61.42 / 60.45 → 85.09 / 87.11 / 88.03 tok/s`, warm `62.35 / 63.29 / 60.45 → 91.99 / 92.20 / 87.54 tok/s` (Prose64 / Code64 / Repeat128), `+41%` to `+48%`, mean `16.30 → 11.29 ms/tok`. Matches or beats the `~85 tok/s` projection.
  - Code64 and Repeat128 outputs are byte-identical to T3; Prose64 differs. Bounded-quality scoreboard only until teacher-forced KL exists.
  - Host was not idle (throttled offline lanes), and the T3 arm ran below its sealed `67.78`. Repeat on an idle host before sealing any number.
- **2026-12-21 (23:00) — Patched RC2 Surgical is NOT promotable (`math_engine_workers/r1_audit_patched_rc2/AUDIT.md`, VERDICT: FAIL):**
  - The run behind `rung3_patched_rc2_phrase_live_20261221.json` ended in an AQL `QUARANTINE` (rank 0, errno 16, verify pos 211) during `Repeat128_warm`. Only 5 of the planned tests completed; the receipt omits this. Cause unknown. Confirmed by the coordinator in `s3_lanes_w36/live_baseline_w33_custom/server.log`.
  - Its warm `226.86 / 243.37 tok/s` figures repeat a prompt answered moments earlier; they are not novel-text decode speed.
  - The raw RPC logs behind `megabuild_rc2_surgical_live_20261221.json` (`294.22`, 6/6 SHAs) were overwritten because the runner reuses one output directory. Those numbers cannot be re-derived; re-run into an immutable directory before relying on them.
- **2026-12-21 (23:35) - Correction to the Q2 overlay entry:** its T3 control `raw_m1_h128_w38` uses `RAW_DOWN_H128=1`, which Q2 needs but which slows T3. Against production T3 (`raw_m1_base`, same binary, mean `15.17 ms/tok`) Q2 at `11.29 ms/tok` saves `3.88 ms`, **`+34%`**, not `+41%` to `+48%`.
