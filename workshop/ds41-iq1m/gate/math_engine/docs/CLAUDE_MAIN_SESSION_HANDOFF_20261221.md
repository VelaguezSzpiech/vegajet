# Main Session Handoff — DeepSeek-V4.1-Flash-1214 (GIGA FITQ) on 3× MI50 (`gfx906`) + The Iron Rule

**Timestamp:** `2026-12-21 22:35 CET`  
**Audience:** New Claude main coordinator session taking over directly from the previous coordinator.  
**Repo:** `/srv/dev-bulk/vj-ds41-swarm/repo` (branch `feat/ds41-w31-turbo`, `HEAD de084e9`, 1 modified file: `tools/vj_strict_gate.py` — see §2).  
**Model Pack (READ-ONLY — NEVER MUTATE):** `$MNT/ai-active/models/deepseek/v4.1-flash-1214-giga-fitq` (3× MI50 TP=3, 40 routed FITQ layers, 160/384 RAZOR-pruned experts, `VJ_Q2_DOT8` / T3 routed, native FP8 trunk, 203 GB lossless Engram streamed via `io_uring O_DIRECT` from `$MNT/ai-active`).  
**Hardware:** 3× AMD Instinct MI50 (`gfx906`, 60 CUs, Wave64, `1725 MHz sclk` / `1140 MHz mclk`, `839.7 GB/s` measured HBM2 peak per card, `32.43 GB` VRAM cap per card) + Threadripper 1920X (`12C/24T`, `46.28 GB/s` DDR4, `54.67 GiB` usable RAM, Samsung 970 EVO Plus NVMe `3.215 GB/s` `io_uring`).

---

## 1. Mandatory Operating Rules & Ground Constraints

1. **Zero Overclaims & Evidence Labels:** Always separate `SILICON_VERIFIED` (measured on live 3× MI50), `IRON_RULE_PROVED` (offline formal proof), and `PHYSICS_TARGET` (theoretical bound). Never present warm prefix-replay numbers (`226.9 / 243.4 tok/s`) as novel-text throughput.
2. **GPU Access (`/etc/workstation/GPUQ.md`):**
   - Check status with `gpuq status --json`.
   - **Syntax trap:** For 3-card jobs, ALWAYS use `gpuq run --exclusive --wait 30 --max-sec N --purpose LABEL -- COMMAND` — **NEVER combine `--exclusive` with `--cards 0,1,2`** (mutually exclusive CLI flags).
   - Inside jobs, `gpuq` exports `GPUQ_JOB_ID` (NOT `GPUQ_TOKEN`); use `gpuq verify`.
   - **Transient safety latches (`closed: HOLD: safety latch`):** Agents may clear transient latches themselves via `gpuq recover --dry-run --json` then `gpuq recover`. If `verdict` is `refused-unsafe` (e.g. thermal, clock drop, hardware fault), STOP and report to the user; never bypass.
   - **Note right now:** There were two brief server restarts at `21:34–21:37Z`; check `gpuq status --json` first and run `gpuq recover` if the heartbeat latch tripped again.
3. **Storage Layout (`/etc/workstation/STORAGE.md`):**
   - Models/overlays: build/verify in `$AI_WORK` (`/srv/ai/work/`), then move to `$AI_MODELS` (`/srv/ai/models/<family>/<name>/`).
   - Builds, workers, logs, scratch: `$DEV_BULK` (`/srv/dev-bulk/vj-ds41-swarm/...`).
   - Never mutate live `/srv/dev-bulk/vj-ds41-swarm/repo` or `$MNT/ai-active/models/...` directly from subagents; stage in isolated worker directories and promote only after audit + silicon verification.
4. **The Iron Rule First + Self-Tightening Flywheel:**
   - Every optimization MUST go through `/srv/dev-bulk/vj-ds41-swarm/math_engine/iron-rule` first (`prove`, `what-if`, `compose`, `offload`).
   - Every live silicon measurement MUST be archived into `/srv/dev-bulk/vj-ds41-swarm/math_engine/catalogs/` and logged in `/srv/dev-bulk/vj-ds41-swarm/math_engine/docs/IRON_RULE_ARCHITECTURE_AND_MEGA_BUILD.md` so The Iron Rule continuously tightens.
   - **Novel Methods Policy:** Agents are explicitly encouraged to invent novel, previously untried fusions/algorithms as long as they formally prove against physical limits in The Iron Rule.
5. **Subagents & Audit Loop:**
   - Read `~/.agents/skills/vegajet-iron-rule/SKILL.md`, `~/.agents/skills/agent-audit-loop/SKILL.md`, and `~/.agents/skills/vegajet-self-healing-skills/SKILL.md`.
   - Keep workers strictly offline (CPU + TheRock 7.12 `hipcc` + CMake/Ninja + Python; never touch `/dev/kfd` or `gpuq`).
   - Default heavy offline lanes to DeepSeek (`pi` / `vibe` / `opencode`) or Astra; escalate to Claude Opus only for stubborn blockers or complex multi-file kernel/architecture work.
   - Run adversarial audit loops (`agent-audit-loop`) until `AUDIT.md` hits `VERDICT: PASS` with zero P0/P1 findings.

---

## 2. State of The Iron Rule (`/srv/dev-bulk/vj-ds41-swarm/math_engine/`)

- **Status:** Fully operational, **`66/66` unit tests PASS** (`python3 -B -m unittest discover -s tests`), **`9/9` SHA-256 sealed specs VERIFIED** (`python3 tools/seal_specs.py --verify`).
- **Key Upgrades Sealed & Active:**
  - `./iron-rule prove` + `./iron-rule what-if`: Formal algebraic prover with real MI50 physics.
  - `./iron-rule compose`: Multi-optimization composition & conflict prover (includes `fusion_chain`, `async_bar0_overlap`, `phrase_mtp`).
  - `./iron-rule offload`: Host CPU/DDR4/PCIe/NVMe offload simulator using empirically measured `specs/hw/host_cpu_ram_pcie.json`.
  - **Live Silicon Physics Laws (`engine/equations.py`, `tests/test_silicon_laws.py` 4/4 PASS):**
    - `SILICON_FORMAT_ETA_CAP`:
      - `t3 = 0.491581` (`412.8 GB/s` — 3-bit VALU unpack ceiling)
      - `fp8 = 0.781833` (`656.5 GB/s`)
      - `q2 = 0.965377` (`810.63 GB/s` — live-sealed from `bench_q2_streamer`)
      - `q4 = 1.0`
    - `l1i_overflow_us`: Continuous L1I refill penalty `launches * ((text_bytes - 16384) / 16384) * 31.5` µs whenever `.text > 16,384 B`.
  - **Bounded-Quality Disjoint Channel (`tests/test_rung12_iron_rule.py` 15/15 PASS):**
    - Separate scoreboards: `lossless` vs bounded tiers (`q1_kl_001` ≤0.01 nats, `q2_kl_002` ≤0.02 nats, `q4_kl_0035` ≤0.035 nats, requiring live teacher-forced KL over ≥4,096 tokens).
    - Native `k_eff / 6` dynamic-k scaling and `dense_shard_audit`.
  - **Artificial Gate Rules Removed (per user directive):**
    - In `/srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py` (the ONLY modified file in live `repo/`): removed `low_x4_per_wait < 2.5` as a hard failure (kept as telemetry).
    - In `math_engine`: raised `.text` cap `16 KiB → 64 KiB` (modeled continuously via `l1i_overflow_us`), relaxed `occupancy_bound` `16 → 8` and `empty_wg_bound` `15% → 50%`.
    - Real hardware safety remains strictly enforced: `0` VGPR/SGPR spills, `0` scratch, `0` FLAT, `0` `s_bfe_i64`, `DRAIN=OK`, `HAZ=0`, `195/195` protected W28–W33 `.hsaco` pins.
- **Permanent Playbooks:**
  - `/srv/dev-bulk/vj-ds41-swarm/math_engine/docs/IRON_RULE_ARCHITECTURE_AND_MEGA_BUILD.md`
  - `/srv/dev-bulk/vj-ds41-swarm/math_engine/docs/RAW_M1_TO_200_TOKS_AND_RC2_PLAYBOOK.md`
  - `/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/astra_swarm_results_consolidator/SWARM_CONSOLIDATION_FOR_V3.md`

---

## 3. Complete Live 3× MI50 Silicon Scoreboard (`SILICON_VERIFIED`)

All receipts live in `/srv/dev-bulk/vj-ds41-swarm/math_engine/catalogs/`:

| Milestone / Receipt | Prose64 | Code64 | Repeat128 | Warm TTFT | Raw M=1 (`--spec off`) | Notes & Parity |
|---|---:|---:|---:|---:|---:|---|
| **W33 Reference** | `73.70` | `133.75` | `291.32` | `55.6 ms` | `66.14` | Exact reference SHAs (`57ac156f89cf`, `a10dc92b6b52`, `5aea9ba528f7`) |
| **RC2 Surgical Lossless** (`megabuild_rc2_surgical_live_20261221.json`) | `75.63` | `131.63` | **`294.22`** (record!) | **`8.35–10.30 ms`** (**6.7× faster!**) | — | **6/6 EXACT W33 SHAs**. Flags: `VERIFY_TRUNK_MEGA_POST_ONLY=1`, `RESTORE_COALESCE=1`, `TTFT_ZERO_COPY=1`, `LMHEAD_SHORTLIST_FAST=1`, `ENGRAM_DEEP_PREFETCH=1`, `MTP_PHRASE_SLOTS=1` |
| **Patched RC2 Surgical** (`rung3_patched_rc2_phrase_live_20261221.json`) | **`226.86` warm** (`72.29` clean) | **`243.37` warm** (`128.13` clean) | **`292.52` clean** | **`8.76–10.49 ms`** | — | **100% EXACT W33 SHAs**. Fixes `TTFT_ZERO_COPY` + `MTP_PHRASE_SLOTS` `N−1`/`N` boundary. Novel clean text awaits 117K KD draft weights. |
| **Raw M=1 Base (`opus_q2_ffn_wiring` binary)** | — | — | — | `31.15–33.15 ms` | **`67.98` Prose / `67.43` Code / `65.11` Repeat** | Clean same-binary T3 baseline (`binary=78d569c9a345`, 376 `.hsaco`s, `tmem=49–53 °C`). |
| **Layer Engine v1 → v5** (`moonshot_*_live_20261221.json`) | — | — | — | — | `38.91 → 66.46 (v2) → 65.66 (v5)` | v5 cut `543 → 303` launches/tok (−240) bit-exact, proving T3 Raw M=1 is **VALU-unpack bound (`η=0.49`)**, NOT launch-count bound. |

### Key Micro-Kernel Live Silicon Breakthroughs (`SILICON_VERIFIED`)
1. **Moonshot Falsification Gates (`moonshot_g123_live_silicon_20261221.json`):**
   - **G2 (360-WG L2 epoch barrier, 1M epochs/rank):** `1.44 µs` p50 / `1.60 µs` p99 (`admission_abort_ok: true`, `timeout_abort_ok: true`).
   - **G3 (LL 8-byte BAR0, 6.01B words across 6 links):** `0` tears, `M=1 = 12.80 µs` (beats W33 `15.9 µs`), `M=12 = 111.04 µs`.
   - **G1 (Persistent GEMV `dwordx2`):** `FP8 η = 0.7818` (`656.5 GB/s`), `T3 η = 0.4916` (`412.8 GB/s`).
2. **Rung 1 `Q2 2.25-bpw dp4a` Streamer (`rung1_q2_streamer_live_silicon_20261221.json`):**
   - **`q2_eta = 0.9654` (`810.63 GB/s` out of `839.7 GB/s` HBM2 peak, `0.70%` decode overhead, bit-exact)** vs `t3_eta = 0.5009` (`420.64 GB/s`) → **2.57× faster than T3!**
3. **JUST VERIFIED — Production `VJ_Q2G64` Routed FFN Kernels (`rung1_q2_ffn_kernels_live_silicon_20261221.json`):**
   - Ran `bench_q2_ffn --silicon ./bundle` live across all 3 MI50 cards: **6/6 BIT-EXACT** against CPU oracle (including `-1` and duplicate router IDs).
   - **`vj_ds41_q2_gu_raw`:** `20.57 µs/layer` → **`0.823 ms/tok`** vs T3 `2.545 ms/tok` (**3.09× faster**, beat Iron Rule's `1.083 ms` projection!).
   - **`vj_ds41_q2_down_raw`:** `13.42 µs/layer` → **`0.537 ms/tok`** vs T3 `1.812 ms/tok` (**3.37× faster**, beat Iron Rule's `0.803 ms` projection!).
   - **Combined Routed FFN (40 layers):** `4.357 ms` → **`1.359 ms/tok` (`3.21×` faster, `−3.00 ms/tok` saved!)** + **18.82 GiB VRAM freed** (`6.74 GB/rank`).
   - **Updated Raw M=1 projection (`PHYSICS_TARGET`):** `14.75 ms` (`67.8 tok/s`) → **`~11.75 ms` (`~85 tok/s`, +25.5%)**.

---

## 4. Confirmed Dead Ends & Silicon Regressions (DO NOT REPEAT)

- **`VJ_DS41_DENSE_SHARD_TP3` (Dense Byte Diet):** Formally **DISPROVED** in Iron Rule — break-even at `12.8 µs` LL-BAR0 is `16.1 MB/site/layer`; largest replicated site is `9.2 MB` (all 7 sites `NET_NEGATIVE`).
- **`VJ_DS41_RAW_DYNK_MIN=2` (`rung2a_dynk2_live_20261221.json`):** **−7.6% to −8.0% slower** on fixed 6-slot grid (`67.91 → 62.51` Prose, `67.30 → 62.18` Code, `64.95 → 59.76` Repeat). Real dynamic-k requires dynamic grid compaction (`grid.y = k_active`), NOT skipping work inside a fixed 6-slot grid.
- **`VJ_DS41_LAYER_ENGINE_V3=1` (CSA-only 360-WG launch):** `+1.37 ms/tok` slower at short context (`60.92 tok/s`) due to atomic dispenser overhead.
- **`VJ_DS41_AQL_COMPACT_40L=1` (`port04`):** Live parity FAIL (empty output `e3b0c44298fc` / `no valid argmax`).
- **`VJ_DS41_SHARED_COMBINE_FUSED=1` + `VJ_DS41_MLA_DECODE_FUSED=1`:** `−13.8 tok/s` Repeat128 regression.
- **`VJ_DS41_FITQ_GU_R=1` (`−2%`) & `VJ_DS41_FITQ_GU_M12_G37=1` (`−2.1%`):** Live regressions.
- **`VJ_DS41_BAR0_AR_OVERLAP=1` & `VJ_DS41_DENSE_TRUNK_FUSED=1`:** Audit-flagged in RC2; untested live.

---

## 5. Exact Ready-to-Run Assets & Worker Directories on Disk

| Asset | Exact Path | Current State |
|---|---|---|
| **Production Q2 Routed FFN Build** | `/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/opus_q2_ffn_wiring/` | Compiled (`work/build-gpu/vegajet`, `bench_q2_ffn`, `vj_q2_overlay`), 376-object `bundle/`, `run_q2_ffn_live_bench.py`, `fix_q2_ffn_wiring.patch`, `REPORT.md`. `bench_q2_ffn --silicon` **6/6 bit-exact PASS**; `raw_m1_base` **PASS** (`live_raw_m1_base/`). |
| **Pre-Built 40-Layer Q2 Overlay (58.63 GiB)** | `/srv/ai/work/ds41-q2-overlay/vj_q2_routed.ovl` | **Finished building** (`921.0 s`, 40 layers, 360 entries, `62,956,024,320 B`). Needs `check-overlay` verification + `mv` to `/srv/ai/models/deepseek/v4.1-flash-1214-giga-fitq-q2ovl/vj_q2_routed.ovl` (was interrupted by server restart during `check-overlay`). |
| **Q2 KL Healer (PC16 Refit)** | `/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/astra_q2_kl_healer/` | `heal_t3_to_q2.py` (`46.6 Mweights/s`), `REPORT.md`, `q2_healing_benchmarks.json`. Proved scalar PTQ ceiling = `9.718 dB` (`Down`-only `14.45 dB`); activation-aware PC16 refit lifted pooled W38 SNR `13.52 → 16.19 dB` & chained `10.10 → 16.80 dB`. |
| **Patched RC2 + 117K KD Pipeline** | `/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/astra_rung3_117k_kd_phrase_rc2/` | `host/vegajet`, `fix_rc2_kd_phrase.patch`, `run_stage_b_kd_train.sh`, `run_stage_b_live_bench.sh`. **117K KD progress on disk:** `kd117k_fast/capture-0000/pass1/state.pt` **40/40 DONE**; `pass2/state.pt` **31/40 DONE (only 9 layers L31–39 left!)**. Note: `run_stage_b_kd_train.sh` calls legacy `pre_gpu_armor.sh` which requires owner `--mark-end` refresh on `$HOME/local-ai/run/.cold-end` (or running `stage.py gpu` directly under `gpuq` if user approves). |
| **Multi-Slot Batch Opt (`--slots 4/8`)** | `/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/astra_megabuild_rc2_consolidator/` | `VJ_DS41_MULTISLOT_BATCH_OPT=1` integrated & audit-passed (`−27.4%` packets @ `--slots 4`, `−45.6%` @ `--slots 8`), untested live. |

---

## 6. Immediate Prioritized Next Steps (Ready-to-Execute Commands)

### Priority 1 (IMMEDIATE — ~5 min): Verify & Move Q2 Overlay → Run End-to-End `raw_m1_q2_overlay` LIVE on 3× MI50
1. Check `gpuq status --json` (and run `gpuq recover --dry-run --json && gpuq recover` if the restart tripped the heartbeat latch).
2. Finish `check-overlay` and move the already-built 58.63 GiB overlay into `$AI_MODELS`:
   ```bash
   cd /srv/dev-bulk/vj-ds41-swarm/math_engine_workers/opus_q2_ffn_wiring
   python3 work/tools/repack_t3_to_q2.py check-overlay \
     --pack $MNT/ai-active/models/deepseek/v4.1-flash-1214-giga-fitq \
     --overlay /srv/ai/work/ds41-q2-overlay/vj_q2_routed.ovl --experts 0,1,-1
   mv /srv/ai/work/ds41-q2-overlay/vj_q2_routed.ovl \
     /srv/ai/models/deepseek/v4.1-flash-1214-giga-fitq-q2ovl/vj_q2_routed.ovl
   ```
3. Run **`raw_m1_q2_overlay`** live on 3× MI50 (remember: `--exclusive` WITHOUT `--cards 0,1,2`!):
   ```bash
   cd /srv/dev-bulk/vj-ds41-swarm/math_engine_workers/opus_q2_ffn_wiring
   gpuq run --exclusive --wait 30 --max-sec 1200 --purpose q2-ffn-overlay -- \
     env Q2_OVERLAY=/srv/ai/models/deepseek/v4.1-flash-1214-giga-fitq-q2ovl \
     python3 run_q2_ffn_live_bench.py raw_m1_q2_overlay
   ```
4. **Inspect BOTH speed AND output quality:**
   - Compare `tok/s` against `raw_m1_base` (`67.98 / 67.43 / 65.11 tok/s` — projected `~81–85 tok/s`, **+20–25%** + **18.82 GiB VRAM freed**).
   - Inspect generated text in `live_raw_m1_q2_overlay/rpc_results.jsonl` (straight 2.25-bpw PTQ is at `9.72 dB` weight SNR, so test coherence carefully!).
   - If full 40L PTQ Q2 degrades text coherence, immediately bisect with `raw_m1_q2_l0_19` / `raw_m1_q2_l20_39` (`VJ_DS41_Q2_LAYERS=...`) AND/OR build a healed Q2 overlay using `astra_q2_kl_healer/heal_t3_to_q2.py` (PC16 activation-aware refit) or teacher-forced KL eval (`≥4096` tokens) so the Iron Rule bounded-quality gate can prove it!
   - **Feed the live silicon receipt straight back into** `/srv/dev-bulk/vj-ds41-swarm/math_engine/catalogs/` and update `IRON_RULE_ARCHITECTURE_AND_MEGA_BUILD.md`.

### Priority 2 — Stack the Big Multipliers on Top of Q2 (`810.6 GB/s`, `18.82 GiB` Freed VRAM)
Once live Q2 Raw M=1 speed + quality are measured:
1. **Extend `VJ_Q2G64` to M=2..12 Speculative Verify (`vj_ds41_q2_gu_m` / `vj_ds41_q2_down_m`):** Applies the exact 3.2× routed-FFN speedup to speculative decode → projects **`Repeat128 294 → ~350–400+ tok/s`** and lifts Prose/Code proportionally!
2. **Whole-Layer Persistent Fusion on Q2 (Raw M=1 → `110–150+ tok/s`):** Now that T3's `η=0.49` VALU wall is broken (`Q2 η=0.965`, `1.36 ms` routed FFN), the remaining `~10.4 ms` of Raw M=1 is dense trunk + MLA + BAR0 + launches — prime target for true multi-kernel persistent fusion + dynamic-k with real `grid.y = k_active` compaction!
3. **18.82 GiB Freed VRAM Opportunity:** Now that rank 0 drops from `31.97 GB → 25.24 GB`, explore caching hot Engram tables or higher-precision sensitive layers in VRAM.

### Priority 3 — Finish Final 9 Layers (`L31–39`) of 117K KD → 2×–3× Novel Prose & Code (`150–230` Prose / `230–330` Code)
- `kd117k_fast/capture-0000/pass2/state.pt` is already at **31/40 layers**!
- Ask the user to refresh `.cold-end` (or approve running `stage.py gpu` directly under `gpuq`), finish L31–39 on Card 1, fit `overlay/draft.safetensors`, and benchmark **Patched RC2 Surgical + 117K KD** live on 3× MI50 using `astra_rung3_117k_kd_phrase_rc2/run_stage_b_live_bench.sh`.

### Priority 4 — Multi-Slot (`--slots 4`) Live Test & Promote Patched RC2 Surgical to Live `repo/`
- Run `--slots 4` (`VJ_DS41_MULTISLOT_BATCH_OPT=1` + `VJ_DS41_MULTI_SLOT=1`) live on the RC2 binary.
- Audit and promote the verified **Patched RC2 Surgical** lossless stack (`8.35 ms` warm TTFT, `294.22` Repeat128, `226.9` warm Prose, `243.4` warm Code, 100% exact W33 SHAs) cleanly into `/srv/dev-bulk/vj-ds41-swarm/repo/`.

---

## 7. Multi-Engine Subagent Spawning Guide (Astra, DeepSeek, & Neon via `agy` CLI)

All subagents MUST run **strictly offline** in their own isolated `$WORK` directory under `/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/<lane_name>/` (CPU + TheRock 7.12 `hipcc` + CMake/Ninja + Python only; NEVER touch `/dev/kfd`, `gpuq`, live `/srv/dev-bulk/vj-ds41-swarm/repo/`, or live `$MNT/ai-active/models/...`). Always run `agent-audit-loop` (`~/.agents/skills/agent-audit-loop/SKILL.md`) until `AUDIT.md` reaches `VERDICT: PASS` with zero P0/P1 findings.

### 1. Astra Subagents (`gpt-6.3-astra` via `pi` CLI — fast priority mode)
- Binary: `$HOME/.local/bin/pi` (auto-uses priority fast mode via `$HOME/.pi/agent/extensions/codex-fast.js`, ~3–12 min turnaround).
- Providers available: `openai-codex` (and `openai-codex-2` as secondary pool).
- Cap `--thinking` at `medium` for routine builds/audits (escalate to `high` only for critical deep audits):
  ```bash
  cd "$WORK" && env HOME=$HOME $HOME/.local/bin/pi -p --no-session \
    --provider openai-codex --model gpt-6.3-astra --thinking medium \
    "$(cat "$WORK/prompt.txt")" > "$WORK/astra.log" 2>&1
  ```

### 2. DeepSeek Subagents (Default for ALL New Lanes & Large Parallel Swarms)
- **Primary (`pi` CLI — `opencode-go/deepseek-v4.1-flash`, 1M ctx):**
  Use `--thinking high` (or `--thinking max` for complex multi-file architecture/fusion work):
  ```bash
  cd "$WORK" && env HOME=$HOME $HOME/.local/bin/pi -p --no-session \
    --model opencode-go/deepseek-v4.1-flash --thinking high \
    "$(cat "$WORK/prompt.txt")" > "$WORK/deepseek.log" 2>&1
  ```
- **Secondary (`vibe` CLI — `deepseek-v4-1-flash-1017`, NO `--time-limit`):**
  Mandatory env vars so `vibe` can read API keys from the user session keyring:
  ```bash
  U=$(id -u)
  env HOME=$HOME XDG_RUNTIME_DIR="/run/user/$U"[quote removed]"unix:path=/run/user/$U/bus" \
    $HOME/.local/bin/vibe --auto-approve --workdir "$WORK" \
    --prompt-file "$WORK/prompt.txt" > "$WORK/vibe.log" 2>&1
  ```
- **Tertiary (`opencode` CLI — fallback when `vibe` hits transient 500s or scaling 5–10+ parallel workers):**
  ```bash
  cd "$WORK" && env HOME=$HOME $HOME/.opencode/bin/opencode run --auto --archived --standalone \
    "$(cat "$WORK/prompt.txt")" > "$WORK/opencode.log" 2>&1
  ```

### 3. Neon Subagents (via `agy` CLI — with Manual Paste-Prompt Fallback)
- Binary: `$HOME/.local/bin/agy`
- Verified available Neon model IDs (`HOME=$HOME agy models`):
  - `gemini-4-neon-medium` (`Gemini Neon (Medium)`)
  - `gemini-4-neon-high` (`Gemini Neon (High)`)
  - `gemini-4-neon-xhigh` (`Gemini Neon (XHigh)`)
- **Headless CLI invocation (try this first):**
  ```bash
  cd "$WORK" && env HOME=$HOME $HOME/.local/bin/agy -p \
    --model gemini-4-neon-high --mode auto --dangerously-skip-permissions \
    --add-dir "$WORK" --add-dir /srv/dev-bulk/vj-ds41-swarm/math_engine \
    "$(cat "$WORK/prompt.txt")" > "$WORK/neon.log" 2>&1
  ```
  *(Use `--no-server` if the shared CLI server isn't running or refuses attachment; use `--print-timeout 0` to wait until completion.)*
- **Mandatory Fallback Rule (if `agy` CLI is not allowed, fails auth/permissions, or errors out):**
  Do **NOT** waste turns trying to hack around `agy` CLI restrictions. Instead:
  1. Write the exact self-contained task prompt to `$WORK/neon_prompt.md`.
  2. Print the exact, ready-to-paste prompt block directly in chat for the user to paste into their Neon session, specifying the exact `$WORK` output path where Neon should save its deliverables so you can immediately audit and ingest them once the user replies.
