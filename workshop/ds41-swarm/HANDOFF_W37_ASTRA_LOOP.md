# W37 Astra Closed-Loop Audit & Stage B Handoff (2026-12-20 16:38 CET)

## 1. User Preferences (Always Follow)
- **Subagent model:** Use **`gpt-6.3-astra`** via `pi` CLI (`openai-codex/gpt-6.3-astra` and `openai-codex-2/gpt-6.3-astra`) for all auditors and fixers.
- **Thinking effort:** **`--thinking medium`** ("med fast") for all Astra auditors and fixers.
- **Closed-loop rule:** Every `VERDICT: FAIL` from an Astra auditor immediately spawns an Astra fixer → merge + verify unit test/gate → spawn next-round Astra auditor, repeating until **100% of unlocks return `VERDICT: PASS`** with zero blockers.
- **No shortcuts:** Must satisfy all **Stage B Conditions (A–E)** before declaring done:
  - A. Hardware/lease/storage/toolchain (TheRock 7.12, `$MNT/coding/opt/venvs/rocm-kl-lora/bin/python`, `gpuq`, `pre_gpu_armor.sh --mark-end` clean, `tmem <= 65 °C`, 40s cooldown, golden tags & pack untouched).
  - B. Offline `vj_strict_gate.py` + `--audit --require-audit-pass` (`x4/wait >= 1.5–2.0`, `DRAIN=OK`, `HAZ=0`, `0` spills/flat, `<16 KiB` hot loops) + 3-col `SHA256SUMS` + `test_hsaco_manifest.py` + CPU/ASan/TSan suites.
  - C. Card-0 cold-L2 (`>= 4` rotated banks) all-slot parity + warmed A/B/A speedup proof.
  - D. Full Stage B feature completeness (Unlocks 1–7 + Raw M=1 H128 down/GU + 50K–200K KD + `ds41_fr_spec_32k.bin` + M=12 dynamic tree keeping suffix/splice + 1M ctx Prefill V2/FA2 + per-row `(slot_id, pos)` multi-slot).
  - E. 3× MI50 live parity (exact W33 SHA on lossless arms, Eval50/HumanEval/KLD quality gate on approximate arms, `--slots 4/8` == `--slots 1` parity, 3-run unstamped medians, daily-driver promotion to `~/.local/bin/vegajet-ds41` + `--dry-run` PASS + new golden tag).

## 2. Repo & Commit State
- **Repo:** `/srv/dev-bulk/vj-ds41-swarm/repo` on branch `feat/ds41-w31-turbo`, clean working tree at **`HEAD eef3e82`** (golden tags remain untouched at `bcfb1a0`).
- **Commits added in this Astra audit/fix loop:**
  - `d19128d` — Manifest/CMake/gates for all W37 HSACOs + Unlock 1 `fold_pre` + Unlock 6 + Unlock 7 initial fixes
  - `000285d` — Unlock 4 `vj_ds41_verify_wob_ar_v6_i8` (all 80 BAR0 ARs/step, 30–39 VGPR, `PASS <=40 6-wave`)
  - `4a2f221` — Unlock 5 EP3 MoE weight upload + BAR0 all-to-all initial wiring
  - `d05cf29` — Unlock 4 Astra R1 items 2, 3, 4, 8
  - `54497f2` — Unlock 4 Astra R1 remaining items (wire IDs, fail-closed bindings, epoch rollover, manifest)
  - `0c8ff85` — Unlock 6 Astra R1 all 7 blockers (bonus-aligned suffix, policy/history, 576 Engram plan, ticket guard, kapatch)
  - `95bac81` — Unlock 5 Astra R1 all 9 blockers (`vj_ds41_fitq_ep3.hsaco`: 32 VGPR, 14.8 KiB, `x4/wait=4.29`, `PASS <=40 6-wave`)
  - `d247d27` — Unlock 7 & Part 1 Astra R1 all 14 blockers (`ds41_slot_runtime.hpp`, tokenizer mutex, bounded mailbox, Anthropic temp=0, revisioned scheduler)
  - `534397b` — Unlock 6 Astra R2 (T0 gate, overlap validator — closed `VJ_DS41_ASYNC_CPU_SPEC=1` & aliasing)
  - `eef3e82` — Unlock 2 Part 2: M=12 dynamic speculative tree + `K=8..11` multi-block chaining (`VJ_DS41_DSPARK_M12_TREE=1`, 249 scalar paths + ring commits PASS)

## 3. Live Astra Audit & Fix Scoreboard
- **Unlock 4 (`VJ_DS41_VERIFY_BAR0_INT8=1`):** **`r2_u4` → `VERDICT: PASS`** ✅ (`/srv/dev-bulk/vj-ds41-swarm/s3_lanes_w37_audit/r2_u4/AUDIT.md`).
- **Unlock 2 KD Trainer (`50K–200K`):** `astra_u2_kd_audit` completed (`kd_corpus_upgrade_v2.py` + `test_kd_upgrade.py` + `AUDIT_AND_REPORT.md`). *Note:* remove overly strict `t.version.hip is None` check on line 43 so `$MNT/coding/opt/venvs/rocm-kl-lora/bin/python` can run it cleanly.
- **Unlock 2 M=12 Dynamic Tree (`VJ_DS41_DSPARK_M12_TREE=1`):** Merged (`eef3e82`); **`r1_u2_m12_tree`** auditing now (`/srv/dev-bulk/vj-ds41-swarm/s3_lanes_w37_audit/r1_u2_m12_tree/`).
- **Unlock 1 (`TRUNK_MEGA`) + Unlock 3 (`FITQ_FAST_PREFILL_V2`):** **`astra_r1_u1_u3`** just wrote `fix.patch` (`209 KB`, `/srv/dev-bulk/vj-ds41-swarm/s3_lanes_w37_fix/astra_r1_u1_u3/`) — merge + run tests + launch `r2_u1_u3` (`gpt-6.3-astra --thinking medium`).
- **Unlock 5 (`MOE_EP3`):** `r2_u5` closed all 9 core blockers, 3 polish items left → **`astra_r2_u5`** running (`/srv/dev-bulk/vj-ds41-swarm/s3_lanes_w37_fix/astra_r2_u5/`) → then launch `r3_u5`.
- **Unlock 6 (`GPU_KAPATCH` + `ASYNC_CPU_SPEC`):** `r3_u2_u6` closed `ASYNC_CPU_SPEC` + aliasing, 3 drain-free chained-handoff items left → **`astra_r3_u6_chain`** (`--thinking medium`) running (`/srv/dev-bulk/vj-ds41-swarm/s3_lanes_w37_fix/astra_r3_u6_chain/`) → then launch `r4_u6`.
- **Unlock 7 + Part 1 (`MULTI_SLOT`):** `r2_u7_p1` closed 11/14 blockers, 3 items left → **`astra_r2_u7_p1`** running (`/srv/dev-bulk/vj-ds41-swarm/s3_lanes_w37_fix/astra_r2_u7_p1/`) → then launch `r3_u7_p1`.

## 4. Exact Resume Sequence After `/compact`
1. Merge finished patches (`astra_r1_u1_u3`, `astra_r2_u5`, `astra_r2_u7_p1`, `astra_r3_u6_chain`) + check `r1_u2_m12_tree/AUDIT.md`.
2. Re-audit each merged lane with `gpt-6.3-astra --thinking medium` until **all 7 unlocks return `VERDICT: PASS`**.
3. Run unified CMake rebuild (`vegajet` + all modified HSACOs + `vegajet_verified_bundle` / 3-col `SHA256SUMS` + `test_hsaco_manifest.py` + full CPU/ASan/TSan suites).
4. Resume `HANDOFF_W36.md` GPU pipeline (zero concurrent `cc1plus` builds!):
   - Clear `pre_gpu_armor.sh --mark-end` + 45s cooldown → run `w26_10 --stage fit` (~60s on Card 1) to seal `fast-run/heal/overlay/draft.safetensors`.
   - Card-0 cold-L2 screens for new W37 kernels (`vj_prefill_moe_fitq_t3_v2`, `vj_ds41_fitq_ep3`, `vj_ds41_verify_wob_ar_v6_i8`, `vj_ds41_verify_trunk_mega_*`, `vj_ds41_kapatch`).
   - Run 3× MI50 `run_w36_global_bench.py` (`baseline_w33` → `lossless_w36` → `aligned_w36` → `coprune_aligned_w36` → `fast_prefill_w36` → `raw_m1_w36` + W37 Stage B arms).
   - Bake all live-verified winners into `~/.local/bin/vegajet-ds41` (`--dry-run` PASS), update `HANDOFF.md`/`README.md`, and tag a new golden commit.
