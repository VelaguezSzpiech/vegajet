# DeepSeek-V4.1-Flash-1214 on 3× AMD MI50 — Full Certified Handoff (W27 Turbo)

**Updated:** 2026-12-20  
**Repo:** `/srv/dev-bulk/vj-ds41-swarm/repo`  
**Branch:** `feat/ds41-stage3-recipe-e` | **HEAD:** `bcfb1a0` (clean tree, `PRIVACY AUDIT: PASS`)  
**Golden Tags:** `golden-ds41-recipe-e`, `golden-ds41-giga-fitq`  
**Hardware State:** 3× MI50 (`gfx906`, 32 GB HBM2/card), `gpuq` idle (`[0, 1, 2]`), `Swap == 0 B` permanent (`/etc/sysctl.d/99-swappiness.conf`), `build-gpu/vegajet` fresh (`331` 3-column HSACOs in `build-gpu/hsaco/SHA256SUMS`).

---

## 1. Live-Verified Scoreboard (3× MI50, `ctx = 1,048,576`, `M = 12`, `0` Fallbacks)

| Stage | VRAM / Card | KLD (Lower = Smarter) | Eval Score vs Recipe D | Raw M=1 tok/s | MTP Acceptance / tok/s |
| --- | --- | --- | --- | --- | --- |
| **Recipe D** *(Baseline, 5,440E Q3, over cap @ 1M)* | `~32.2 GiB` *(overflows 30.2 cap)* | `0.4808` (high `0.4662`) | Top-1 `87.50%` · Top-5 `56.25%` · ΔPPL `1.243` | `106.71` (`9.37 ms/tok`) | Repeat `219.37` · Code `193.18` *(warm)* · Prose `79.35` |
| **Recipe E Q3 + W27 Turbo** *(5,440E, LIVE 1M, `run09` + `run12`)* | `<= 30.2 GiB` (`53–56 °C`) | `0.4916` (high `0.5571`) | Top-1 `75.00%` · Top-5 `66.25%` · ΔPPL `1.278` · Prose accept `2.33` | Protected `>= 106.71` | **NEW RECORDS:** Prose **`117.21`** (`2.33`) · Code **`137.77`** (`3.20`, cold LRU) · Repeat **`288.90`** MRI / `286.36` clean (`10.64`) |
| **GIGA FITQ `t3/32` + W27 Turbo** *(6,248E, LIVE 1M, `run08` + `run11`)* | **`29.72 GiB`** (`48–54 °C`) | **`0.2082` (`-56.7%`)** · high **`0.1634` (`-65.0%`)** | **Top-1 `93.75%`** · Top-5 `65.00%` · **ΔPPL `0.466` (`2.67×` lower!)** · **`2.36×–3.41×` smarter than E** | Protected *(W26-05 `+21.7%` M=1 FITQ chain)* | Repeat **`246.91`** (`+25.3`, `10.64`) · Code **`118.86`** (`+15.1%` MRI, `3.20`) · Prose **`65.72`** (`0.90`) · Cold Prefill **`5.6×–7.8×` faster (`1,466 tok/s`)** |

### Which Pack to Pick
- **Default / Smartest Daily Driver — GIGA `6,248`E FITQ `t3/32`:** `$MNT/ai-active/models/deepseek/v4.1-flash-1214-giga-fitq` (`86.85 GiB`, `PACK_VERIFIED`, `20,534` tensors, `18,744` routed expert tensors across `6,248` non-uniform experts up to `224E` on sensitive layers, `55/55` super-experts pinned, 40L Qronos `VJH1`, 44E optimal DSpark, verbatim FP8 Engram). Cuts overall KL by `-56.7%` and high-confidence KL by `-65.0%` vs Recipe D (`2.36×–3.41×` lower KL than Recipe E).
- **Maximum Raw/MTP Speed — Recipe E Q3 (`5,440`E):** `$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-e` (`87.95 GiB`, uniform `136E/L` Q3 g64 + Qronos/energy-refit + 44E optimal DSpark). Fastest all-time MTP speeds (`117.21` Prose / `137.77` cold-LRU Code / `288.90` Repeat).

*Note on Prose64 accept gap (W26-06 audit):* Zero FITQ kernel bug — neural first-match is nearly identical (`73.3%` E vs `71.4%` GIGA) and Code64/Repeat128 output SHAs match byte-for-byte. Recipe E only scored higher on Prose64 because it triggered 3 CPU suffix-only hits on a repeated phrase while GIGA generated fresh non-repetitive prose.

---

## 2. What Landed in Waves 24–27 (`c8710b7` → `bcfb1a0`)

| Commit | Summary |
| --- | --- |
| `c8710b7` | Wave 24: Humanized `README.md`, `docs/DEEPSEEK-V41-MI50-RECIPE.md` (with full roadmap & reproducible recipe), 42 private paths cleaned across 28 tracked files. |
| `33bd5b9` → `3c5737a` | Wave 25: Bundled and consolidated all 18 MI50/VegaJet/inference skills into **5 interconnected parent skills** (17 subskills) under `.agents/skills/`. |
| `1611ff1` | Wave 25: Bundled portable `tools/mri/`, `tools/stage3/`, and `tools/daily_driver/` (privacy-clean). |
| `ded03c0` | Wave 25: Added reproducible `844 KB` keep-lists (`model.fitq_t3_6248_pinned.vjscore`, `mtp_keep44_optimal.vjscore`) + portable `pack_giga_fitq.sh` in `recipes/deepseek-v4.1-flash-1214/`. |
| `406c4f5` | Wave 26: Card-0 bit-exact FITQ `M=12` GU (`-23.1%` mixed / `-25.9%` unique), fused `vj_ds41_fitq_down_h128_m.hsaco` (`1.55×–2.09×` faster, `-4.36 to -5.11 ms/40L`), M=1 FITQ chain (`+21.67%`), default batched FITQ cold prefill (`5.6×–7.8×` faster, `1,466 tok/s`), `VJ_DS41_LOW_LATENCY_IO=1` (`6.3×` smaller Engram reads). |
| `e9d34d0` | Wave 27: Card-0 bit-exact batched shared W4 (`1.34×` faster M=12 chain, `combine 3.10×`), fused `vj_ds41_fitq_t3_gu_m.hsaco` (`-80` dispatches/step), 6-wave `38 VGPR` M=12 router (`1.21×–1.24×` faster across E=96/136/224), M=1 `sol_chain` (`13/13` ABBA wins), `VJ_DS41_ENGRAM_PIPELINE=1` + `VJ_DS41_ENGRAM_SUFFIX_HINT=1`, plus discovered `VJ_DS41_DSPARK_ULTRA_V5=1` (`1.57×–1.67×` faster than V3, bit-exact). |
| `bcfb1a0` | Recorded final live 3× MI50 KLD (`run08`/`run09`) and `1M / M=12` W27 Turbo benchmarks (`run11`/`run12`) in `README.md` and `docs/DEEPSEEK-V41-MI50-RECIPE.md`. |

---

## 3. Exact Runtime Flags & Daily-Driver Launch

### One-Command Daily Launch (`pi` Harness Ready)
`~/.pi/agent/models.json` is already configured for `vegajet-local / ds41 / ctx=1048576`.

```bash
# Terminal 1 — starts supervised 3x MI50 server (auto-selects PACK_VERIFIED GIGA; use --model recipe-e for Q3):
export GUARD=/srv/dev-bulk/vj-ds41-swarm/s3_lanes_w16/w16_4_giga_live_cert_script/owner_guard.sh
~/.local/bin/vegajet-ds41 --model auto --port 8080 --ctx 1048576

# Terminal 2 — once READY prints:
pi --offline --provider vegajet-local --model ds41
```

### Exact W27 Turbo Environment Flags (Verified in `run11` & `run12`)
**Note:** `~/.local/bin/vegajet-ds41` currently sets the W26 baseline flags; to get the full **W27 Turbo** speeds recorded in `run11`/`run12`, bake these 5 flags into `vegajet-ds41` (lines 200–206):

- **Shared W27 Turbo flags (both Recipe E Q3 and GIGA FITQ):**
  ```bash
  VJ_ALLOW_GPU=1 VEGAJET_VRAM_ARENA_GIB=30.2 \
  VJ_DS41_IKEY_MXFP4=1 VJ_DS41_COMPACT_VERIFY_ARENA=1 VJ_DS41_TIGHT_ROUTER=1 \
  VJ_DS41_FAST_PREFILL=0 VEGAJET_PREFIX_CACHE_DECODE=0 \
  VJ_DS41_DSPARK=1 VEGAJET_SPEC_CASCADE=1 VEGAJET_DS41_VERIFY=12 \
  VEGAJET_DSPARK_P_MIN=0.20 VJ_DS41_FAST_HEAD=1 \
  VEGAJET_DSPARK_SHORTLIST=/srv/dev-bulk/vj-ds41-swarm/repo/tests/data/dspark_shortlist_32k.bin \
  VJ_DS41_DSPARK_ULTRA_V5=1 VJ_DS41_VERIFY_FAST_SUBMIT=1 \
  VJ_DS41_LOW_LATENCY_IO=1 VJ_DS41_ENGRAM_PIPELINE=1
  ```
- **Additional flags for GIGA `6,248`E FITQ `t3/32`:**
  ```bash
  VJ_DS41_FITQ_T3=1 VJ_DS41_FITQ_VERIFY_BATCH=1 \
  VJ_DS41_FITQ_GU_FUSE=1 VJ_DS41_FITQ_DOWN_H128=1 \
  VJ_DS41_FITQ_VERIFY_GU_FUSE=1
  ```

---

## 4. Storage & Evidence Map

| Location | Drive | Contents |
| --- | --- | --- |
| `$MNT/ai-active/models/deepseek/v4.1-flash-1214-giga-fitq` | `nvme0n1` (500 GB NVMe M.2) | **GIGA `6,248`E FITQ `t3/32`** (`86.85 GiB`, `PACK_VERIFIED`) |
| `$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-e` | `nvme0n1` (500 GB NVMe M.2) | **Recipe E Q3 (`5,440`E)** (`87.95 GiB`) |
| `$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d` | `nvme0n1` (500 GB NVMe M.2) | Legacy Recipe D (`88 GiB`, reclaimable via cleanup script) |
| `$MNT/h/models-engram/deepseek-v4.1-flash-1214` | `sde2` (500 GB SATA SSD) | **190 GiB verbatim FP8 Engram** (shards 47–48, streamed live via `io_uring O_DIRECT` — moving to NVMe will speed up Engram decode) |
| `$MNT/e/models-test/deepseek-v4.1-flash-1214` | `sdc2` (1 TB HDD) | Raw untouched shards 01–46 (`287 GiB`, header-read at load) |
| `/srv/dev-bulk/vj-ds41-swarm/s3_lanes_w16/w16_4_giga_live_cert_script/kl_3way_D_E_GIGA.md` | `sda1` (250 GB SATA SSD) | Exact 3-way teacher KLD report (`D` vs `E` vs `GIGA` against `teacher_16.vjlg`) |
| `/srv/dev-bulk/vj-ds41-swarm/s3_lanes_w27/run11_giga_fitq_w27_turbo_1m_m12/` | `sda1` | Live 3× MI50 GIGA W27 Turbo MRI + `SCOREBOARD.md` + `launch.json` |
| `/srv/dev-bulk/vj-ds41-swarm/s3_lanes_w27/run12_recipe_e_w27_turbo_1m_m12/` | `sda1` | Live 3× MI50 Recipe E Q3 W27 Turbo MRI + `SCOREBOARD.md` + `launch.json` |

---

## 5. Hard Safety Rails (Non-Negotiable)

- **Card-48 anti-freeze cap:** `--arena-gib <= 30.2`, `Swap == 0 B`, `MemAvailable >= 40 GiB`, `TMem < 65 °C` pre-load / `< 75 °C` running, `>= 42 s` cooldown between cold 40L loads, never pack 48 shards concurrently with a live 40L GPU load.
- **Admission & GPU queue:** Always run GPU work through `gpuq run` with `VJ_ALLOW_GPU=1` inside the lease and `pre_gpu_armor.sh` (`ARMOR_ALLOW_DESKTOP_PSI=1` on desktop). Never bypass `gpuq`, `vifted`, or `/opt/vifte/vifte/live_safety.py`.
- **Banned / Proven Traps:** Scalar Q2 on backbone experts, `VJ_DS41_DSPARK_Q2_EXPERTS=1`, per-layer MSE weight patching, quantizing Engram (`$MNT/h`), `bfloat16` PyTorch GEMMs on `gfx906`, and promoting any kernel without a 5-second Card-0 bit-exact A/B silicon win.
- **Pi Astra CLI:** Use `pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high` (or `openai-codex-2`).

---

## 6. Ready-to-Run Follow-Ups (Pick Any in Next Session)

1. **Bake W27 Turbo flags into `~/.local/bin/vegajet-ds41`** (and `repo/tools/daily_driver/vegajet-ds41`) so daily launches get `run11`/`run12` speeds out of the box.
2. **Consolidate to Single M.2 NVMe:** `repo/tools/daily_driver/migrate_ds41_to_single_m2.sh --target $MNT/ds41-nvme --model giga --dry-run` (`277 GiB` runtime or `--full-source` `563 GiB` to detach `$MNT/e`).
3. **Reclaim `206.88 GiB` Disk Space:** `repo/tools/daily_driver/cleanup_after_giga.sh --dry-run`.
4. **Push to GitHub / HuggingFace:** Repo is `PRIVACY AUDIT: PASS` with bundled skills, portable MRI/Stage3/daily-driver tools, and `844 KB` keep-lists. See `s3_lanes_w24/w24_02_github_deploy_hygiene_audit/GITHUB_DEPLOY_AUDIT.md` for DCO-clean push commands; host large artifacts (`86.85 GiB` GIGA pack, `1.4 GiB` Qronos `VJH1` Hessians) on HuggingFace or Release assets.
5. **Optional Quality / Prose Upgrades (Already Staged):**
   - Live `Eval50` + Stage 3B GPU KL-LoRA/Scale-KD: `repo/tools/stage3/run_post_giga_eval_and_heal.sh --dry-run`
   - Fast DSpark-to-GIGA KD alignment: `s3_lanes_w26/w26_10_fast_dspark_kd_align/run_fast_dspark_align.sh`
   - Promote staged Prose tree HSACO fix (`W27-05`, 14/14 strict gate + 11/11 CTests PASS): `s3_lanes_w27/w27_05_prose_tree_symbols_and_gov/`
