# Flint v3 on the MI50 box — how it's run, findings, and speed (session b66928, 2026-11-15)

> **Full engine reference:** `results/flint-v3-complete-reference-b66928.md`
> (model facts, custom kernel inventory, every flag with meaning+why, source delta,
> DFlash, rebuild procedures). This file is the operational quickstart.

Status: **Integrated into OMP via the local model router; smoke-checked in a real
OMP session.** This is the operational reference. Evidence runs:
`20261115T1344Z-b66928-flint-v3-omp-check` (main, PASS) and
`20261115T1348Z-b66928-flint-dflash-omp-check` (dflash-dual, PASS).

## 1. How to use it in OMP

Flint is wired into the same infrastructure as the other local models:

- **Router route:** `flint` → `flint-server.service` → `127.0.0.1:8016`
  (`$MNT/coding/projects/omp-local-router/router.py` ROUTES, backup
  `router.py.bak-b66928-flint`). Switch models inside OMP as usual; the router
  stops the other engine and starts Flint automatically (exclusive GPU switching,
  guards checked).
- **OMP registry:** provider `flint`, model `flint/flint`
  ("Flint 32B v3 optimized (MI50, 262K)"), contextWindow 262144, reasoning off
  (matches the server flag), maxTokens 32768. Registry backup:
  `~/.omp/agent/models.yml.bak-flint-20261115T145832Z`.
- **Service unit:** `~/.config/systemd/user/flint-server.service` — starts the
  launcher below with CTX=262144, self-acquires `run/gpu.lock` via the kit, guards
  and 150 W caps enforced by the kit preflight.

Start/stop manually (the router does this for you):
```bash
systemctl --user start flint-server.service
systemctl --user stop  flint-server.service
```

Manual launch without systemd (same thing the unit runs):
```bash
bash $HOME/local-ai/run/flint-v3-campaign-37e5de/flint-v3-best.sh
# long OMP sessions: MAX_RUN_SECONDS=86400 SUSTAINED_POWER_APPROVAL=... (the unit sets these)
```

**Rollback (v2, qualified 59.04–59.21 t/s):**
```bash
bash $HOME/local-ai/run/flint-59afbb/flint-v2-best.sh
```

## 2. The configuration and why (highest levers)

| Setting | Value | Why |
|---|---|---|
| Release | `mi50-native-engine/releases/20261115T124800Z-gfx906-v3-1199074` | v3 candidate; operator suite 173/173 PASS flags-on |
| Profile | `optimized` (single card, `SPLIT=none`, DEVICES=0) | v2 qualification showed single card ≈ dual for Flint; dflash-dual is the two-card option |
| `GGML_CUDA_GFX906_MMVQ=1` | ON | v3's custom gfx906 MMVQ dispatch — **the big decode lever** (see §3) |
| `GGML_CUDA_GFX906_GROUPED=1` | ON | shared-expert grouped kernel (independent of MMVQ) |
| `GGML_CUDA_Q8_1_CACHE=1` | ON | per-graph q8_1 activation cache (prefill lever) |
| `GGML_CUDA_FLINT_AMAX_FUSE=1` | ON | fused amax kernels |
| `GGML_CUDA_REPACK=0` | OFF | repack measured ~1.6 t/s SLOWER on Flint MoE + 25 s first-prompt spike (v2 campaign) |
| `GGML_CUDA_AR_BF16_THRESHOLD=0` | OFF | FP32-exact collectives (bf16 wire loses precision) |
| Tensile | bundled release runtime | tuned `~/gfx906-tensile-63` REJECTED (SIGSEGV on 2nd prompt) |
| KV / ctx | f16, CTX=262144 (full) | full context per user request; see §4 load-test result |
| Server | `--reasoning off --temp 1.0 --top-p 0.95 --top-k 20` | kit defaults, matched in OMP registry (reasoning false) |

**Do NOT run this release with the four kernel flags off.** The stock MMVQ
fallback returns wrong results for q8_0/q5_K tail-row shapes (11 failing rows,
uninitialized-read signature). The flags-on gfx906 path is clean (0 failed rows on
the exact same shapes). Analysis:
`.omp/diagnoses/v3-mmvq-flagsoff-glu2-crash.md` (this also reclassified the
earlier "glu=2 crash" — it was a complete suite with failing rows, not a crash).

## 3. Measured speed in real OMP (engine-log diagnostics, single session each — NOT a qualified A/B)

Main config (v3 optimized, single card), occupied context ~13.4–13.7K tokens:

| Metric | Value |
|---|---|
| Cold prefill (8,941-token first prompt) | **883 t/s** (10.1 s) |
| Warm prefill (182–325 new tokens, cached 13.4K) | 465–617 t/s |
| Decode (62–3,087-token turns) | **78.7–83.5 t/s** (~12.0–12.7 ms/token) |
| OMP whole-task wall (incl. tools) | task1 45.6 s, task2 58.6 s |

dflash-dual (speculative, own-head drafter, DRAFT_N_MAX=3, target ROCm0 + draft ROCm1):

| Metric | Value |
|---|---|
| Cold prefill | 858 t/s |
| Decode | **98.8–111.6 t/s** (~9.0–10.1 ms/token) |
| Draft acceptance | 0.55–0.72, mean accepted length 2.87 |

**What the numbers mean:** decode at ~13.7K occupied context holds ~80 t/s
non-speculative; dflash speculation lifts it to ~99–112 t/s in its one sample.
Prefill is ~880 t/s cold. These are one-session diagnostics; no repeated A/B, no
v2 comparison arm, and no long-context (32K+ occupied) measurement was run —
deferred per the user's minimal-scope directive. The v2 reference number
(59.04–59.21 t/s, same GGUF/ctx/sampler) suggests v3 flags-on is a real decode
improvement, but that comparison was not re-run under this campaign — treat it as
a lead, not a measurement.

**Highest levers, in order of evidence:**
1. `GGML_CUDA_GFX906_MMVQ=1` — enables the custom gfx906 MMVQ kernels (and avoids
   the broken fallback). The decode rate at ~13.7K ctx (~80 t/s vs v2's ~59) is
   the main gain, though a controlled A/B was not run.
2. dflash speculation — +20–35% decode in one sample, acceptance 0.55–0.72.
   Costs the second GPU (draft on ROCm1).
3. `GGML_CUDA_REPACK=0` — avoiding a measured regression (v2 campaign).
4. Bundled Tensile — avoiding a measured SIGSEGV (v2 campaign).

## 4. Full context (262144)

The model trains to 262,144 and is **configured at full context** (CTX=262144 in
`flint-server.service`, contextWindow 262144 in the OMP registry, ROUTES context
262144). This has NOT been load-verified yet (deferred: no GPU window needed for
the config). Arithmetic: KV at 32K measured 983 MiB → ~7.9 GiB at 262144 on top
of ~23.6 GiB weights — very tight on one 32 GiB card (~0.9 GiB headroom).

**If the first full-context start OOMs** (watch `journalctl --user -u
flint-server.service`), the documented fallback is:
```bash
# 1. edit ~/.config/systemd/user/flint-server.service: Environment=CTX=131072
# 2. lower the ROUTES context in $MNT/coding/projects/omp-local-router/router.py to 131072
# 3. systemctl --user daemon-reload && systemctl --user restart omp-local-router
```
131072 fits with ~4.8 GiB headroom. The router's identity check compares the
backend's reported n_ctx against the ROUTES value, so both must match.

## 5. Deferred / untested (explicit)

- Ablations of the four flags; head-only profile; MAX/SUM collectives; occupied
  long-context qualification; DFlash N_MAX=7 and dflash-single; speed A/B vs v2
  and vs non-speculative; repeated samples (3×) for any figure above.
- The flags-off MMVQ fallback defect is documented, not fixed (excluded by config).
- Replay fixture caveat: graph-replay PASS was observed but `hipGraphLaunch`
  execution was not independently verified.

## 6. Files

- Launcher: `run/flint-v3-campaign-37e5de/flint-v3-best.sh`
- Service: `~/.config/systemd/user/flint-server.service`
- Router: `$MNT/coding/projects/omp-local-router/router.py` (+ `.bak-b66928-flint`)
- OMP registry: `~/.omp/agent/models.yml` (+ `models.yml.bak-flint-*`)
- OMP provider used by the acceptance harness:
  `run/flint-v3-campaign-37e5de/omp/flint-provider.ts` (direct 8016, no router)
- Checks: `omp/omp-check.sh`, `omp/omp-check-dflash.sh`
- Runs: `results/runs/20261115T1344Z-…`, `results/runs/20261115T1348Z-…`
- Campaign ledger: `run/flint-v3-campaign-37e5de/ledger.json`
- Handoff: `~/.omp/handoffs/2026-11-15-b66928-flint-v3-minimal-handover.md`
