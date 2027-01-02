# Ornith-1.5-122B — "go" checklist (2026-11-09, audit-revised)

State (refreshed 2026-11-09 13:20Z by 32eab2): `run/NO-GPU-STOP` was cleared at 12:27Z by a74857, who currently owns the
MI50 (`STATUS.md`). Step 0 is done. Check `STATUS.md` → GPU before step 1. Each arm runs through
`scripts/bench_record.py` (`docs/BENCHMARK-STANDARD.md`). Original line: "State now: `run/NO-GPU-STOP` present,
no lease held, `dpm=auto`, `gpu_busy 0`."
Commands assume `cd ~/local-ai`. **The gate rule below is the single definition** — anywhere else that says
"identical text" is wrong for cross-engine comparison.

## 0. Clear the stop (only on an explicit user go)

```bash
rm ~/local-ai/run/NO-GPU-STOP
```

## 1. Negative control — 1 minute

```bash
SHIPPED=1 scripts/ornith-model.sh strata       # the IMAGE's engine 0.1.55, not our build
```
Expected: a **load refusal** naming the expert format. If it loads, the static analysis behind the six patches is
wrong and nothing further should run. (`SHIPPED=1` exists for exactly this; before the audit it was impossible.)

## 2. Reference for the gate — llama.cpp, KV forced to f16

```bash
KVT=f16 scripts/ornith-arm-llama.sh ref 4096 --n-cpu-moe 22 -t 16
```
KVT=f16 because q36's KV is **fp32** (4096 B/pos/layer × 13 attention layers ≈ 53 KB/pos, ≈14 GB at 262K), so a
q8-KV reference would differ for a reason that is not the model. Known-good partial: R2 **17.42 t/s** at 4K,
prefill 227.2 t/s, prompt 3 849 tokens.

## 3. The gate — blocks every Strata number

```bash
scripts/ornith-arm-strata.sh gate 4096          # SPLIT unset: base engine, no split
scripts/compare_tokens.py --ref run/ornith-llama-ref-4096 --cand run/ornith-arm-strata-gate-4096 \
        --url http://127.0.0.1:8101 --min-prefix 32 --min-agree 0.90
```

| Criterion | Threshold |
|---|---|
| sample validity | non-empty, `finish_reason != length` (max_tokens is **1024** in `results/prompts/turns.json`) |
| first divergence | ≥ **32 tokens** on c1, c2, c3 and R2 |
| teacher-forced top-1 agreement | ≥ **0.90** over the reference tokens |
| exact text equality | **not required across engines** — different kernels, different accumulation order |

**Fail** = early divergence, empty/truncated sample, or agreement below 0.90 → stop, report, do not benchmark a
wrong engine.

**The one place exactness IS required:** `SPLIT` unset but the **split binary** vs the base binary. Same kernels, so
tokens must be identical — that is how you prove the split build changed nothing when disabled.

## 4. Speed arms, in order (only after a pass)

> **64K-ONLY (user decision, 2026-11-09):** every speed arm runs at ~64K prompt / ~66K max-context. The 16K/128K/262K
> rows below are dropped for now. At 64K, fp32 KV = 3.5 GB, ~121 slots/layer estimated (engine auto decides).

| # | Command | Question |
|---|---|---|
| 1 | `CTX=16384 scripts/ornith-model.sh strata` (slots default to **engine auto**) | does the native path work at all? |
| 2 | `SLOTS=<n> …` vs auto | does my VRAM estimate match the engine's own? (fp32 KV: ~137 at 16K, ~58 at 262K) |
| 3 | `MTP=0` vs `MTP=1` vs `MTP=2` | is the drafter worth anything here? (`MTP` is now a launcher variable) |
| 4 | `CTX=258048 …` | the target. **Do not use 262144**: prompt + question would exceed the context |
| 5 | `KVT=q8_0 scripts/ornith-arm-llama.sh mtp1 4096 --n-cpu-moe 25 -t 12` | llama.cpp MTP, on the engine we trust |
| 6 | `-t 6/8/10/12/16` | Zen1 SMT cost |
| 7 | `--moe-cache-mib 2048` as its own arm | needs >75 % hits on PCIe 3.0 |
| 8 | `scripts/ornith-host-arm.sh baseline 4096` then `… vulkan 4096` (1eed0d's harness) | 3070 as expert holder. Gate: `--list-devices` shows ROCm0 **and** Vulkan0. Verdict line is INFO: `llama_model_load: Vulkan0 model buffer size = ~4410 MiB`; abort if Vulkan0 appears as a **layer** device |
| 9 | split arms — see §5 | last, and only with the pack machinery in place |

## 5. The split arm is NOT `SPLIT=1`

The split engine only engages when experts are **packed and pinned**: `g_pinned` is filled only on the
`from_pack` + profile + `STRATA_Q36_RAM_GB>0` + `STRATA_Q36_SPLIT=1` path (`q36_engine.cu:3669`), and Ornith's
42.3 GiB of experts stays below the 0.75×RAM packing trigger. Requirements, in order:

1. `STRATA_Q36_PACK=1` with a writable `PACK_FILE` — **~42 GB, needs user approval** (`$MNT/d` has 56 GB free);
2. a profile written by a `STRATA_Q36_PROFILE_OUT` run;
3. `STRATA_Q36_RAM_GB` set;
4. `-e` passthrough of the `STRATA_*` variables into the container (the arm passes them; `/models` stays `:ro`).

**Acceptance for a split arm:** the engine log must contain `split: N RAM-tier experts pinned`. Without that line
the split did not engage and the row is a base-engine row wearing a split label.

With the split **on**, do not expect exact equality with the base: GPU q8_1 vs CPU Q8_K differ, and `sp_frac`
auto-balances. Fix `STRATA_Q36_SPLIT_FRAC`, judge by `STRATA_Q36_SPLIT_CHECK` tolerance plus token agreement.

## 6. After every run

```bash
scripts/ornith-model.sh stop     # container down, DPM restored from run/ornith-dpm-before
scripts/lease-clear.sh           # the OMP hook fires on command TEXT, even for dry runs
```

## 7. Never

- `STRATA_Q36_VERIFY` on Ornith: its `vx_`/`vh_` buffers are sized for N=2048 (`:1814`, `:1981`).
- `-sm none` or `-ts 1,0` for the 3070 arm (drops Vulkan0 / sends every layer there).
- A Strata speed row before the gate passes. No 35B-A3B figure borrowed for the 122B.
