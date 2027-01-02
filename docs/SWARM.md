# VegaJet 4-Tier Local Swarm Architecture (3× MI50 `gfx906`)

VegaJet's local swarm stack (`tools/swarm/`, exposed via `vegajet-run router --swarm`, `vegajet-run swarm`, `vegajet-run delegate`, and `~/.local/bin/{swarm,swarm-router,swarm-delegate,hy41-delegate,nano-delegate,qwen4-delegate,ds41-delegate}`) orchestrates all four flagship local engines with **less harness, more model**:

- **Unrestricted `reasoning_effort="max"` by default** across all tiers (`max_tokens >= 16384`), live-changeable per request (`max | high | medium | low | off` + optional `thinking_budget`) via `--effort`, HTTP header `X-Swarm-Effort`, or Pi `/effort <level>` with **zero server restart**.
- **Sticky-first wave router (`127.0.0.1:8150/v1`)** calibrated to measured NVMe-to-HBM2 reload times so multi-model swaps never thrash (`<= 10%` swap tax).
- **Clean-room isolation & executable gates:** `fanout` (ephemeral `git worktree` + shared `sccache` via `SCCACHE_BASEDIRS`, auto-pruned), `relay` (wiping scratch scripts and failed transcripts between legs), and `escalate` (batch-deferred handoff of minimal failing reproducers).

## 4-Tier Engine Matrix & Reload-Calibrated MEWD Floors

| Tier | Model & Port | Live Engine & Power | Active Cap | Measured Reload / MEWD | Best Role |
|---|---|---|---:|---:|---|
| **Tier 1** | **HY4.1 Flash** (`:8100`, `hy4.1-flash`) | `hy41-brakefix-v3` (1×1M solo) / `hy41-multi-v1` (`hy41-c2`/`c3`/`c4`, `175 W`, Q5 + prefix RAM) | `1–4` | `55.1 s` / **8 min (`480 s`)** | Fastest cold start, 1M solo or C=2/3/4 parallel coding (`77/65/57` plain, `90/70` suffix), `--repeat-guard` |
| **Tier 2** | **Qwen4-35B-A3B** (`:8090`, `qwen4-35b-a3b`) | `vegajet-qwen4` (`175 W`, `q4_park` SSD) | `16` (`250K`) / `30` (`118K`) | `68.0 s` / **10 min (`600 s`)** | Wide 8–16 worker coding fanouts, bulk map/extract |
| **Tier 3** | **Mistral 5 Nano** (`:8137`, `mistral-5-nano`) | `nano-fast` (1–4) / `nano-swarm` (5–10), `175 W` | `4` / `8` (cap 10) | `102.9–111.1 s` / **17 min (`1020 s`)** | Heavy 45+ min multi-file & bug-hunt sprints (`-concise` opt-in only) |
| **Tier 4** | **DeepSeek V4.1 Flash IQ1_M** (`:8110`, `ds41-iq1m`) | `vegajet-ds41-iq1m` (`42f812a1`, resident `iq_serve` + DSpark Q3, `175 W`) | `1` (`C=1`) | `96.7–98.2 s` NVMe / `0 s` Turn 2+ / **15 min (`900 s`)** | Apex solo escalation (`110–155 tok/s`, `VmSwap == 0` guard; explicit only) |

## Pipeline Depth by Job Duration
- **< 20 min:** **1-Tier Sticky** (`model="auto"` stays on whichever VRAM-resident model is warm; `0 s` swap tax).
- **20–60 min wide sweep:** **2-Tier `Qwen4 -> HY4.1`** (`55 s` switch; skips Nano's `103–111 s` load).
- **45+ min multi-file sprint:** **2-Tier `Nano -> HY4.1`** (or Nano-only).
- **Multi-hour / apex escalation:** Escalate hard leftovers to **DS4.1 IQ1_M (`:8110`)** in a single batched wave (`X-Swarm-Force-Switch: 1`).

## Commands & Sub-Profile Controls
```bash
# Unified CLI via vegajet-run (or direct ~/.local/bin/* symlinks)
./vegajet-run delegate --status
./vegajet-run router --swarm --port 8150 --auto-switch
./vegajet-run swarm fanout --model auto --workers 4 --task task.md --repo /path/to/repo --verify 'pytest -q {}' --out /srv/dev-bulk/swarm-work/f1
./vegajet-run swarm relay  --model hy41 --legs 3 --task task.md --repo /path/to/repo --verify 'cmd {}' --out /srv/dev-bulk/swarm-work/r1
./vegajet-run swarm escalate --failures fails.jsonl --to-model ds41 --out /srv/dev-bulk/swarm-work/e1

# HTTP headers on :8150/v1:
#   X-Swarm-Effort: max | high | medium | low | off
#   X-Swarm-Profile: nano-fast | nano-swarm | qwen4-250k | qwen4-118k
#   X-Swarm-Force-Switch: 1   (override sticky MEWD for batched escalations)
```

## DeepSeek V4.1 Flash IQ1_M (`:8110`) Measured Speed Profile (`175 W`, 384E + DSpark Q3)
- **Cold Load:** `96.7 s` from NVMe `/srv/ai/hot` (`98.2 s` via `swarm-router`, down from `218.5 s` on SATA); **`0 s` reload on Turn 2+** (`0.59–0.62 s` wall time via resident `serve-v1/iq_serve`).
- **Prefill:** **`547–603 tok/s`** at default `--slots 36` (`320–328 tok/s` at `--slots auto` / 140 slots).
- **Decode — Real World vs. Peak:**
  - Hard/unpredictable prose (novels): `75.2` plain / `~74–76 tok/s` drafted (short ~1.2K), `68.4` plain / `~67.6 tok/s` drafted (1M).
  - Real-world technical / Q&A / reasoning: **`~78–87 tok/s`** short (`~78.4` clean prose avg, `86.9` Q&A); **`77.5–90.5 tok/s`** at 1M (`77.5` at 36 slots / `86.6` at 140 slots; arXiv papers `85.6–90.5`).
  - Peak structured math / code / edits: **`110–155+ tok/s`** (`155.2` Turn 1 / `114.5` Turn 2 live on NVMe at `175 W`; repetitive edits up to `~140–160+`).
  - Typical coding/reasoning session starting from short–medium context: **`~550–600 tok/s` prefill** and **`~80–115 tok/s` decode** (`VmSwap == 0`, `C=1`, 69/384 experts offloaded to host DDR4).

## Shared plans for parallel workers (experimental, local, opt-in)

When workers edit **the same plan or handoff**, use `./vegajet-run swarm plan` instead of overwriting one Markdown file. The unit is a short text block: two concurrently written paragraphs remain separate; two disconnected replacements of the same block both survive for a coordinator to reconcile. This orders edits, not intentions. It doesn't arbitrate ownership, merge source code, replace the experiment ledger, or accelerate inference.

```bash
# Run from the checkout. All workers of one local user can address the same named plan.
plan() { ./vegajet-run swarm plan sprint-1 "$@"; }
plan init
id=$(printf '%s' 'Compare the two launch profiles.' | plan add)
printf '%s' 'Follow up with a negative control.' | plan add --after "$id"
plan show --ids                       # visible stable IDs and text (JSON)
printf '%s' 'Compare the profiles at equal occupancy.' | plan replace "$id"
plan show                             # human-readable blocks in converged order
```

`add` defaults to append; `--start` inserts at the front. `delete ID` tombstones that observed block (a stale/hidden anchor is rejected for insertion/replacement). A lost CLI reply is **not** an exactly-once edit: check `show --ids` before retrying an `add`. Snapshot delivery, in contrast, is idempotent.

**Use it in a real wave:** add `--handoff-plan sprint-1` to an existing `swarm fanout` command. The named plan must exist. Shell/Pi workers and verification commands explicitly participating in that wave receive `VJ_SWARM_PLAN`, `VJ_SWARM_WORKER`, and `VJ_SWARM_PLAN_CLI`. For example, a local shell worker can run:

```bash
printf 'Lane %s: verify the reconnect path.' "$VJ_SWARM_WORKER" |
  "$VJ_SWARM_PLAN_CLI" swarm plan "$VJ_SWARM_PLAN" add
```

A delegate-only model can't execute that command itself. For all fanout backends, the coordinator appends **one count-only receipt** (how many workers passed the selected verification, or completed without verification) and returns its block ID in `summary.json`. A failed receipt is reported as an error without discarding completed artifacts. Without the flag fanout writes no receipt and exposes no plan variables to shell workers. Nothing automatically embeds plan text in inference prompts, raw logs, or public reports. Keep code in its existing worktree. Promote only reviewed, sanitized outcomes into the evidence ledger.

**Disconnected workers:** use complete snapshots, not a copy of the live SQLite database. `merge` seeds an absent replica with a fresh writer identity, or joins the same document without replacing local edits. No server, listener or background synchronizer is started. Example using only private local pipes:

```bash
peer=$(mktemp -d)                       # fresh private directory OUTSIDE the checkout
plan export | VEGAJET_PLAN_DIR="$peer" ./vegajet-run swarm plan peer merge
printf '%s' 'Verify reconnect after restart.' |
  VEGAJET_PLAN_DIR="$peer" ./vegajet-run swarm plan peer add --start
VEGAJET_PLAN_DIR="$peer" ./vegajet-run swarm plan peer export | plan merge
plan show
```

Storage defaults to `$XDG_STATE_HOME/vegajet/swarm-plans` (fallback: `~/.local/state/vegajet/swarm-plans`). Use a private, local POSIX filesystem with reliable SQLite locking; `.sqlite` files are owner-only. This is **not encryption or peer authentication**: plans/exports contain plaintext; don't publish them or exchange untrusted input. Earlier exports, tombstoned text in old backups and local disk remnants aren't securely erased. When intentionally saving an export, use `umask 077` outside the checkout. Full snapshots must include every anchor. Unknown IDs, cycles, mixed document IDs, contradictory records and oversized inputs are rejected without a partial commit. Old snapshots can't resurrect deleted blocks. `init` never overwrites an existing plan.

**Algorithm and limits:** independent [FugueMax implementation (Algorithm 1 + §V-C)](https://arxiv.org/html/2305.00583v3#S5.SS3), applied to blocks rather than keystrokes. Left siblings use stable replica/counter IDs; right siblings use the reverse order of their original successor, including tombstones, then IDs. The local SQLite transaction commits the writer counter and complete document together. Each plan is capped at 1,024 blocks **including tombstones**, 8,192 UTF-8 bytes per block and a 1 MiB snapshot. Use a fresh plan per campaign; don't delete tombstones to extend a live document. This intentionally uses full snapshots and bounded tree replay, not an unbounded editor, a task lock, or a many-host service.

**Qualify without a GPU:** `python3 -B -m unittest -v tests.test_vj_swarm_plan` or `ctest --test-dir build/cpu-release -R '^test_swarm_plan$' --output-on-failure` after CPU configuration. For a useful local A/B, use the same tasks, model, concurrency and verification gate with and without the plan. Count accepted handoffs, lost/duplicated follow-ups, manual reconciliation time and verified tasks per hour. Do not infer a tokens/s or productivity gain from the CPU tests.
