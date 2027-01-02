# Ornith-122B for agent loops — what else can make it faster

Session **fd2b67**, 2026-11-09. Research loop Q1000–Q1022 (`results/research-log-mi50.md`); queue threads
T71–T78. **Nothing in this document was measured on this machine.** Every number is labelled *reported*
(another rig, with its conditions) or *DERIVED* (my arithmetic from logged local facts). The only local
measurements cited are the existing baseline rows and the GGUF header read.

## The question

"Someone may have released an agent-native framework or skill that already squeezes the model and the
hardware — what else can we do for Ornith?"

## Short answer

**No released framework runs this model on this hardware, and the mechanisms that would help are already
in the binary we have.** The three surfaces that measurably move wall-clock per agent turn are:

1. **Prompt-cache survival** — llama-server's context checkpoints. We have them, on by default, and we have
   never configured or measured them. This is free and it is the biggest single lever (2 order-of-magnitude
   TTFT differences are documented).
2. **Speculative decoding with the model's own MTP head** — already merged, already in our build, never run
   with the flag on this file. +22.7 % decode measured on the closest published rig.
3. **Expert placement** — decode is capped by the CPU's share of routed experts, not by RAM or PCIe
   bandwidth (arithmetic below). Smaller expert quant / more VRAM per expert is the only lever that changes
   that constant.

Two engine-level mechanisms from 2026 papers are worth porting into `strata-ornith-*` (Tail-Replay, int8
recurrent-state cache) but both are work, not configuration, and the first needs a cheap premise test
before a port.

## What exists, and why it is not a drop-in

| Candidate | What it does | Verdict |
|---|---|---|
| llama-server **context checkpoints** (`-ctxcp`, `-cms`, `-cram`, `-sps`) | Keeps the non-rewindable part of a hybrid/recurrent cache (our 36 GDN layers) in host RAM so turn 2+ resumes instead of re-prefilling | **The lever.** Present in our b12171 binary. Config-level. |
| **MTP** (`--spec-type draft-mtp`) for `qwen35moe` | Uses Ornith's own `blk.48` NextN head as drafter | Present; G-EN-01 says the block is skipped without the flag. Speed still unmeasured here. |
| SGLang **radix cache + int8 recurrent state** | One int8-compressed GDN state per radix node, copy-on-write on hit | Design to steal for Strata. gfx906 has no SGLang path. |
| **Tail-Replay** (arXiv 2608.30310) | Rebuilds the GDN state from a 5–10 % tail instead of storing checkpoints; 9.1–14.3× TTFT at 32K, 92.8–99.9 % quality retention on GDN hybrids | Best structural idea found. Unported to any GGUF engine; needs a premise test here first. |
| **RTP-LLM** / **llm-d 1.0 "agent-aware serving"** / **Cache Engineering for Agents** | Move per-turn cost from O(context) to O(delta); session-aware routing; agent-controlled KV drop/repos | Architecturally right, all vLLM/SGLang/Kubernetes-class. No gfx906, no GGUF MoE. |
| **llama-agent** (`gary149/llama-agent`, MIT, 296★) | A C++ agent harness **inside llama.cpp**: `--backend local` runs inference in-process (no server, no socket, no slot reassignment), with `/compact`, skills, `AGENTS.md`, MCP, `/stats` | The closest released "agent-native framework". Inherits llama.cpp's mechanisms — no new kernel or cache — but removes the server/slot boundary that loses checkpoints. Needs a gfx906 build. |
| **pi_agent_rust**, **OpenCode** | Agent-side: context budgeting, tool-output truncation, turn coherence | Agent-side only. Useful for *tokens sent*, not for t/s. OpenCode's base system prompt is ~10 k tokens — that is prefill we pay every turn. |
| **`allanschramm/local-model-autotuning`** | A bounded **auto-tuner**: finite neighbour search over context × llama.cpp flags, maximising TPS under a **+1 % PPL ceiling**, with SQLite evidence, Pareto frontier, watchdog/circuit-breaker/crash-journal guards — plus three agent skills and a discovery library | **The only framework that actually does the optimisation.** Method worth adopting; not vendorable here (PolyForm Noncommercial, Windows/CUDA-shaped, upstream b11577, no gfx906 path, and our runs must go through `bench_record.py`). |
| Packaged "local inference skills" (nousresearch `llama-cpp`, `local-llm-expert`, registry clones) | `SKILL.md` + references: Hub discovery URLs, quant heuristics, VRAM tables | Knowledge only, no measurements, no hybrid/gfx906 content. Nothing we do not already hold. |
| **ngram/draftless spec modes** | `ngram-simple/map-k/…` | **Dead for this model class** — see below, measured −0.3 % to −19 %. |
| External draft model (`-md`) | Small same-family model drafts | **Dead here** — measured −75 %. Draft spends the same expert loads; acceptance cannot repay. |

## Installed tooling (2026-11-09, session fd2b67)

`allanschramm/local-model-autotuning` is installed, and its measurement **method** is now available as
`skill://local-model-autotuning` (registered; takes effect at the next session start — `omp skill list`
already lists it, this session's skill index is frozen).

| Item | Path / value |
|---|---|
| Clone | `~/src/local-model-autotuning` (upstream `557266c`, 2026-10-31, **PolyForm Noncommercial 1.0.0** — personal research only) |
| Venv | `~/src/local-model-autotuning/venv` (py3.12, `requirements.txt` installed) |
| Wrapper | `~/src/local-model-autotuning/run-here.sh` — sets `AUTORESEARCH_LLAMA_CPP_ROOT=$HOME/src/llama.cpp` and prepends `$HOME/rocm-7.2.1-v5/lib` to `LD_LIBRARY_PATH` |
| Baseline | `autoresearch/core/config.py`: Ornith IQ3_XXS-B, `CTX 65536`, `N_CPU_MOE 22`, `KV q8_0`, `-b 4096 -ub 2048`, `-t 16`, `SPEC draft-mtp` n=1, `CACHE_REUSE 0`, `VRAM_LIMIT_MB 30000`, `TPS_FLOOR 5.0`, `REASONING off` (reapply with `./venv/bin/python patch_config.py`) |
| First plan | `plans/ornith-64k-cpu-moe.json` — `N_CPU_MOE` 18/20/22/24 × `UBATCH_SIZE` 512/1024/2048, `minimum_context 65536`, `max_trials 8` |
| Local code patch | `autoresearch/core/hardware.py` VRAM probes now read `amdgpu` sysfs and pick the **largest** device; without it the tuner detected only the RTX 3070 and clamped `VRAM_LIMIT_MB 30000 → 7936`. Documented in `PATCHES-local.md`, verified: total 32752 MiB, free 32266 MiB, limit resolves to 30000 |
| Evidence | `<clone>/results.db` (`tuning_runs`, `tuning_trials`) + `tuning-artifacts/<run-id>/` |

**Not started yet:** a real Search loads the 51.7 GB model and runs inference, so it needs the MI50 lease,
the 100 W cap, an active guard, and a `bench_record.py run` wrapper (B1). Its SQLite is tuning evidence, not
our run record.

## Lever 1 — make the prompt cache survive an agent loop (free)

*Mechanism (reported, source-read against master 2026-07-29, Q1010):* a context checkpoint is **not** a KV
copy; it stores only `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` state — the recurrent state of our GDN layers.
Full-attention KV is rolled back by truncation and never checkpointed. Checkpoints are created at user-message
boundaries; `-cms` is an *eviction floor*, not a cadence.

*Reported effect:* with `--ctx-checkpoints 0`, a hybrid Qwen3.5 reprocessed all 7,300 prompt tokens every
turn; at the defaults, turns 2–4 processed 25–34 tokens (Q1004). Per-checkpoint cost logged at 62.8 MiB (35B
MoE Q4), 149.6 MiB (27B q8_0 KV), 188–213 MiB (longer slot); 32 checkpoints ≈ 4.7 GiB (Q1010).

*What goes wrong, and it is all agent-shaped:*

| Trigger | Cost | Our exposure |
|---|---|---|
| Any volatile token before the divergence point (timestamp, regenerated rules, reordered tool list) | whole cache | agent frameworks inject these at the top of the system prompt |
| Per-turn trimming / per-message compaction | whole cache | our workflow rewrites history constantly |
| Agent turns shorter than `-cms` 8192 | each per-turn checkpoint is created then evicted | **Ornith turns are ~1.5–3 k tokens — this bites by default** |
| One HTTP 400 (context exceeded) | the slot's entire checkpoint set (2.19 GiB logged in one step) | a 64K launch with a long tool result hits this |
| Compaction | next turn is cold | unavoidable, but "compact less often, more thoroughly" |

*Cheapest tuning we have not done:* our q36 runs **fp32 KV** (issue #2464). The 122B shape is 48 layers with **12 full-attention layers of 2 KV heads × 256** ⇒ **24 KiB/token at f16** ⇒ 0.81 GB at 32K, **1.5 GiB at 64K**, 3 GB at fp32 (Q1022). The f16-KV patch is already built (perf-P1); at 64K it returns ~1.5 GiB of VRAM, which is ~1.7 expert layers of the IQ3_XXS file (0.86 GiB each) — a direct transfer from CPU to GPU experts (Lever 3). Note the counter-claim too: f16 beat compressed `turbo3` KV at moderate prompts on an M4 Pro, so the trade is a context-length question, not a speed one (Q1021).

*A checkpoint on this model should be small:* it stores the **recurrent state only** — 36 GDN layers × value-heads × 128 × 128 × 4 B, i.e. tens of MiB, because the 12 attention layers' KV is truncatable. 32 checkpoints ≈ ~1 GiB, not the 4.7 GiB reported for other models; read the `size=` field at `-lv 4` to confirm (Q1022).

*Our state:* the 4K baseline already reuses (`prompt_n 35` on turn 2, Q1008) — nothing is broken, but at 64K
with an agent history we have no measurement and no configuration.

*Action (launcher/config only):*
- `-cms` ≈ median agent turn length (start at 2048; measure the erasure lines).
- `-ctxcp`: start at 32, then compute the upper bound from measured `size=` lines and cap to the RAM budget.
- `-cram`: **set it explicitly, do not take the 8 GiB default.** Checkpoints and the idle-slot hot-swap pool are
  host RAM (PR #16391), and on this box host RAM is also ~41 GiB of resident experts plus the page cache of an
  NTFS-mounted 51.7 GB file. 512–1024 MiB, and watch for the page-fault burst when prompts shift domain
  (Q1027). Two other defaults are already right: `-sps` is 0.10 and `--cache-reuse` is 0 on our binary (Q1028).
- `--parallel 1` (already true for single-user); `-sps` default 0.10 is fine when one slot exists.
- Harness: pre-flight the token budget so a request never gets a 400; never switch models mid-session.
- Observe with `-lv 4` and the response `timings.prompt_n` / `cache_n` — the reprocessing warning is
  trace-level on 2026 builds and invisible at default verbosity.

*Prediction to test:* at 64K, an append-only agent history goes from "full 64K prefill each turn" to a few
hundred tokens; a mid-history edit costs (checkpoint → edit point) instead of the whole prefix. **Falsified
if** `prompt_n` on turn 2 is not ≪ the first turn's at 64K with `-cms 2048`.

## Lever 2 — MTP, at n=2 (free, already merged)

*Reported (one RTX 3090, Qwen3.6-35B-A3B UD-Q4_K_XL — the same 3:1 GDN hybrid MoE family, llama.cpp
`3737e4137`, greedy, 10 prompts, paired per block):* `spec-mtp-n2` **+22.7 %** (78.4 % acceptance),
`spec-dflash-n2` +26.3 % (needs a model-specific head we do not have), `ngram-map-k4v` −0.3 %,
`ngram-mod-n24` −10.9 %, `ngram-cache` −19.0 %, external draft model **−75 %** (Q1015).

*Noise floor on that rig:* the same configuration measured 12× in one day spans **+17.3 % to +26.7 %** on
byte-identical output. A single A/B here cannot distinguish a 20 % gain from a 5 % one; use repeats.

*Our state:* G-EN-01 — the MTP block is skipped without `--spec-type draft-mtp`; G-MS-03 was measured with
MTP off. The go-checklist has the MTP arms queued but unrun.

*Action:* the launcher **already passes `--spec-type draft-mtp --spec-draft-n-max 1`** (Q1028), so the arms are
`MTP=0` (control) vs the shipped n=1 vs `--spec-draft-n-max 2`, with repeats (B3/B4) and `--reasoning off`
(G-EN-06) so acceptance is not measured through thinking tokens. Prediction: +15–25 % decode at 4K and at 64K
for n=2 over n=0; if acceptance is under ~50 % on code turns, MTP is a no-go on this file.

## Lever 3 — placement: where the CPU stop is

*DERIVED from this machine's GGUF header (Q1019: `scripts/gguf_meta` walk of shard 1):*

| Quantity | Value |
|---|---|
| Expert tensors | `blk.*.ffn_*_exps`, **IQ3_XXS**, 8 of 256 experts used, 28 expert layers in shard 1 (48 in total) |
| Bytes per expert layer | 0.86 GiB |
| Expert total (48 layers) | ≈ 41.4 GiB (of the 51.7 GB file) |
| Dense trunk + other | 2.79 + 0.79 GiB (shard 1) |
| **Active bytes per token** — 8/256 experts × 48 layers | **1.29 GiB** |
| … of which the 22 CPU layers read | 606 MiB/token |
| … of which the 26 GPU layers read | 717 MiB/token |
| At the measured 16.5 t/s | **CPU side 10.5 GB/s**, HBM side 12.4 GB/s |

Host RAM on this box (4 populated channels of DDR4) sustains far more than 10.5 GB/s, and HBM2 is ~1 TB/s.
**Neither memory tier is the binding limit at 17 t/s.** The CPU share of routed experts is ≈ 1.66 B active
parameters per token ⇒ ≈ 3.3 GFLOP/token ⇒ ≈ **55 GFLOPS on 12 cores** at 16.5 t/s, which is at the
realistic AVX2 quantised-dot ceiling of a 1920X (no VNNI). That is the constant capping decode, and it
explains why `--n-cpu-moe 22` at 100 W and at 225 W gave the same 21.9–22.0 t/s in the earlier test.

*Consequence, in order of size:*
1. **Fewer CPU experts is the whole game.** The AD-IQ2_S file (2.56 bpw vs 3.06) puts expert bytes at
   ≈ 34.6 GiB, so ~29 GiB of VRAM holds most experts and the CPU share falls from 22 layers to roughly 5–7 —
   CPU flops to about a third. It is already downloading (`STATUS.md`); its `.ok` marker is the gate.
2. Prefill is *not* CPU-bound the same way: `ubatch-size` 512 → 2048 took pp2048 from 1119 to 2002 t/s
   (×1.79) on a 16 GB laptop GPU with the same model family, tg128 unchanged (Q1017). Cheap to test here at
   64K; prefill is what dominates agent wall-clock.
3. The Strata split is the same trade with finer granularity: expert LRU cache in VRAM + streamed remainder,
   plus the fork's `STRATA_Q36_SPLIT` (Q527–Q528). Worth it only after 1 (file size) is settled.

## Tooling — what already exists for *doing* the optimisation

| Tool | Use it for | Our use |
|---|---|---|
| `llama-fit-params` + `--fit` (in our build) | Auto placement + context from free memory; prints the exact `-ot`/`-ngl`/`-c` it chose | Cross-check the launcher's `--n-cpu-moe` estimate once, then freeze the value |
| `llama-bench` (in our build) | pp/tg at fixed shapes | Already wrapped by `bench_record.py` |
| `scripts/ornith-model.sh` budget estimator | Derives `--n-cpu-moe` from free VRAM at the requested context | Already wired; the estimate is the thing to validate |
| `allanschramm/local-model-autotuning` | The **method**: finite search over context × flags, TPS maximised under a +1 % PPL ceiling, Pareto frontier, watchdog + crash journal, SQLite evidence | Adopt the protocol into `bench_record.py` runs rather than adding a dependency (Q1025) |
| `shepherdscientific/llama-server-tuning` | One-server-at-a-time sweep scripts (ctx × batch × ubatch) | Pattern only; our `btnlk_*` harness already covers it |

## Lever 4 — structural, needs engine work

Both are ports into `strata-ornith-*`, not flags.

- **Tail-Replay.** 5–10 % tail replay from a zero recurrence instead of stored checkpoints; 9.1–14.3× TTFT at
  32K matched prefix, 92.8–99.9 % quality on three GDN hybrids including Qwen3.5-4B. Premise is *empirical
  gate attenuation*, not proven (referee's objection, Q1005). **Cheap local premise test, no port:** take the
  existing 64K arm, truncate the prompt to its last 5 % and replay from a fresh state; compare answer and
  token ids to the full-prefix run. If parity holds, port; if not, Tail-Replay is dead for Ornith.
- **int8 recurrent state cache** (SGLang design): one state per radix node, copy-on-write on hit, ~2× cached
  prefix at fixed memory. Smaller effect than Tail-Replay, far less risky, and it fits Strata's existing
  slot/profile machinery.

## Recommended order (does not disturb the current go-checklist)

| # | Action | Cost | Gate |
|---|---|---|---|
| 1 | Configure `-cms`/`-ctxcp`/`-cram`, `-lv 4`, `timings` capture in the launcher | minutes, no GPU | none |
| 2 | 64K agent-shaped A/B: checkpoints tuned vs default, 3 repeats, append + mid-history edit + HTTP-400 case | one GPU session | **blocked as of 2026-11-09 18:53Z**: `run/TRIPPED` is latched (`1794246827 diagnostic early stop: clock precursor`) and the clock root cause is open after both authorised diagnostics failed; "GPU free" in `STATUS.md` is not sufficient. Re-check the latch and the owner's root-cause note first |
| 3 | MTP n=2/n=3 with repeats at 4K and 64K | same session | G-EN-01 flag, B3/B4 |
| 4 | confirm `-ub 2048 -b 4096` (already in the launcher) at 64K — verify, do not re-derive | same session | B4 |
| 5 | AD-IQ2_S swap when `.ok` appears; re-derive CPU-expert share | next session | `.ok`, S5 disk |
| 6 | Tail-Replay premise test, then port decision | CPU + one GPU arm | T72 |
| 6b | fp16-KV build (`strata-ornith-perf`, already compiled) at 64K: VRAM returned and experts moved to the GPU | same session as 2 | G-EN-03, parity check |
| 7 | int8 state cache in q36 | engine work | T73 |

## What is retired by this loop

- **Draftless n-gram speculation** for a Qwen3.x hybrid MoE: −0.3 % to −19 %, and the modes barely fire
  (Q1015). Do not spend a run.
- **External draft model** for a 122B-A10B: −75 % on the closest published rig.
- **"vLLM/SGLang/llm-d will solve this"**: no gfx906 GGUF path, and vLLM's Qwen3.5 files do not even declare
  `SupportsMambaPrefixCaching`, so hybrid prefix caching falls back to an "experimental" mode.
- **`--checkpoint-every-n-tokens`**: deleted upstream (PR #22929); any guide recommending it is stale.
- **`--swa-full` / `--cache-reuse`**: both explicitly disabled on hybrid/recurrent models (Q1004, Q1010),
  matching our earlier Q119.

## Reopen conditions

- A `qwen35moe`-capable engine ships radix-level hybrid prefix caching (then re-read Tail-Replay's competitor
  and re-test).
- llama.cpp closes the open "hybrid checkpoint invalidation" work (Q1015) — re-verify the triggers above
  against the new build before trusting this document's failure table.
- An Ornith DFlash head is published and validated (current lead: TandemLLM, unverified, Q802).
