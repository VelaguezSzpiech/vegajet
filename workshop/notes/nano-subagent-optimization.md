# Mistral 5 Nano: subagent optimization session

Condensed from the Gemini chat "Branch • Nano Subagent Optimization" (PDF printed 2026-12-28, 24 pages).
Source: <<private-link>>

The chat is the user relaying progress from a coding agent to Gemini, which comments and writes `/goal` prompts.
Speeds are tok/s per chat at median / slowest unless stated. Projections are Gemini's estimates, not measurements.

## Where it ended

| Item | State |
|---|---|
| `nano-swarm` (Q8, lossless, 10 × 250K) | **Promoted: 89.05 / 87.61**, 638/640, KL 0.000800 |
| `nano-swarm-turbo` (INT8 exchange, opt-in) | **Promoted: 93.30 / 92.25**, 634/640, KL 0.001747 |
| Promoted commit | `3254e2a4` |
| 100 and 130 tok/s targets | Not met |
| Harness guide and `nano-delegate` | Built and tested on Q8 (`/srv/dev-bulk/builds/m5n/SWARM.md`) |
| `nano-fast` (1–4 sessions, up to 1M) | **In progress**, baseline measured, nothing installed |

## 1. Swarm speed work (10 × 250K)

### The 256-token benchmark
Early results used 64 tokens, which never left `<think>`. At 256 tokens the speed fell from 93.85 / 92.46 to 79.57 / 78.27 (13.29 visible). All later decisions use 256 tokens.

Cause (not thermals, clocks or the draft window):
- Draft acceptance fell from 1.96 to 1.52 tokens per round after token 64.
- Unique experts per layer rose from 40.7 to 77.4 as the ten chats diverged.

### Progress

| Step | Commit | Q8 med/min | Turbo med/min | Result |
|---|---|---|---|---|
| Smaller FP16 exchange | `60b8abcc` | 80.33 / 78.31 | – | Kept, teacher logits byte-exact |
| Step 0 baseline | `60b8abcc` | 79.89 / 78.08 | – | 1.61 tok/round |
| Gated K=2 (≥ 8 of 10 chats) | `0231f4a9` | 81.12 / 80.06 | – | Kept |
| INT8 exchange | `ff095c69` | – | 84.18 / 82.86 | Kept as Turbo |
| Exact stacked selector | `dd94e7e2` | 84.31 / 83.62 | 88.30 / 86.71 | Kept, −0.7 ms per step |
| Adaptive scheduler | – | 85.24 / 84.12 | 88.11 / 86.35 | Dropped (< 0.5 ms) |
| Score sharing + attention kernel | `9dc55695` | 89.43 / 87.77 | 93.10 / 92.25 | Kept, −1.3 / −1.9 ms (M20/M30) |
| English / prompt draft shortlists | – | 90.77 / 89.87 | 94.40 / 92.45 | Dropped (< 0.5 ms, +VRAM) |
| **Final, 6 repeats** | `3254e2a4` | **89.05 / 87.61** | **93.30 / 92.25** | Visible 14.84 / 16.84 |

Final live Pi check (Q8): turn 1 89.64 / 88.40 (14.93 visible, cached read 27.25 ms), turn 2 85.02 / 81.68 (0.00 visible, all still thinking; 91.55 ms). Recall 3/3 on all ten, 28.351 GiB/card, 78/67 °C, no pauses, no UE/DE. A 32K interleaved read took 30.6 s.

### Closed dead ends (do not retest)
- W4 dense: 309 shape/tile combinations, at most 0.23–0.57 ms against a 1.0 ms gate.
- Routing (12 µs), AcceptMoE (~0.36 ms), two-block dense mapping, expert-up variants (lost 14/14).
- Larger draft windows (256/512/1024) and other confidence gates.
- K=3 and full-width K=2.

### Why 130 tok/s was wrong
Gemini first said 130 was reachable, then withdrew it. The estimate rested on 64-token acceptance (1.8–2.4) and about 5 ms of savings from W4, AcceptMoE and routing that did not exist. HBM also reached 70 °C, 1 °C under the 71 °C pause guard. The ~98–105 numbers seen earlier were 8 sessions or 64-token bursts.

### Using it
- `nano-swarm` for deterministic coding and review; `nano-swarm-turbo` for everyday runs.
- Pass `reasoning_effort="low"` for file scans, edits and labelling. With `high`, keep `max_tokens` at 2,048–4,096 or more.
- Cold prefill is about 1,045 tok/s (~4.5 min for 250K). Shared prefixes and multi-turn sessions keep reads under 100 ms.

## 2. Drafter options

The built-in MTP head costs about 1 ms of each step and is near its limit for 10-chat prose (~63 % first-draft hit rate). Untested idea: 0 ms repeated-text drafting on real editing and tool loops.

Open drafters Gemini named (published figures, not verified here):

| Drafter | Size | Note |
|---|---|---|
| `andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap` | 209 MiB | Drop-in for `mtp_layers.0`, K up to 7 |
| `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` | 560M, 1.12 GB | Up to 15 tokens per pass, ~11 MiB KV per chat |
| `tlwu/…-UBTree` | 560M | 15-node draft tree |
| `TensorFold/…-DFlash2` | 921M | Chain or tree |
| `nxtlvltech/…-B-Line-DBlaze-V2` | 709M | Also GGUF |

For 10 sessions, wide drafts make verification too expensive, so MTP stays. External drafters are candidates for 1–4 sessions.

## 3. Documentation for all harnesses
- `nano-swarm` starts one optimized Q8 server; 1–10 workers share it. `nano-delegate` sends one prompt or a batch.
- Skill: `$HOME/.agents/skills/nano-swarm/SKILL.md`. Covers Antigravity (`agy`, `agy1`), Pi (`pi-swarm`, `pi-nano`, `nano_swarm`), Codex, Claude Code, Gemini and other local shells.
- The launcher holds the GPUs for at most 30 minutes, load included.
- Verified: ten simultaneous lanes, session recall, profile checks, clipped replies keep the last good session.

To use it, run this in a terminal and wait for `10 chat(s) at once`:

```bash
nano-swarm
```

## 4. `nano-fast`: the 1–4 session lane

### Requirements (as they grew over the chat)
1. Leave `nano-swarm` and Turbo untouched, byte for byte; separate branch and build directory.
2. Optimize one session first, then two, then four.
3. At least 250K context per session; full 1M for one and two sessions.
4. No speed loss with length or time (≤ 5 % from 8K to 1M).
5. Aim for about 200 tok/s per chat at four sessions.
6. Pi subagent and all-harness support for 1, 2 and 4 agents.

### Targets (estimates)

| Sessions | Hard prose | Code / math | Edits / tools |
|---|---|---|---|
| 1 | 220–280+ | 300–380+ | 400–500+ |
| 2 | 190–240 | 240–300 | 300–400+ |
| 4 | 160–185+ | 190–220+ | 240–320+ |

### Final `/goal` plan
- **Phase 0:** protection checksums, 2M-token paged K8V4 pool, 1M address audit, step-time breakdown for M = 1–24.
- **Phases 1–3 (C = 1, 2, 4):** 1M index speedup, low-M verify kernels, drafter comparison (MTP, EAGLE3, DFlash2), 0 ms suffix drafting.
- **Phase 4:** launchers, `nano-delegate` and Pi tool support, skills and guides.
- **Rails:** 175 W, 1140 MHz, ≤ 30.2 GiB/card. Quality: Q8 ≥ 634/640 and KL < 0.005; Turbo ≥ 630/640 and KL ≤ 0.005. Judge on real 256-token outputs.

The `/goal` blocks in the PDF are cut off at the right margin. The order the agent actually ran is `/srv/ai/nano-fast-goal.md`.

### Latest progress (agent: `gpt-6.3-astra`, worktree `m5n/fast` at `af2b8811`)

**Built and checked**
- 1M fixture (1,047,552 tokens, 0.321 % repetition) and all five checkpoints on disk. Cold read 20 min 57 s, including 3 min 41 s cooling.
- Peak 26.51 GiB/card, 84 °C junction / 71 °C HBM, no memory errors.
- Full-history suffix index: 19.6 ms to build (was 1.11 s), slowest of 1,024 misses 6.13 µs.
- Protected swarm files still match their hashes.
- Fixed before or during testing: shared-prefix cache miss, cross-chat key selection, missing EAGLE normalization, request blocked after 64 refusals, exact-index control, one compiler check.

**Measured**

| Measure | Result |
|---|---|
| One-row verify, 8K → 1M | 5.92 → 9.02 ms (+52.43 %; limit 5 %), ~2.9 ms of it indexing |
| Four rows | 10.00 ms at 8K, +30.78 % at 1M |
| One chat at 8K | 214 prose / 201 code / 215 edits tok/s, **all reasoning tokens** |
| Q8 top-1 | 639/640, mean KL 0.001306 |
| Raw vs drafted | 9 differences, all swaps of the top two tokens |

**Recall on the hard fixture**
- 2,048 blocks (current) missed facts at 250K and 1M; 4,096 and 8,192 each missed one at 250K.
- Exact selection, or 16,384 blocks with layer reuse, recovered all 3 facts in every 250K and 1M copy.

**Open**
- New selector matched the CPU reference on 286,720 captured selections; it still needs the compiler gates and a card test.
- Drafter comparison: MTP (9 traces) and the first 3 EAGLE3 traces evaluated on CPU; results not reported, DFlash2 pending.
- Visible-answer workload: prose and edits work; the coding task stopped at 46 tokens and needs a longer one.
- If 16,384 blocks cannot stay near +0.30 ms, Gemini suggests per-channel min/max block envelopes.
- The cards were held by another session when the log ends.
