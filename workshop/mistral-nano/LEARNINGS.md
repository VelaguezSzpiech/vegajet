# What past sessions measured, and what it means for Mistral 5 Nano (2026-12-22)
Sources (read-only): /srv/dev-bulk/vj-ds41-swarm/{PROVEN_MOVES_AND_DEAD_ENDS.md,BEST_DS41_ENV.sh}, math_engine/docs/BENCHMARKS.md,
math_engine/catalogs/NEGATIVE_EVIDENCE_DB.json, math_engine_workers/w3_iron_rule_learning/work/catalogs/SILICON_LEDGER.jsonl,
skill vegajet-bar0-tp3. DS41 numbers are measured on DeepSeek, not on Nano. Nano effects are UNMEASURED until the last column says so.

## Reality check
DS41 standard raw decode is 66 tok/s (15.2 ms). Nearly all its later "obvious" fusions were flat or slower live.
Predictions were repeatedly 2x too good. Prove, then run the one-card alternating microbench BEFORE more work.

## Wins to carry over
| Past win (measured) | Nano engine at b532612 | Action |
|---|---|---|
| VRAM kernargs, uncached: -0.82 ms raw | kernargs in host memory | do (coordinator, m5n/wins) |
| Prebaked/overlapped packets, no host work per token | records every packet between tokens | do: record token t+1 while t runs (coordinator) |
| Inbox and flags must be uncached (COHERENT) VRAM | default cached pool: likely stale across REAL cards; one-card tests cannot see it | FIX before any 3-card run (coordinator) |
| 1-WG reductions are slow: argmax 7.8x from 64 WGs + final | argmax is 1 WG, ~139 us | do (coordinator) |
| Fused/fast residual pre+post kernels, batched loads | write_mix 1 WG, 256 threads, loads one at a time, ~27 us x ~68 per token | do: 1024-thread, all loads first, one barrier (coordinator) |
| Weight-streaming GEMV: loads batched before the first wait, <=40 VGPR, 4+ waves/CU | router gate fmv: 512 WGs, scalar loads, 32-42 us x 28 | do (coordinator) |
| Quantize an activation once, in the PRECEDING kernel | act is its own launch; GEMV re-quantizes x per WG | fold act+quant into up GEMV output / pre-quantized x (open) |
| GEMV output pushed straight into BAR0 AR: 9.8 vs 38 us | separate all-reduce after GEMV | open, biggest structural one left; keep <=40 tiles |
| uint4 (16 B) BAR0 writes, <=40 tiles | 4 B stores, 15 tiles | do uint4 (open) |
| Q2 experts -31% ms | - | NO: failed quality (KL 0.228). Owner wants no intelligence loss |

Status 01:10: every "coordinator" row above is DONE on m5n/wins 5ac2cd5: 3.43 -> 2.69 ms/token (-21%), one card, 6-block synthetic.

## Dead ends, do not repeat
- Persistent / whole-layer / mega kernels: +52%, +0.7%, +9.1%, +1.9% ms on four live attempts. Launch count alone buys nothing.
- >40 BAR0 tiles (+10 ms live although it won in one-card loopback); cross-WG spin waits beyond 60 co-resident WGs.
- VRAM AQL packet ring (flat/slower); fence scope NONE; removing barriers without removing work.
- Fewer than ~240 waves on streaming GEMVs (-10..-24%); >16.1 KB LDS at 5-6 rows; re-quantizing inside every GEMV WG.
- Skipping experts inside a fixed grid (+8.5%): so dead-neuron skipping is not a speed plan either.
- Neon's three DS41 kernels of 22 Dec: 15-44% slower, one wrong although the CPU oracle passed.
- gfx906 drains all loads before s_barrier: a prefetch across a barrier gains nothing.

## Ownership (avoid double work)
Coordinator branch m5n/wins: rows marked "coordinator", files vj_m5n_glue.hip, m5n_hsa.hpp, engine recording.
Neon branch m5n/neon-raw: GEMV+AR overlap, GDP and expert kernels, anything ranked higher by its own math. Merge m5n/wins when it appears.

## Measured on 40 real blocks, 2026-12-22 (wins/work/suite40.log, build v16)
- WIN merged launches per stage: 143 -> 176 tok/s. WIN experts' W2 in 1 column chunk instead of 4 or 2: 176.7 / 178.7 / 183.1 tok/s.
- LOSS quantizing the normed reads once in write_mix: exchange+mix launch 15.35 -> 18.78 us, GEMV time unchanged (183.2 without, 178.7 with).
- NEUTRAL exchanges beside expert work (178.7 with, 179.3 without). NEUTRAL workgroup sizes rg 2..14.
- Parity against the CPU emulation (270 taps, worst token of each, limit 0.998): below the limit 70 (unmerged control), 88 (v9), 78 (v16), all from
  flipped expert picks at router near-ties (69 / 82 / 75 of 7000). Median final cosine 0.9998 in all; worst final 0.9980 / 0.9971 / 0.9973.
  So the limit as written fails for the control too: judge a build by its distance to the control, plus the generated text.
- In merged kernels, code paths for M > 1 set the register count: one-token templates freed a wave slot (stage2 63 -> 45 VGPR).

## Draft head, 2026-12-22 (03:15)
- DEAD END: low-rank first pass for the draft LM head. The head's spectrum is flat (rank 1024 keeps 48% of the variance). Exact top-1 token inside the
  low-rank top 1024: 0.80 at rank 256-1024, 0.85 at 1536, 0.88 at 2048 (40 real hidden rows, wins/work/rec.cpp). Too lossy at any rank that saves time.
- Confidence gate (DraftGate): GPU draft-test 8/8 PASS on 6 blocks, but there it only used depth 1 and never dropped a draft. Dropped drafts were exercised
  on the real weights (203 of them over 9 prompts, same text as raw).
- NO GAIN: splitting the expert down product of multi-row steps into 2 or 4 pieces (v31, 6 blocks, 164.8 / 164.6 / 165.8 ms per 120 four-row steps). Its launch is
  not limited by the dependent loads of one lane.
- ALREADY DONE: kernel code sits in card memory with the ROCr loader (checked with hsa_amd_pointer_info on all three cards).
- MTP tree drafts (up to 16 nodes, neonmtp tree_dev1.log): 122-148 tok/s against 209 raw. Every extra verify row costs more than it returns.
- MTP ceiling with this head at measured verify costs: x1.57 mean with perfect foresight and free drafts (wins/work/mtpceil.py).

## Several chats in one step, and what made it fast (2026-12-22)
- Products, router, experts, exchange and norms already work per row; only the caches, the recurrent rings and the attention chunk need a (chat, position) table.
- An extra row costs its own expert reads (about 312 MB per card) plus everything that runs rows one after the other. Profile by row count: the time from
  4 to 5 rows jumped 2.1 ms because three kernels fell back to serial forms above 4 rows. Fixing two of them (up-wide8, router-split) gave MTP with four chats +6 %.
- Kept: up-wide (1024-thread groups, 2 matrix rows per wave), router-quick (no chain of lane shuffles), up-wide8, router-split, router-quick1, up-wide1.
- Tried and dropped, with numbers in COMMON.md: down-split (slower), push (no gain), other rows-per-wave shapes (slower), exact 5/7-row products (0.5 %),
  a provable screen for the output head (offline: two steps in three would need the full product as well).
- A poll on a peer's tag was optimised away by the compiler; the CPU emulator cannot see that. tests/m5n_fast_emu/poll_check.py checks the machine code.
- Load once, measure many settings (--variants): a load of 55 GB takes about 2.5 minutes, a run 10 seconds.
- Junction temperature needs its own guard: another job reached 90 C junction while the memory was at 67 C.

## Prompt cache and prefill order (2026-12-22)
- Exact reuse needs one fixed chunk grid: checkpoints and pages only at multiples of 32, everything behind them recomputed on the same grid. Then the state is byte-identical.
- The recurrent state is small (11 MB per card with the last convolution rows), so many checkpoints fit; the attention rows are append-only and can be shared by pages.
- Answers are not cached from decode (its sums may differ in the last bits); the server reads them again while it is idle.
- NO GAIN: launching independent prefill stages without a barrier between them, although the launch times add up to the whole chunk. One queue, and the products seem to fill the units.
- A cool-down between prompts (up to 60 s) is fine for tests but not for a server; the heat guard between steps stays on.
