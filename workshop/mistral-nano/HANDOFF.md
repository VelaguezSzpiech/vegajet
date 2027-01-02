# Primary Pi profile, 2026-12-28

**For everyday use** read [Use Nano in Antigravity, Pi and other harnesses](SWARM.md). Run `nano-delegate --status` to check the loaded profile. One Q8 server handles both single prompts and ten parallel workers. The common CLI uses the local HTTP endpoint directly.

Run `nano-swarm` for Q8 or `nano-swarm-turbo` for row-scaled INT8 exchange to serve ten private 250,880-position K8V4 slots at 127.0.0.1:8137 and `./pi-swarm` for the coordinator. The current [production handoff](release/src/tools/m5n/HANDOFF.md) and [experiment log](release/src/tools/m5n/LEARNED.tsv) cover the released code, measurements and closed experiments. Session storage remains in `release/work/production`. Default MTP depth is confidence-gated up to two, with 32-row interleaved reads. Keep the workstation GPUQ and thermal rules in force.

## Current release, 2026-12-28

The production launchers at `a281a743` select `release/work/n32sparse` and `release/work/n32sparse-i8`, built from `9dc55695`. Keep the separate manifests and engine session directories. Both profiles use the original 65K draft map, 128-token draft window, gated K2 and 32-row prefill. The Pi adapter at `c5cefe5c` preserves confirmed empty assistant turns and labels capped output. Keep 175 W and 1140 MHz. Do not raise the prefill limit.

Across six 256-token repeats with ten active 250K sessions, Q8 reached **89.05 median / 87.61 slowest / 14.84 visible** tokens/s per chat. Turbo reached **93.30 / 92.25 / 16.84**. Q8 scored 638/640 at mean KL .000800194, Turbo 634/640 at .001746869. Both retrieved all 30 facts. The 100 and 130 targets remain unmet. Two consecutive follow-up waves fell short of .5 ms/step. The selective W4 screen missed its 1 ms bar.

The one-load live Pi test used the Q8 engine with a restored 249,984-token prefix in ten private slots. Turn 1 was 89.64 / 88.40 / 14.93. Pi omitted two reasoning-only assistant messages on the first follow-up attempt. The original controller failed. After repair a full ten-client Turn 2 retry on the same server reached 85.02 / 81.68 / 0.00. All ten replies were still thinking at token 256. Median cached read was 91.55 ms. All 30 facts were retrieved in the separate recall check. A 32,857-token uncached read interleaved with nine chats took 30.62 s prefill. Peak 28.351 GiB, 78/67 °C, no pauses or UE/DE. See the [production handoff](release/src/tools/m5n/HANDOFF.md) for reproduction and `release/work/goal130` for private evidence.

## Previous release at 60b8abcc, 2026-12-28

Code commit `60b8abcc652fc5c7455b4640245aedd48ed9beef` on `m5n/release`. That launcher used `release/work/n32bank`. Its Q8 readers share the in-place N32 weight layout across prefill and decode. The BF16 router keeps its precision. Use the matched host and code objects from this build together. `SHA256SUMS` covers the host and all 110 deployed code objects. The previous `regbank` build remains available separately.

**Keep the smaller FP16 exchange.** Four alternating pairs at ten active sessions and 256 output tokens improved on median, slowest and visible rates in every pair. The median gain was 2.12% and the slowest-chat gain was 2.65%. The new wide standalone exchange sends 6,144 payload bytes and one 32-bit release flag per row per peer. It retains FP16 operands, rank order, alternating banks, timeouts and the closing system fence. Fused expert down and latent transfers retain their existing formats.

### One-load full-model comparison

Values are **median / slowest / median visible** in tokens/s per chat, then the median of each statistic over repeats. Decode excludes the first prediction. Visible rate counts prose after `[/THINK]` over the entire decode interval, excluding EOS. All 64-token samples were still thinking. At 256 tokens the ten chats averaged 42.8 visible tokens and at least one had zero. The sustained target of 100 tokens/s per chat remains open.

| Active | Output tokens | Runs per version | Previous exchange | Promoted exchange |
|---:|---:|---:|---:|---:|
| 10 | 256 | 4 | 78.662 / 76.293 / 13.173 | **80.328 / 78.313 / 13.494** |
| 10 | 64 | 2 | 91.653 / 89.814 / 0.000 | **93.843 / 92.866 / 0.000** |
| 8 | 256 | 1 | 89.514 / 88.259 / 12.473 | **91.762 / 89.068 / 12.851** |
| 8 | 64 | 1 | 104.307 / 97.158 / 0.000 | **105.473 / 98.139 / 0.000** |

One 249,984-token fixture was copied into ten separate GPU slots with different questions, giving 250,006–250,008 prompt tokens. This measures a full engine with independent scans and divergent tails. It uses one source document. The Pi client, cold prefill and cached Turn 2 were outside this check. Earlier Pi results below belong to older builds.

* The 256-token order was ABBA BAAB with A as the previous exchange. The promoted aggregate was 783.134 decode tokens/s. Raw decoding matched 2,560/2,560 IDs across the two versions. Both gated versions reproduced 640/640 short tokens on ten lanes and 512/512 on eight. At 256 tokens each version matched raw on three of four ten-lane repeats. Each produced the same alternate sequence once, on worker 9 at zero-based positions 249–253 and 255. The two sets of four output traces were identical. Individual repetitions are not deterministic.
* Full-vocabulary teacher-forced traces matched the previous exchange byte for byte at M10, M20 and M30. Each achieved 638/640 top-one agreement and mean KL 0.000800194202 against the original reference. Both exchanges retrieved all three needles on each of ten copies. These checks cover this fixture only.
* GPUQ job `75ec231a04e94cff91299637d6d72db4` ran at 175 W and 1140 MHz. Peak GiB by rank was 28.351 / 28.316 / 27.796. Peak junction/HBM was 83/67, 79/64 and 81/69 °C. Zero pause time, zero UE/DE and zero queue release errors.

### Remaining verifier costs

Milliseconds per step in rank 0 / 1 / 2 order. The 12-step device profile charges overlapping stages to the last finishing kernel. Totals include measured gaps and rounding. Each column covers the target verifier alone. Drafting, scheduler time and client latency are outside these buckets.

| Stage | M20 | M30 |
|---|---:|---:|
| Dense | 6.774 / 6.725 / 6.885 | 9.019 / 8.892 / 9.126 |
| Routing + stage 1 | 1.404 / 1.381 / 1.388 | 1.703 / 1.668 / 1.703 |
| Expert up + stage 2 | 1.511 / 1.503 / 1.456 | 2.115 / 2.071 / 2.001 |
| Expert down + mix | 2.319 / 2.507 / 2.356 | 3.856 / 4.178 / 4.013 |
| Exchange + latent | 2.253 / 2.225 / 2.240 | 3.051 / 3.148 / 3.049 |
| Sparse index | 2.071 / 2.065 / 2.055 | 2.567 / 2.502 / 2.522 |
| Attention | 1.481 / 1.404 / 1.403 | 2.053 / 1.903 / 1.934 |
| GDP | 0.289 / 0.285 / 0.278 | 0.393 / 0.384 / 0.381 |
| Other | 0.107 / 0.110 / 0.108 | 0.157 / 0.156 / 0.161 |
| Profiled total | 18.209 / 18.206 / 18.170 | 24.914 / 24.900 / 24.891 |

The previous exchange plus latent stage took 2.762 / 2.734 / 2.773 ms at M20 and 4.245 / 4.532 / 4.644 ms at M30. Separate uninstrumented 32-step verifier timings fell from 19.23935 to 18.64167 ms at M20 and from 27.00723 to 25.62291 ms at M30. All fixed-width checks had zero token differences. Dense and expert down remain the largest individual buckets at M30.

### Closed experiments and evidence

* Paired K blocks, deeper register slabs, activation LDS staging, fused four-way reduction and two-workgroup variants failed to give a repeatable model-level win. The isolated bias-corrected four-bit dot improvement reversed in the full model. Keep the existing expert codebook.
* Earlier fused peer push lost on narrower batches. Owner-side rounded sums exceeded the capture error limit. Skipping the exchange changed 626/640 and 933/960 predictions at M20 and M30. Those bypass timings are diagnostic only.
* Forced depth two and depth three lost to gated drafting. W4 dense projections and expert pruning remain disabled. The speed and Q8 bandwidth conditions for testing W4 were not met.
* A previous Card 0 microbenchmark fault came from an S16 test using eight-part scratch. The corrected harness allocates sixteen parts and validates shape bindings. It passed 1,440 CPU bounds checks and 216/216 hardware cases. Never reuse the old harness.
* Evidence under `release/work/ten100.xSt4H2/` includes `finalcheck.log`, `finalcheck.jsonl`, `finalcheck.kl`, `tagA.tracehash`, `finalcheck.tracehash`, `finish/summary.txt` and `finish/paired-diff.txt`. The CPU audit, cache tests, kernel comparisons, bounds checks and repaired screen are in `wave4/audit/deploy.log`, `rcpu.log`, `checkbank.log`, `finish/rebuild.log`, `capcheck.log` and `axC.log`. Production excludes the benchmark driver and timestamp module.

# 2026-12-28 update for Pi swarms

The owner reopened Nano for eight 250K conversations with MTP, 100 tok/s each on prose, fast cold reads and exact returns, plus an exploratory ten-session test. Use [SWARM.md](SWARM.md), [TRIALS.md](TRIALS.md) and [SWARM-RESEARCH.md](SWARM-RESEARCH.md). The old release notes below apply to r7.

The earlier eight-lane service is `./nano swarm 30 --metrics`. Start the coordinator with `./pi-swarm`. The output directory is `release/work/wave`. Its separate 20-bit modules are shared with `release/work/long`. Never mix short and long kernel ABIs. The new build command from release/src is `M5N_LONG_SWARM=1 JOBS=2 bash tools/m5n/build_engine.sh NEW_OUTPUT_DIR`. Use a fresh directory. Run the existing gates, including the build-specific reservation check in the private audit copy, before deployment. The local frequency map can be reproduced with tools/m5n/draft_map.py on docs/kb/*.md, tools/m5n/*.py, ops/kernels/m5n/*.hip and the project LEARNINGS.md. The deployed map and hashes are preserved in release/work/wave.

Two 30-minute exceptions covered the initial 250K test and the save/restart verification. Keep the 300-second limit for other test jobs. The owner authorized new soft thresholds and a staged GPUQ installer. Do not edit clocks, weights or sealed proof files.

---

# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on 3x MI50: handoff (2026-12-22)

Closed 2026-12-22: the owner said to finish off. Left open: MTP is 1.27x, not 2x; the Iron Rule speed proof was not run (its sealed files were not changed).

Finished. Start it (holds all three cards; loading takes about 2.5 minutes):

    /srv/dev-bulk/builds/m5n/nano serve          # 30 minutes; "nano serve 240" for 4 hours, only when nobody else needs the cards
    /srv/dev-bulk/builds/m5n/nano chat           # in a second terminal, once the server says "ready"
    /srv/dev-bulk/builds/m5n/nano ask "question"

Ctrl-C in the first terminal stops the server and frees the cards. Other programs: http://127.0.0.1:8137/v1 (OpenAI style, no key, this computer only).

Owner's goals: raw decode 200+ tok/s, MTP about 2x raw on prose, prefill 1,000+ tok/s, correct output, gates, audit, live run.
Later decisions: 140-150 tok/s each with four chats is good enough; NO retraining of the MTP head; last step: prefill and prompt caching, then a clean finish.

## Measured on the real weights (greedy; every answer equals raw decode)
Decode: final live run of build r7 (15:57), release/work/live (r4's run before it: live/r4_logs). Prefill of new text: batch2/work/pre_real.log (build r2 with the switches that are now on by default; the live run of r7
gave 1,151 / 1,129 / 1,095 at 600 / 2,581 / 8,000). Cache: promptcache/work/chk_real.log (r4). Chat turns: 5-turn server run of r2. r7 repeated the cache and server tests on the small model only. "Each" is the mean over the chats active in a step, not the total divided by 4 or 8.
| Case | Result | Goal |
|---|---|---|
| One chat, raw, 14 prose prompts | 214.3 tok/s | 200: met |
| One chat, raw, 600 / 2,581 / 8,000 tokens of context | 213 / 192 / 186 tok/s | |
| One chat, MTP gated, the same 14 prompts | 272.3 tok/s mean (250-293), 1.27x raw | 2x: NOT met, see below |
| Four chats, raw / MTP, whole run | 513 / 548 tok/s total, 147 / 154 each | 140-150: met |
| Eight chats, raw, whole run | 721 tok/s total, 103 each | |
| Prefill, new text, 512 / 2,048 / 8,000 tokens | 1,147 / 1,133 / 1,092 tok/s | 1,000: met |
| Prefill, cached: 8,000 known tokens (+200 new) | 31 ms (236 ms), cold 7.3 s | |
| Next turn of a chat of 2,500-3,100 tokens | read in 63-87 ms, cold 2.3-2.9 s | |
MTP on the long prompts was 1.48x, but their text is repetitive: not a prose number.

## MTP: no tested configuration reached 2x (real weights)
- Step times about 4.7 / 5.7 / 6.5 / 7.3 ms for 1-4 rows, 0.34 ms per draft. The first guess is right 59% of the time; steps with 0/1/2/3 right guesses: 42 / 29 / 18 / 11%.
- One chain of 3 guesses (14 prose prompts, live/limit.txt): estimate 1.57x with a filter that always knew which guesses are right, 1.67x if guessing also cost nothing (95% ranges of the mean over the 14 texts: 1.53-1.61 and 1.62-1.72); 1.99 tokens per step if
  every extra row and guess were free.
- Trees of guesses (210 prose positions recorded by the Neon agent, live/tree_limit.txt): estimate up to 1.47x at measured times, 1.60x with free guesses, 1.64x if rows 5-8 were also cheaper.
- Best tree per position from the head's own probabilities (live/tree_opt.txt): 1.49x, 1.63x with free guesses; replayed step by step 1.43x and 1.58x (audit 18). Only 3 texts (1.32-1.59x each), too few for
  a general range. At a third of today's cost for extra rows and guesses: still 1.91x in the replay.
- Really run: Neon's tree decoding (up to 16 nodes, LEARNINGS.md) gave 122-148 tok/s, slower than raw.
- So (audit 18's wording): no tested realistic policy approaches 2x on these prose texts; it would likely need much cheaper speculation or better predictions. That is measured, not a proof that 2x is impossible.

## Checks
- Small model: 236 answers (11,986 ids), real weights: 49 answers (2,505 ids) equal raw decode alone without cache or drafts; cache checks 28/28, 28/28 (64 MB), 14/14 with 0 bytes different.
- Audits 10 to 17 (promptcache/work/audit10, audit11, release/work/audit12 to audit17): every P0 fixed; audit 17 on f2bb092, the final source: LOCAL USE PASS.
- The owner's commands on the real weights (serve, ask, chat of 3 turns, Ctrl-C): release/work/live/nano.txt.
- Project register gate (streaming kernels 48 registers, others 64; no spills): 36 of 36 files, no waivers left. Under a stricter "48 for all" rule three pass only as "others": attn_chunk 62, attn_down 63, moe_up 53.
- Iron Rule compiler gate: 132 of 132 kernels (release/work/irgate.py r7), run from a private copy of the tool with the compiler's register reservations recorded (irrec.py; irwaves.py shows they cost no
  concurrency) and the smallest local memory any launch declares (irdyn.json). No flat loads, no inline-assembly loads.
- Iron Rule speed proof: NOT possible for Nano. The prover has only a DeepSeek baseline and refuses every Nano proposal ("wrong baseline role"). A Nano baseline would change its sealed files: owner's decision.
- Neon agents' work in the build: prefill commits a46d2d5 and 846d7b9. Not in it, because slower: raw V3 (12 real layers, same prompt: 1.685 ms per
  token against 1.616 for r7, and its answer differs from token 15 on; live/r12_*.log) and MTP trees 125d6fd (122-148 tok/s against 272). Both V3 builds were measured, the first and the later fix 4de2bf4
  (1.685 and 1.686 ms, live/r12_v3.log and r12_v3fix.log). The unfinished 7b559a2 was never built.

## Limits
Greedy decoding only; answers come in one piece, no word-by-word streaming; 8,192 tokens per chat with the server; up to 4 chats with MTP.

## Where things are (in /srv/dev-bulk/builds/m5n)
- release/src, branch m5n/release: the final source. release/work/r7: the final build (r4: the one before). nano: the start script. release/work/live: the final run.
- Model: /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/ (55 GB, sha256 beside it). Tokenizer: engine/work/tekken.json.
- Small test model for the test scripts: /srv/ai/work/m5n-scratch/synth6b.gguf. Tests: promptcache/work/block3.sh r7 small|real, release/work/live/live.sh r7.
- History: COMMON.md; lessons: LEARNINGS.md.

## Rules
- GPU only through gpuq, test jobs under 300 s with one full-model load. The wave build pauses at 88 C junction / 71 C HBM and resumes at 78/64. Never prefill chunk 64 or more.
- New uncorrectable error, thermal stop or hang: stop and tell the owner.
