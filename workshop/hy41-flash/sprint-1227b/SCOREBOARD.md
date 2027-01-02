# Session D — installed bab54646: smoke PASS

**17:18:39 UTC:** Coordinator installed `bab54646`. Job `d231d90c46a449549dad5bdbc618f642` used `card.sh live` with `/srv/dev/opt/vegajet-hy41/current/serve.sh`, uncensored, context 1,048,576. Installed `cert.py` passed all 23 checks: 10/10 short word-for-word vs `unbound/work/cards/i8ref.log`, 10/10 chat, 8K 6/6 facts plus both continuation checks with identical drafted/raw text. Peak 30,852 MiB/card, 69°C memory, 79°C junction, no new memory errors. Clean exit and release at 17:18:36 UTC. Post-release preflight passed on poll 2, queue empty. No rollback. Evidence: `spd/work/cards/installed-bab54646-smoke.{log,out}`, `spd/work/installed-smoke.log`.

## Earlier sprint results (before installation)

A = immutable 8c872fe2, uncensored, context allocation 32768, TP3. B = candidate under test at the time. The coordinator installed M3 after certification. Logs in `spd/work/cards/<name>.log`; manifests, JUnit XML and JSON phase durations in `spd/work/`. All GPU work via `card.sh` under gpuq. Screens: 180 s lease, no speed conclusions from `-m` jobs. Certification only: `card.sh live`, authorized by coordinator, deadline 17:45 UTC. Timestamped results: `LEDGER.tsv`.

## Exactness screens

| Build | short | 8K notes → story | Comparison |
|---|---|---|---|
| A | A-short-01: 10/10 against i8ref | A-needle8-01: 6/6 | 7702 input → 746 outputs; 7845 → 400 drafts, then 400 raw |
| B-query-01 e82c1e99 | unmeasured | 6/6 | 1546/1546 token IDs, 3/3 best-logit hashes equal A |
| A-direct-01 c4e4bdb3 | unmeasured | 6/6 | 1546/1546 IDs, 3/3 hashes equal A |
| C-pair-01 f0de45c8 | unmeasured | 6/6 | 1546/1546 IDs, 3/3 hashes equal A |
| B-both-01 304b04fb (query + RMP + far-one) | unmeasured | 6/6 | 1546/1546 IDs, 3/3 hashes equal A |
| M2-exact ae8843a5 (query + direct4 + paired reader) | unmeasured | 6/6 | 1546/1546 IDs, 3/3 hashes equal A |
| M3-exact bab54646 (M2 + B-both) | 10/10 uncensored, 10/10 stock | 6/6 | 1546/1546 IDs, 3/3 hashes equal A; 198/198 module gates |
| C-scales-01 ad99241e (kernel only) | unmeasured | 6/6 | 1546/1546 IDs, 3/3 hashes equal A |

A-needle8-01: 0 kept first read, 7700 kept on continuation, 7844 kept on raw repeat. Drafts accepted/offered 462/561 and 182/245 (includes rejection). This is not a cache-off first-vs-first comparison. Short references `unbound/work/cards/i8ref.log`. The independent hardware log says `HW no samples`; active per-card temperature guards, real-time memory/RAS/host checks and max VRAM in the job logs are independent of that historical file.

## Matched uninstrumented A/B/A

Only `-p` runs. Same client and workload. Raw = median 399 one-row verify passes on the final story; M4 = median four-row pass on first answer. Times from the server with no stamps, not a sum over cards. End-to-end generation rates exclude prompt time and include different draft acceptance depending on the prompt.

| Proof, names | Raw ms A/B/A | M4 ms A/B/A | B generation tok/s (first/second/raw) | Result |
|---|---|---|---|---|
| hy41_far_query Q-A1/Q-B1/Q-A2 | 10.223/9.752/10.225 | 20.403/18.637/20.413 | 154.1/123.8/101.7 | 0.472 ms raw and 1.771 ms M4 saved vs mean controls; 6/6 and all IDs/hashes exact |
| hy41-direct4 S-A1/S-B2/S-A2 | 10.222/9.927/10.231 | 20.417/19.047/20.432 | 151.1/121.5/99.8 | 0.2995 ms raw and 1.3775 ms M4 saved vs mean controls; 6/6 and all IDs/hashes exact |
| M2 integrated I-A1/I-B1/I-A2 | 10.216/9.458/10.220 | 20.407/17.284/20.412 | 163.4/128.8/104.6 | 0.760 ms raw, 3.1255 ms M4 saved; all IDs/hashes and 6/6 exact |
| T: query-only / B-both / query-only | 9.760/8.839/9.751 | 18.646/17.705/18.622 | 160.6/130.1/111.7 | 0.9165 ms raw and 0.929 ms M4 saved vs query-only; 6/6 and all IDs/hashes exact |

M2 read 18.9645/16.4489/18.8782 s; whole prompt 19.43/16.92/19.39 s. M2 actual-object CPU audit passed 73 cases, 1,872,846 launches and 8,148,879 generic args, zero outside. T is a separate screen, not an A vs M3 estimate. M3 = M2 + RMP and far-one. G deferred: after the M3 checks, seven additional full 180s leases plus admission/cooldown and integration would overrun the 15:30Z start limit.

S-B1 discarded at shutdown: missing child VmSwap. The harness now requires pidfd-confirmed exit if that field vanishes, otherwise it still stops. S-B2 is a new complete guarded run. S-A2 card and pytest passed; an edit to the outer reporting script while active required manually recording its result from the passing log. No failed run contributes to any pair.

**Paired reader** `hy41-reader-pair` P-A1/P-B1/P-A2: 7702 input tokens, uninstrumented reading 18.8851 / 16.7630 / 19.0322 s, total prompt 19.52 / 17.41 / 19.77 s. Reading saved 2.196 s (11.6%) vs mean controls. 6/6 and all IDs/hashes exact. Do not sum isolated gains. Merged 8K device result above.

## Synthetic suffixes (not recall)

`A-deep`, `M2-deep` and `M3-deep` passed at 65,536 / 200,000 / 262,144 / 980,144 / 1,048,064, Q5 with 1,048,576 allocated. All five outputs (16 tokens each) and best-logit hashes equal. History preceding the 512–639 row suffix was not read. A/M2/M3 peaks: 30,846/30,852/30,852 MiB per card (floored), 60/59/61°C memory, 69/70/71°C junction.

## Live certification

M3 `bab54646`, job `24173dadeb8549fd9d401ea7436ea448` via `card.sh live`, context 1,048,576, uncensored. 15:08:52–15:11:21 UTC. Short 10/10 exact, chat 10/10, 8K 6/6 and same raw/draft continuation. Peak 30,852 MiB/card, 70°C memory and 78°C junction, 563 samples, no new memory errors. Server and card.sh exited 0, `CERT_DRAINED`; no guard trip.

**Interruption and resumption:** the immediate post-release preflight returned 4 without a retained detail. Trap restored `prod/live` inode 2065:2523884 and manifest SHA; installed A hashes verified. Coordinator authorized continuation after a clean independent check. At 15:13:19 UTC the same candidate was staged again for stock and deep only. The runner now logs `gpuq explain` JSON to `spd/work/preflights.jsonl` and polls up to 180 seconds after release; no retries of workloads or failed checks. See `spd/work/certification.log`, `spd/work/cert-resume.log`, `spd/work/cards/cert-bab54646-*`. No installation or promotion.

**Stock** `ac452aa2bede4c9b954ace12b8533c1b`: short 10/10 exact vs frozen stock IDs, 8K 6/6 and identical raw/draft continuation. Server exit 0, no new memory errors, peak 68°C memory / 77°C junction. First post-release poll: `card 1 VRAM not drained (requires under 512 MiB)`. Preflight passed 3.3 seconds later, with another clean check before the deep job `9508a2ec8b0b48aab551186381cef0bc` started at 15:15:13 UTC.

**64K:** 62,565 real input tokens, 0 kept, 236.33 s prompt, 6/6; continuation 104.7 drafted / 98.4 raw tok/s, same text. These are certification observations, not paired speed claims.

**200K:** 196,012 real input tokens, 0 kept, 836.23 s prompt, 6/6; continuation 105.1 drafted / 103.7 raw tok/s, same text. TTFT from server request arrival (includes tokenization, not just prompt processing): miss / ring snapshot / live = 236,803 / 1,196 / 385 ms at 64K and 837,777 / 1,858 / 1,090 ms at 200K. The snapshot turn appends a different prompt and the live turn repeats it, so not an isolated cache speed comparison. No opt-in RAM or disk checkpoint used.

**1M:** 980,144 tokens, 0 kept, 4,343.13 s prompt (225.7 tok/s), 6/6. Generation 111.5 tok/s first answer, 96.3 drafted / 96.1 raw for the same continuation. All 1,835 generated IDs (1,035 + 400 + 400) matched the archived live14 outputs at this length. Server TTFT miss / snapshot / live: 4,348,990 / 6,195 / 6,497 ms, including request processing. Deep job exited 0 with 20,551 watchdog samples, no new memory errors, peak 30,852 MiB/card and 70°C memory / 77°C junction. Post-release preflight passed at the first poll.

**Final state 16:47:55 UTC:** all requested cert.py checks passed. Candidate `bab54646` moved back to `/srv/dev-bulk/builds/hy41/s1227b/spd/live-candidate`, manifest `spd/work/M3-candidate.json`. Original measuring directory restored, same inode and manifest SHA. Installed A hashes and candidate file hashes verified; queue empty. No installation or promotion.

**Historical comparison is not an exactness pass at every length.** At 1,048,576 allocation the first 8K answer matched archived `cert-live13.log.gz` (790 IDs) but not `cert-live14.log.gz` (745 IDs, first difference offset 371). The 64K answer differed from live14 at offset 80, its continuation at 101. At 200K these offsets were 74 and 383. Live14 ran 980K before 8K and 64K; the current 64K started on a fresh process. Identical archived prompt IDs are not established. Matched 32K-allocation device tests remain exact. Investigate with matched Q5 history before any promotion.

## Follow-up at 1,048,576 allocation (16:57 UTC)

**Matched A/B: incomplete.** Fresh installed A `37562121b73e4a15a463457409dcb7b7` passed 8K → 64K, 6/6 twice, exact raw/drafted continuations. Captured six HTTP bodies. After release, candidate job `23955d21e6634635a8143bc50a0d2694` was refused by the startup watchdog (`cooldown or drain needed`) before launching the engine. No new memory errors or GPU fault. Stopped, restored original inode + manifest SHA, queue empty. No matched B input IDs available.

**Fresh A vs previously certified M3 output IDs: EXACT** (different session histories). 8K first/draft/raw lengths 790/400/400; 64K 937/400/400. No differing offset in any of 3,327 IDs. Input counts match, but the prior M3 request bodies were not captured; identical tokenized inputs cannot be proven. `spd/work/match-A1-oldM3.json` records per-answer digests. No 200K pair.

## Coverage still outstanding

M1 (A-direct4 + B-query + optional prefix) at 42cdac42: 196/196 gate and Q8/Q5 CPU launch replay, no address errors. M2 adds C-pair, ae8843a5, 197/197 module gate, five deep CPU launch shapes pass. A closed the odd-address audit 14:48:26 UTC: slide 127, 60 cases, 1,553,715 launches, 288,576 typed sparse spans, 16,128 matching sender/receiver lists. Non-pointer tag values caused the earlier heuristic warning. Prefix C++ and HTTP stand-in passed. Opt-in RAM/disk TTFT and real OMP inference at requested 0.6 (server ignores temperature): **unmeasured**. No valid baseline state import: old prefill state10/13/14 contains forced-decoding test outputs, not the current packed TP3 serving state. No saved state was altered.

## 200K follow-up — EXACT (17:14:28 UTC)

Fresh installed A `8c872fe2`, job `86dc55900ddc45df94d426ef8fee15d2`, versus certified M3 `bab54646` from `cert-bab54646-deep.log`. Uncensored, context 1,048,576, `cert.py needle 200000`. **1,728/1,728 generated IDs identical.**

| Answer | Input count A/M3 | Output count A/M3 | First differing offset | Best-logit count/hash |
|---|---:|---:|---|---|
| First | 196012/196012 | 928/928 | None | Equal |
| Drafted | 196153/196153 | 400/400 | None | Equal |
| Raw | 196153/196153 | 400/400 | None | Equal |

Both passed 6/6 recall. A ran fresh; M3 had previously run 64K. Archived M3 input ID sequences were not retained, so only input lengths are verified. Evidence: `spd/work/cards/cert-match-A200.log`, `spd/work/match-A200-certified-M3.json`, `spd/work/compare200.py`. A exited 0 at 17:14:25 UTC; peak 30,846 MiB per card, 69°C memory, 77°C junction, no new memory errors. Post-release preflight passed on poll 2, queue empty. No installation.
