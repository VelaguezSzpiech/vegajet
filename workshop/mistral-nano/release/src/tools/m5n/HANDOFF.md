# Nano swarm on three MI50 cards

**[Start here for one worker or ten in Antigravity, Pi and other harnesses](SWARM.md).** Check `nano-delegate --status` from PATH on workstation. Start `nano-swarm` once for a managed 30-minute GPUQ allocation. Use `nano-delegate` or `nano-delegate --batch` from any local shell. Pi also has `pi-swarm` for a coordinator and `pi-nano --long` for an individual chat. The endpoint is `http://127.0.0.1:8137/v1`. The launcher selects 175 W per card. GPUQ enforces the 1140 MHz memory clock. Leave the workstation thermal policy and all guards in place.

## Local delegation and discovery, 2026-12-28

The [operating guide](SWARM.md) is also installed at the build root. `nano-delegate` points to `nano_delegate.py` in this directory. The launchers publish `q8` or `turbo` with the slot count and independence flag on `/v1/models`. The client checks that metadata and requests the same profile on every completion. The optional profile check is backward compatible with existing Pi requests. The direct client's named transcripts are separate from Pi. No engine binary, code object, weights or GPUQ limits changed.

The workstation skill is `nano-swarm`. The shared rules and skill links cover the two isolated Antigravity profiles. Each profile links only the long worker's model and settings files and keeps its own history. Both fresh AGY CLIs displayed `/nano-swarm`. The installed Pi coordinator reported `nano_swarm` as active.

The installed Q8 launcher ran all eight guide examples against a disposable checkout, including ten simultaneous visible completions and the named follow-up. Both AGY home environments also ran a single direct worker and a single Pi worker. The Pi extension returned the correct distinct labels in two lanes with reversed follow-up order. An intentional one-token cap produced no visible text and left the last successful direct-client turn intact. The launch recorded 33 completed visible requests and that one deliberate cutoff. The cards drained with zero release errors. This was a functional check with small prompts. The release speed results below remain the long-context measurements.

Run `python3 -B tests/test_m5n_delegate.py`, `python3 -B tests/test_m5n_nano.py` and `node --test tests/test_m5n_pi.mjs` from the release checkout. Offline client and live guide evidence is in `release/work/goal130/checks/delegate` and `release/work/goal130/checks/usage` under the build root. The current Turbo metadata and launcher were checked offline. This guide test used one Q8 load.

## Current ten-slot release, 2026-12-28

Use `nano-swarm` for Q8 with FP16 exchange. Use `nano-swarm-turbo` for the same Q8 weights and row-scaled INT8 exchange. Both commands are on PATH and serve port 8137, one profile at a time. Both keep the BF16 router, the 65,536-entry general draft map, depth at most two and complete target vocabulary. Turbo changes predictions, so its session files stay separate. Neither launcher loads the benchmark fixture.

The kernel and scheduler changes end at `9dc55695`. Commit `cd35f3bf` records exact visible IDs, pipe timing and lane counters. Commit `a281a743` selects the two builds, checks the manifests and keeps the Q8 path as the default. The baseline was `60b8abcc` with handoff `0c34362f`, including the smaller FP16 transfers. The original `n32bank` files are intact.

### Ten independent 250K sessions, 256 output tokens each

**The 100 and 130 tokens/s goals remain unmet.** Each row reports the median of the per-run median, slowest and visible rates. The worst individual chat across all six retained runs was 87.07 for Q8 and 91.52 for Turbo. The first prediction belongs to prefill. The numerator for decode is 255. Visible rate uses the number of generated body IDs after reasoning and before EOS, divided by the full decode time. At least one chat in each run produced no visible prose within the budget.

| Engine configuration | Repeats | Median | Slowest | Visible | Tokens/round | Top-1 / 640 | Mean KL | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original promoted FP16 | 4 | 80.33 | 78.31 | 13.49 | — | 638 | .000800194 | 30/30 |
| Q8, Wave 7 | 2 | 89.43 | 87.77 | 14.91 | 1.545 | 638 | .000800194 | 30/30 |
| Turbo, Wave 7 | 2 | 93.10 | 92.25 | 16.81 | 1.547 | 634 | .001746869 | 30/30 |
| **Q8, Waves 7–9** | **6** | **89.05** | **87.61** | **14.84** | **1.536** | **638** | **.000800194** | **30/30** |
| **Turbo, Waves 7–9** | **6** | **93.30** | **92.25** | **16.84** | **1.545** | **634** | **.001746869** | **30/30** |

The six runs include Wave 7 and the unchanged control arms of Waves 8 and 9. Each format reproduced its own token stream on all six runs. All 15,360 Q8 IDs matched the original raw answers. Turbo matched 550 of 2,560 Q8 IDs in one such run. A different early token changes the rest of a greedy answer. Unselected policies also showed Turbo tail differences on crossing the nine-row threshold. Full-model teacher forcing compares all 262,144 logits at 640 fixed positions against the original reference. Widths one, two and three reproduced the respective saved logits byte for byte. Retrieval uses a separate 844-token cap and requires every one of three facts in each of ten visible answers.

The fixed 249,984-position checkpoint came from one source document. Ten GPU slots have independent recurrent state and attention storage, different questions and 250,006–250,008 tokens before generation. This does not measure ten unrelated documents or fresh 250K prompt ingestion. Use the live Pi results separately for cached turns.

### Why the 64-token number fell

Wave 0 ran the original code with a separate tracing replay. The first token was counted with prefill. Rounds crossing position 64 were apportioned by token count. The later segment took slightly less time per round, but committed far fewer draft tokens. Replaying only the early thinking period overstates sustained throughput.

| Output positions | ms/round | Draft ms | Emitted / lane-round | Accepted drafts / lane-round | Verify rows | Distinct experts/layer | SCLK MHz by rank | Peak HBM °C by rank |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 1–64 | 20.931 | 1.474 | 1.988 | .997 | 20.442 | 40.74 | 1662 / 1693 / 1687 | 65 / 61 / 66 |
| 65–256 | 19.978 | 1.422 | 1.535 | .532 | 16.817 | 77.44 | 1661 / 1691 / 1672 | 66 / 64 / 68 |

The 128, 256 and 512 draft windows and .70, .80 and .90 thresholds left all 35,840 target IDs unchanged. Larger windows failed to recover the loss. Two ordinary default runs averaged 79.89 / 78.08 / 13.41. The .90 threshold at 128 reached 80.48 / 78.91 / 13.41 once. Keep the 128-token draft window and the second-batch rule below.

### Scheduler and verifier

Wave 7 256-token rates are median / slowest / visible in tokens/s per chat. K2 without the batch gate still selects a variable number of verified rows. Each 250K entry uses two repetitions. The smaller-context K2 without the batch gate used one. At 250K Q8 K1 led the slowest metric by 0.29, while gated K2 led the median and performed well at both shorter contexts. Both profiles use gated K2.

| Context and format | K1 | K2 without batch gate | Gated K2 |
|---|---|---|---|
| 8K Q8 | 84.00 / 83.33 / 0 | 84.61 / 82.69 / 0 | 86.12 / 84.96 / 0 |
| 143K Q8 | 87.68 / 86.54 / 28.18 | 87.60 / 86.14 / 28.37 | 87.70 / 87.04 / 28.31 |
| 250K Q8 | 89.27 / 88.06 / 14.92 | 88.76 / 86.03 / 14.89 | 89.43 / 87.77 / 14.91 |
| 250K Turbo | 92.64 / 90.81 / 16.74 | 92.34 / 90.24 / 16.70 | 93.10 / 92.25 / 16.81 |

The Wave 7 device columns below use the slowest rank per bucket, in ms for M20 / M30. AR includes latent exchange. Device buckets overlap and exclude draft time. Wall is the mean of two uninstrumented 32-step verifier samples. The last three columns use real 256-token runs. Ten-active step time includes the draft.

| Profile | Dense | AR | MoE | Wall | Draft ms | Ten-active ms/step | Mean rows |
|---|---|---|---|---|---:|---:|---:|
| Q8 | 6.891 / 9.154 | 2.249 / 3.129 | 5.179 / 7.238 | 16.406 / 22.276 | .982 | 17.344 | 17.02 |
| Turbo | 6.718 / 8.944 | 1.602 / 2.127 | 4.817 / 6.800 | 15.454 / 20.705 | .995 | 16.596 | 17.16 |

The complete INT8 transport saved 0.952 / 1.571 ms on these fixed-width steps and 0.748 ms during ten-active decode. The 3,072-wide payload uses 3,080 bytes with flag and scale, down from 6,148. The 768-wide latent row uses 776 bytes instead of 2,048. Every rank computes its own per-row scale. Retain the closing system fence. Standalone INT8 alone failed recall on all ten copies. Do not mix its components into the default.

### Three-card scoreboard

Selected arms of each load. Times in ms, GiB per card and peak junction/HBM in °C. Rates are median / slowest / visible. Top-1 is out of 640 and recall out of 30. An asterisk marks a previous teacher score for an unchanged verifier. Wave 0 also inherits the baseline recall. Wave 6 was a scheduler screen without a new quality run. Wave 1 shows a single K1 run. The separate Pi run follows below.

| Wave | Stage | Dense M20/M30 | AR M20/M30 | MoE M20/M30 | Draft 10 | 256-tok 10-active med/min/visible (250K) | tok/rd | VRAM | Junc/HBM | Top-1 / KL / Recall | KEEP/DROP |
|---|---|---|---|---|---:|---|---:|---:|---|---|---|
| 0 | Original Q8 | 6.870/9.057 | 2.248/3.137 | 5.390/7.939 | 1.485 | 79.893/78.081/13.412 | 1.610 | 28.351 | 81/68 | 638 / .000800 / 30* | BASE |
| 1 | FP16 fusion K1 | 6.890/9.092 | 2.271/3.127 | 5.191/7.270 | 0.883 | 81.163/79.787/13.527 | 1.515 | 28.351 | 78/69 | 638 / .000800 / 30 | RECHECK |
| 2 | FP16 fusion and gate | 6.896/9.128 | 2.267/3.111 | 5.206/7.272 | 0.995 | 81.122/80.062/13.463 | 1.553 | 28.351 | 80/70 | 638 / .000800 / 30* | KEEP |
| 3 | Standalone INT8 | 6.924/9.183 | 1.624/2.119 | 5.209/7.308 | 0.997 | 83.927/82.868/19.367 | 1.585 | 28.351 | 76/64 | 634 / .001272 / 0 | DROP |
| 4 | Full INT8 | 6.747/8.871 | 1.578/2.118 | 4.848/6.768 | 0.983 | 83.928/83.611/15.171 | 1.540 | 28.381 | 78/68 | 634 / .001747 / 30 | KEEP |
| 5 | Q8 selector | 6.903/9.152 | 2.252/3.113 | 5.202/7.266 | 0.976 | 84.308/83.625/14.058 | 1.536 | 28.381 | 78/69 | 638 / .000800 / 30 | KEEP |
| 5 | Turbo selector | 6.723/8.942 | 1.573/2.125 | 4.840/6.777 | 1.009 | 88.301/86.710/15.938 | 1.545 | 28.381 | 78/69 | 634 / .001747 / 30 | KEEP |
| 6 | Q8 adaptive | 6.954/9.117 | 2.309/3.111 | 5.181/7.277 | 0.977 | 85.238/84.122/14.163 | 1.543 | 28.381 | 77/67 | — | DROP |
| 6 | Turbo adaptive | 6.785/8.945 | 1.566/2.177 | 4.818/6.766 | 0.981 | 88.110/86.349/15.956 | 1.524 | 28.381 | 77/67 | — | DROP |
| 7 | Q8 scores and attention | 6.891/9.154 | 2.249/3.129 | 5.179/7.238 | 0.982 | 89.431/87.770/14.906 | 1.545 | 28.381 | 78/68 | 638 / .000800 / 30 | KEEP |
| 7 | Turbo scores and attention | 6.718/8.944 | 1.602/2.127 | 4.817/6.800 | 0.995 | 93.102/92.248/16.810 | 1.547 | 28.381 | 78/68 | 634 / .001747 / 30 | KEEP |
| 8 | Q8 recent words | 6.845/9.139 | 2.304/3.141 | 5.160/7.215 | 1.010 | 89.784/88.883/15.069 | 1.568 | 28.581 | 77/68 | 638 / .000800 / 30* | DROP |
| 8 | Turbo recent words | 6.713/8.933 | 1.571/2.110 | 4.811/6.769 | 1.012 | 94.836/92.869/17.156 | 1.577 | 28.581 | 77/68 | 634 / .001747 / 30* | DROP |
| 9 | Q8 English map | 6.855/9.104 | 2.273/3.139 | 5.183/7.211 | 0.991 | 90.770/89.865/15.052 | 1.581 | 28.592 | 78/68 | 638 / .000800 / 30 | DROP |
| 9 | Turbo English map | 6.679/8.916 | 1.589/2.146 | 4.814/6.756 | 1.005 | 94.397/92.448/17.037 | 1.571 | 28.592 | 78/68 | 634 / .001747 / 30 | DROP |

### Original dense projection timings

Wave 0, rank 0, ms per model step from 16 timestamped steps at each width. A list of row counts means one grouped projection with the same input width. Shared up overlaps the 3,072 × 512 reduction, so the latter includes concurrent work. The tag for 1,376 × 3,072 records its reduction only. The uninstrumented original verifier took 18.696 / 25.657 ms.

| Output rows × input width | Tile M20 / M30 | Reduction M20 / M30 |
|---|---|---|
| (1024 + 3072 + 1536 + 512) × 3072 | .5660 / .8473 | .1012 / .1551 |
| (1024 + 3072 + 1536 + 512 + 768) × 3072 | 1.7982 / 2.6204 | .2398 / .1605 |
| (1536 + 256 + 256 + 128 + 768) × 3072 | .5363 / .8148 | .0899 / .1048 |
| 1376 × 3072 | concurrent | .1128 / .1257 |
| 3072 × 1536 | .1400 / .1702 | .0341 / .0379 |
| 3072 × 1632 | .4790 / .5872 | .1175 / .1315 |
| 3072 × 4096 | .1681 / .2102 | .0174 / .0194 |
| 3072 × 512 | .3969 / .4395 | 1.1531 / 1.5800 |
| 4096 × 3072 | .1487 / .1966 | .0269 / .0352 |
| 512 × 3072 | .1028 / .1069 | .0300 / .0321 |
| Vocabulary 87392 × 3072 | .5162 / .7447 | .0492 / .0765 |

### What survived the screens

* Q8 keeps the fused expert down and FP16 exchange, the second-batch gate, an exact 16-shard top-k selector, independent causal scores from shared packed key reads within each lane and a two-thread-per-key implementation of full K8V4 attention. No new scores or selections are reused between queries. The selection still covers all 2,048 entries. The baseline stacked policy is unchanged.
* The selector saved .737 / .702 ms on Q8. In the following factorial comparison full attention chunks saved .756 / 1.045 ms, packed score reads .570 / .903 and both together 1.319 / 1.912. Full chunks compiled at 41 VGPR, 15,408 bytes of LDS, zero scratch and four achieved waves per execution unit. The compiler requested six. The strict gates and output checks passed.
* Q8 dense tile, split and scalar-load candidates fell below .5 ms of projected whole-step benefit. Card 0 also screened signed W4 with two exact INT4 activation components for `v_dot8`. The offline scan covered 405 Q8 tensors, of which 372 passed weight cosine .995. Router, norms and sensitive tensors were excluded. On eligible captured shapes, even optimistic W4 projections without activation conversion saved only .368 / .234 / .565 ms at M15 / M20 / M30 over 309 tile cases. An earlier separate screen peaked at .600 ms at M30. These estimates fail the 1 ms bar. W4 did not advance to full-model timing, KL or recall and is absent from both releases.
* Waves 8 and 9 are the two consecutive counter-driven stops. Compare cost at equal emitted tokens using control tokens/round × (control ms/token − candidate ms/token), with all ten lanes decoding. Recent-word expansion saved at most .164 ms Q8 and .209 Turbo. The general 65K map replaced by an English-heavy map saved at most .380 Q8 and .189 Turbo, with reduced multilingual coverage. Keep the existing general map. Most literal-history opportunities occur during the already fast first 64 tokens. A separate CPU replay gave an optimistic .344 / .160 ms bound for the tested continuation rules.
* The engine runs used 175 W, 1140 MHz memory, at most 32 prefill rows, 88/78 °C junction and 71/64 °C HBM guards. Wave 7 peaked at 28.381 GiB and 78/68 °C. Waves 8 and 9 reserved extra experimental maps, reaching 28.592 GiB. All ten three-card waves completed without thermal pauses, UE, DE or queue release errors. The highest HBM reading was 70 °C. Do not increase power or prefill width.

Evidence is under `release/work/goal130/`. The logs and telemetry are `step0`, `q8`, `repeat`, `turbo`, `whole`, `idxwave`, `merit`, `sparse7`, `lex8` and `map9` with extensions `.log` and `.jsonl`. See `deliver/raw-summary.txt`, `deliver/final.kl`, `deliver/dense-rank0.txt`, `dense/scan.csv`, `wtiles/sum.log`, `checks/{sparse,lex,map9}/AUDIT.md` and `checks/suffix/REPORT.md`. These local files can contain private text or token IDs. Keep them out of source control.

The ten three-card waves recorded 21,060 telemetry samples. Four batched loads lasted 332–450 seconds. See `deliver/rails.txt` for reservation IDs and measured durations. After the independent comparisons, four duplicate full-logit files were consolidated as read-only hard links to their identical Wave 7 traces. The pre-consolidation hashes in `deliver/trace-sha256.txt` still validate all 13 files. The teacher gates reproduced both KL values after consolidation. Use fresh output directories for future measurements.

### Final live Pi test on default Q8

One 175 W GPUQ reservation, `d6b3b35d413940458017dbcbe5e29861`, loaded the selected `n32sparse` engine and the normal swarm settings. The test explicitly restored the shared benchmark checkpoint onto ten private slots. Disk session retention was disabled for the fixture. The real Pi clients used a synchronized start and a 256-token cap on both prose turns. The clock for each chat is its own decode time, excluding reads. No separate Turbo Pi run was made.

| Pi cohort | Median | Slowest | Visible median | Visible chats | Tokens/round | Median read | Minimum cached | Common request overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Turn 1 | 89.64 | 88.40 | 14.93 | 8/10 | 1.521 | 27.25 ms | 249984 | 2917 ms |
| Turn 2, ten-chat retry | 85.02 | 81.68 | **0.00** | **0/10** | 1.416 | **91.55 ms** | 249984 | 3898 ms |

All ten second answers were still reasoning at token 256. The 91.548 ms cached read median passes the 180 ms requirement. The slowest read took 262.876 ms after the interleaving test. The separate retrieval question returned all three facts in visible prose on every lane, with 366 generated tokens apiece. The 32,857-token uncached request in the tenth slot overlapped all nine other outstanding chat requests for 4.599 s. Its prefill slices took 30.621 s total, about 1,073 input tokens/s. The request took 33.672 s from pipe submission through the answer. Telemetry recorded 1,611 samples with 28.351 GiB peak, 78/67 °C junction/HBM, zero pauses, UE, DE and release errors.

**The original coordinator exited 1.** Pi reports a capped completion as status 1. It also omitted the two reasoning-only assistant messages when preparing the next turn. Clients 6 and 7 received HTTP 400 for adjacent user messages. The resulting eight-chat attempt is excluded. The CPU test driver waited while the same server completed its read and accepted a full retry from the saved Turn 1 sessions. No GPU process was suspended. The original controller's elapsed time includes that wait. Use the measured pipe interval for the read.

An empty visible assistant turn repaired both histories without copying hidden reasoning. All ten resubmissions were real Pi requests with 250,029–250,121 prompt tokens. No partial batches were combined. Commit `c5cefe5c` additionally checks the model, provider and both neighboring user messages, and labels partial text from explicitly capped replies in the Pi coordinator. These final guards and coordinator formatting were tested offline against the installed provider and preserved session branches. The live retry used the initial repair. The installed copies of `nano-budget.js` and `nano-swarm.ts` match the commit.

To check the original logs, run from `release/work/goal130`. Retain the failed attempt in the evidence. The two scored cohorts begin at records 1 and 39.

```sh
python3 -IB checks/live/check.py live/final.log live/final.jsonl live/retry.log
python3 -B ../../src/tools/m5n/swarm_score.py live/final.log --metrics --first 1
python3 -B ../../src/tools/m5n/swarm_score.py live/final.log --metrics --first 39
```

See `checks/live/AUDIT.md`, `deliver/live-check.log`, `deliver/live.sha256`, `live/captured/` and `deliver/replay-final.log`. The original driver is preserved separately. The current local driver recognizes the exact CLI limit message and still checks actual lengths and finish reasons in server metrics. A server or client error fails the check.

## Defaults

Ten independent 250,880-position GPU buffers each store K8V4 attention rows and packed four-bit index keys. The context includes generation. Nano counts actual Tekken tokens and clamps generation to available space. Pi uses low reasoning effort. On a 250,007-token first turn, only 873 positions remain. A longer tool result needs more room or another session.

The model verifies all tokens against its full vocabulary. The 65,536-row frequency map only screens draft candidates. The launcher uses confidence-gated MTP up to depth two with 30 target rows. At nine or ten active lanes the second batch requires at least eight lanes with predicted reach above 0.80. Only eligible lanes join it. Smaller batches use the measured cost gate. Only the draft block uses a 128-token window in a 2,048-position ring. Target attention retains the full context. Persisted checkpoints bind to the model, build, ring and window settings. Force-all, suffix drafting, anchor reuse and recurrent replay are disabled in production.

The sparse indexer scores one key per eight-token block, retains 2,048 blocks, scores up to 16,384 candidate keys and selects 2,048. Every second sparse layer reuses the preceding sparse selection. This changes model predictions. A 32-step ten-lane comparison with exact packed indexing changed 11 of 320 next-token choices. Needle recall alone does not establish reasoning parity. For the packed reference, omit M5N_STACKED and M5N_FAST_READ. The earlier eight-slot build remains available through `nano swarm`.

## Cache and reads

Each lane saves a recurrent, convolution and MTP checkpoint at the last full 32-token boundary strictly before prompt end. A return must match every token to that point. Changed system prompts, working directories and edited histories can cause misses. Pi may resend only visible prose. The engine re-reads that text. It never silently inserts discarded reasoning. A common checkpoint can survive individual lane advances. Copies to another lane have separate physical GPU pages. This cache cannot reuse arbitrary partial matches between checkpoints.

The runner prefers recent long contexts for 30 seconds, retains up to two displaced sessions in system memory, and uses the existing pinned staging area for transfers. The RAM copies themselves are pageable. The private sessions directory can retain up to ten displaced exact checkpoints on NVMe. The disk writer shares rank data only after byte comparisons and checks image integrity and build identity before restoration. It skips spills when busy or low on capacity. A restart loses active sessions that have never been spilled. Treat snapshots and Pi transcripts as sensitive. The GPU profile uses FP32 running states.

Serving interleaves one 32-token prefill slice per scheduler round with ready decoders. This does not overlap synchronous state transfers. Never raise the physical prefill limit above 32 on this machine. A previous 64-row trial preceded memory errors. Follow the main handoff and GPUQ policy for all runs. Use one model load per wave.

Disk capacity can limit eviction. The writer reserves 5 GiB and budgets for a complete serialized state before deduplication. At 249,984 tokens it checks for about 7.65 GiB available. The final check found 8.39 GiB free on DEV_BULK. Additional spills can be skipped. This check is independent of the ten active GPU slots.

## Build and evidence

From `release/src`, use an empty absolute output directory on DEV_BULK. The two profiles use matched hosts, r30 objects and the original `freq64.ids` map. The reproducible build uses Git object `f2bb092f` for the inherited n32bank sources. Keep the existing banks intact. The commands below rebuild and compare to the installed releases without running a model.

```bash
set -euo pipefail
export JOBS=2 M5N_PACKED=1 M5N_FUSED_ROWS=1 M5N_MATCH_N32BANK=1
export M5N_STACKED_SELECT=1 M5N_PACKED_SCORE=1 M5N_FULL_CHUNK=1
work=$(realpath ../work)
for bank in n32sparse n32sparse-i8; do
    export M5N_INT8_ROWS=0
    if [ "$bank" = n32sparse-i8 ]; then export M5N_INT8_ROWS=1; fi
    out=$(mktemp -d "$work/$bank.rebuild.XXXXXXXX")
    TMPDIR="$out" tools/m5n/build_engine.sh "$out"
    (
        cd "$out"
        sha256sum --quiet -c "$work/$bank/SHA256SUMS"
        sha256sum vj_m5n_engine long20_*.co >SHA256SUMS
        cmp SHA256SUMS "$work/$bank/SHA256SUMS"
    )
done
```

The clean rebuild matched all 117 manifest entries for Q8 and 119 for Turbo. The build ran 90 strict kernel gates across both profiles. Each polling check reported 19 polls and zero bad. See `goal130/deliver/rebuild.log`, `goal130/deliver/final-check.log` and the independent review in `goal130/checks/release/AUDIT.md`.

The dispatcher selects the profile by the launcher name. Preserve the `nano-swarm-turbo` link when installing. Q8 uses `production/sessions` and Turbo uses `production/sessions-turbo` for engine checkpoints. Pi still uses the shared `nano-long` client profile. The coordinator and budget extension installed beside `pi-nano` are copies of `tools/m5n/nano-swarm.ts` and `tools/m5n/nano-budget.js`. Run `node --test tests/test_m5n_pi.mjs` with the local Node 24 and Pi SDK and `python3 -B tests/test_m5n_swarm_score.py` to test those contracts offline.

Paths below are relative to release/work.

* `diag/tags.log` and `diag/sol.csv` contain 32-step device timestamps on three ranks. In a parallel stage the timestamp is attributed to the first kernel. The logical one-pass bandwidth calculation assumes 1,167.36 GB/s per card. The residual is headroom under this idealization. AQL gap estimates near zero include clock noise. The isolated Card 0 counters in `diag/pmc` use rocprofv3. Do not serialize cross-rank spin waits with an intercepting profiler.
* `diag/finish.log` compares stock, M10 tiles and stock again, plus gated and forced depths at six, eight and ten active lanes. `python3 groups.py finish.log` summarizes the run. The same document occupies ten independent GPU buffers with different questions. These measurements do not sample ten unrelated documents.
* `sprint/read1.log`, `read2.log` and `read3.log` cover one continuous history across bounded test jobs. The exact intermediate checkpoints avoid repeated prefill. `rates.py` counts prefill and pauses, excluding loading and snapshot I/O. Through 16,384, 65,536, 131,072 and 249,984 tokens, cumulative rates were 1052, 963, 933 and 931 tok/s. Active rates were 1052, 985, 990 and 990 tok/s. Total cooling time was 16.07 s. All ten copies returned conductor, 70DC and 74DC with raw and MTP decoding.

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

## Earlier Pi verification on 2026-12-28

The production build was tested with the saved K8V4 read fixture. The ten lanes each owned their complete GPU state. Pi clients synchronized at the provider request for this concurrency test. The timer includes launching Pi, waiting for the cohort and sending the full messages. Visible throughput excludes thinking and uses the whole cohort wall time. The median engine decode rate uses the steps the individual chat participated in. It excludes time spent reading other prompts.

| Pi sessions | Turn | Median decode tok/s/chat | End-to-end generated tok/s total | End-to-end visible tok/s/chat | Engine prefill median / max ms |
|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 67.06 | 392.18 | 11.92 | 30.91 / 32.01 |
| 8 | 2 | 68.54 | 178.01 | 5.72 | 154.02 / 181.32 |
| 10 | 1 | 56.20 | 456.96 | 16.01 | 28.09 / 28.92 |
| 10 | 2 | 57.66 | 341.39 | 9.33 | 175.92 / 215.37 |

All 36 replies contained prose. During the eight-session return, a ninth Pi client ingested 32,857 uncached tokens. Its read started before the other eight finished. It consumed 31.88 seconds of prefill. The eight returned in 12.06 seconds including client startup and synchronization. The run peaked at 29.636 GiB/card, 80°C junction and 70°C sampled HBM with zero pauses and zero UE/DE. At the restored checkpoint 640/640 tokens matched raw packed decode under the same sparse policy, including 19 rejected drafts. Reproduce the report with `python3 report.py wire.log` in release/work/production. The prior live.log predates the local-pipe prefix fix. This final benchmark used the fixture loader, so it did not test production disk eviction on hardware. Disk corruption, identity, reverse-order restoration and eviction were tested on the CPU with reduced-width planes.

Only exact token matches omit a prefix from a local pipe transfer. The pipe refers to the previous full message ID. Every accepted request is reconstructed in full before GPU admission. For a common fork with at most 512 changed tokens above a protected long prefix, the engine can re-read the tail instead of parking a multi-gigabyte copy. Ordinary displacement of an independent history can still stall for host transfers. The targets of 95–135 tok/s/chat and every cached return below 200 ms were not met.

## Dense GEMV breakdown after the Pi run

The separate 32-step diagnostic used exact packed selection at 250K and fixed verification inputs for 20 rows. It excluded draft generation. Rank 0 times below are ms per step from TAG_MRI. The other ranks execute concurrently. A logical vj_m5n_gemv_set_fast call uses m8 at eight rows, m8 + m2 at ten and m8 + m8 + m4 at twenty. The ten and twenty row baselines average both outer runs of an A/B/A comparison. Positive savings favor vj_m5n_once10. All arms matched the reference output IDs.

| N×K segments | Calls | M8 | M10 | M20 | M10 saved |
|---|---:|---:|---:|---:|---:|
| 1024×3072 + 3072×3072 + 1536×3072 + 512×3072 + 768×3072 | 20 | 1.2939 | 2.0525 | 3.4720 | -0.0737 |
| 1376×3072 | 28 | 1.0108 | 1.7387 | 2.8799 | 0.0037 |
| 3072×1632 | 28 | 0.5269 | 0.8823 | 1.4068 | 0.0034 |
| 1024×3072 + 3072×3072 + 1536×3072 + 512×3072 | 12 | 0.5071 | 0.8592 | 1.3988 | -0.0691 |
| 3072×512 | 32 | 0.5656 | 0.8429 | 1.4238 | 0.0000 |
| 87392×3072 | 1 | 0.4476 | 0.7956 | 1.2800 | 0.1983 |
| 1536×3072 + 256×3072 + 256×3072 + 128×3072 + 768×3072 | 8 | 0.3919 | 0.5641 | 0.9082 | -0.0837 |
| 3072×4096 | 4 | 0.2124 | 0.3688 | 0.5670 | 0.1331 |
| 4096×3072 | 4 | 0.1785 | 0.3012 | 0.4894 | 0.0011 |
| 3072×1536 | 8 | 0.1597 | 0.2821 | 0.4380 | -0.0086 |

Dense totals at M8 / M10 / M20 were 5.2945 / 8.6875 / 14.2638 ms on rank 0, 5.2178 / 8.4903 / 13.7790 on rank 1 and 5.2194 / 8.6111 / 13.9931 on rank 2. See release/work/diag/shape.csv and shapes.log.

The captured 1024×3072 segment appears inside 32 larger sets. Its isolated 7.204 µs saving would add up to 0.231 ms if it carried over unchanged. In the actual trial gate and router work used separate dispatches. Both GDP sets combined cost an extra 0.143 ms at ten rows. The head and 3072×4096 improved by 0.331 ms combined. Uninstrumented step time moved from 24.954 to 24.803 ms at ten rows and from 42.237 to 42.947 ms at twenty. Keep once10 disabled.

## Per-shape dense dispatch, December 28

The packed build selects Split-K for the shared FFN up projection at M=10, 20 and 30 and for head-normalized GDP output at M=20 and 30. The final rank has 1344 shared hidden rows versus 1376 on ranks 0 and 1. Pure wave-M uses two waves of five rows for M=10 attention output and FFN down, including the 1600-column last rank. The other widths and the large groups keep the previous kernels. The five compiled code objects match the tested instructions byte for byte. All passed the strict gate with a maximum of 21 VGPR, no private spills or vector MUL32. The 5 KiB LDS pure kernel reads one output row of weights per group. Split-K uses a separate partial buffer and up to 60 KiB total LDS per group including the reduction stack.

At 175 W and 1140 MHz, 32-step uninstrumented full-step measurements used stock before and after the candidate. Device times below are rank 0. The width sweep used exact packed indexing for comparable timings. The serving sweep used the production stacked indexer. A fixed 20- or 30-row trace omits the draft head.

| Rows | Stock dense ms | Selected dense ms | Stock step ms | Selected step ms |
| --- | ---: | ---: | ---: | ---: |
| 10 | 8.712 | 8.436 | 26.915 | 26.696 |
| 20 | 14.285 | 14.308 | 43.421 | 43.244 |
| 30 | 20.091 | 19.090 | 62.339 | 61.392 |

The M=20 changed kernels alone saved 0.092 ms on rank 0, with a 0.024 ms regression across the entire dense bucket. Small differences are subject to timing noise. In the 64-token engine sweep, median raw / gated depth one / gated depth two rates per chat were 73.17 / 71.88 / 70.27 at eight active and 56.48 / 57.79 / 56.17 at ten. Ten-chat depth two returned 1.944 tokens per lane-round versus 1.599 at depth one. All 640 generated IDs matched stock raw at each ten-chat setting. Keep gated depth one for the swarm.

The 768-row Q8 segment in the GDP group is the latent down projection. There are also 128 workgroups for the 512-row BF16 router. Separating it at M=10 cost 109.23 versus 97.10 microseconds per call. Leave the router fused. Nano uses m5n_hsa.hpp. Independent sibling packets already have no acquire or release. Preserve the stage acquire and the final system barrier. The experimental paired 16-byte peer exchange matched the FP16 sums but separating the mixer changed normalized reads and failed M=8 token parity. At M=20 it took 81.86 versus 66.04 microseconds per exchange in isolation. Keep the 8-byte tagged cells.

See wavesplit/card.log and more.log for the Card 0 screens, capture2.log and shape.csv for the four-width stock profile, bank.log for the three-rank tests and celltest.log for the peer experiment. The diagnostic paths in more.log numbered 14 through 16 deliberately omit outputs. They measure cost only.

### Live Pi check after selection

The 87b50efa binary is in release/work/banked. The launcher retains release/work/production/sessions for existing cache files. From release/work/banked, run `python3 -B ../production/report.py pi.log` to read the test results. The RAM fixture was copied into ten distinct buffers with different questions. All ten cached traces matched raw across 640 tokens and 18 draft rejections. All requests reused at least 249,984 input tokens. Results below include full Pi client time in aggregate and visible rates. Median decode excludes prefill.

| Active | Turn 1 decode/chat | Turn 2 decode/chat | Turn 2 aggregate | Visible/chat | Read median/max ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 66.83 | 67.60 | 178.52 | 5.88 | 154.82 / 181.26 |
| 10 | 55.89 | 58.39 | 341.14 | 9.33 | 176.51 / 216.52 |

Eight return requests finished in 11.90 seconds alongside a 32,857-token uncached tool read. The reader finished in 38.08 seconds. Worst-card usage was 29.64 GiB. Maximum junction and HBM temperatures were 80 and 70 °C with zero pauses, UE or DE. The prior 57.66 tok/s ten-chat result is a separate run. Timing noise limits the comparison. The target of 100 decode tok/s/chat and sub-200 ms reads on every return remains open.

## Register-tiled Q8 and wider drafts, December 28

The packed build uses one wave per Q8 output and a separate quantization pass for FFN up. For M=8 through 17 it shares activation tiles in LDS. Wider up projections use cached activations. Weights stay in registers. The stock grouped router and gate kernels remain faster at verification widths. The 30-row scheduler can submit ten draft lanes at once. Its result storage holds 60 words, and ten top-two results need 40. The draft block still tiles some projections internally.

### Three-card engine comparison

One 175 W load reused 249,984 prompt tokens on each independent GPU copy. Prompt lengths ranged from 250,006 to 250,008 tokens, with a different question on each lane. Each batch generated 64 tokens per worker. The table gives median decode tokens/s per chat. Raw and all tested speculation modes reproduced the archived stacked-indexer sequences at 512/512 and 640/640 tokens. A separate recall request found conductor, 70DC and 74DC on each of ten copies. These are forks of the same archive.

| Mode | 8 active | 10 active |
|---|---:|---:|
| Previous raw | 73.37 | 56.41 |
| Direct raw | 77.05 | 62.41 |
| Direct with four-lane gated K=1 | 80.01 | 62.60 |
| Direct with wide gated K=1 | 81.16 | 65.42 |
| Wide gated K=1 repeat | 81.08 | 66.07 |
| Wide forced K=1 | 79.52 | 61.94 |
| Wide gated K=2 | 77.69 | 62.60 |
| Wide forced K=2 | 73.41 | 58.34 |

Counting all 63 decode steps per worker against the slowest completion, gated K=1 gave 77.70 and 62.89 tokens/s per chat, then 77.62 and 63.75 on repeat. Decode counts include reasoning.

With rank-0 timing enabled, Dense GEMV took 6.074, 8.106, 11.891 and 17.341 ms at M=10, 16, 20 and 30. This counts the last-finishing kernel of an overlapped stage and excludes stages attributed to FMV. At M=20, MoE including down + mix took 6.009 ms and exchange plus latent took 3.340 ms. At M=30 those buckets took 8.173 and 4.815 ms. Profiling adds overhead. In the unprofiled run, forced K=2 reached 2.21 tokens per round at ten active but cost too much per round.

From release/work/reg1, use `python3 -B finalstats.py sweep` for the archived comparison and `python3 -B expert.py` for the isolated counters. The expert probe uses real block 10 weights with synthetic routing inputs. Rank 0 writes to live peers and consumes prefilled responses so profiler serialization cannot deadlock peer waits. This cannot measure live wait time. The previous probe left unused queues unfinished at teardown. GPUQ verified drain, and the corrected probe released cleanly. The local Iron Rule prover lacks a Nano baseline. These figures are hardware measurements.

Card 0 shared FFN up used 1,376 waves and zero measured LDS conflicts at all 23 widths. At M=8/10/16/20/30 its weight-only throughput was 379/328/256/137/64 GB/s, below 500 GB/s. TCC misses rose from 71,398 to 74,535 over that range. The shipped code objects match the screened instructions and passed the strict gate with at most 46 compiler VGPR and 48 reported at runtime, zero spills and zero vector MUL32. See LEARNED.tsv for discarded alternatives.

### Grouped small-M GEMM screen

The 2D candidates map four Q8 outputs and four or five batch rows to each thread. Each output accumulates 96 scaled 32-element dot products in order without a cross-lane sum. The screen repacked the captured weights into K-major planes before timing. The router and gate work stayed in the timed dispatch. The second version hoisted the activation loads out of the four-column loop. On Card 0, all 342 comparisons across M=12 through 30 stayed below 1e-4 max absolute difference, with no speed wins over the corresponding paired reference in 41 alternating repetitions. The best GDP + router variant at M=16 measured 265.16 µs against 154.96 µs. At M=20 it took 283.85 µs against 194.28 µs. At M=30 it took 305.47 µs against 268.66 µs.

The four-row variant in reg1/tilepmc reduced M=20 GDP + router TCC misses to about 436K from 1.23M on stock. LDS conflicts were zero. At M=16, only 27 Q8 workgroups of four waves cover 6,912 columns. The rest of the dispatch handles auxiliary work. The memory traffic reduction alone gave no wall-time win. The slower candidates stayed in reg1 and did not advance to token parity or production. The source experiments are tile.hip and tilep.hip. Results are in tile1.log, tile2.log and tilepmc.

### Live Pi verification

Run `python3 -B ../production/report.py pi.log` in release/work/regbank. The same saved document occupies separate buffers with different questions. Decode counts all generated tokens, including reasoning, after the first token. Visible throughput divides visible tokens by total Pi client wall time and worker count.

| Active | Turn 1 decode/chat | Turn 2 decode/chat | Turn 2 generated aggregate | Turn 2 visible/chat | Turn 2 read median/max ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 73.93 | 74.48 | 186.13 | 6.13 | 154.45 / 181.34 |
| 10 | 62.48 | 63.85 | 362.02 | 9.90 | 176.18 / 214.60 |

The eight returning workers completed in 11.42 seconds alongside an uncached 32,857-token read. The reader finished in 37.79 seconds. All 37 client output hashes matched the previous Pi run. The production engine repeated 640/640 tokens with 19 rejected drafts. Peak allocation was 29.64 GiB per card, peak junction 79 °C and HBM 69 °C. Zero cooling pauses and zero UE/DE at 175 W and 1140 MHz. The target of 100 decode tokens/s per chat remains open at both widths.

## Paired dense tiles and compact experts, 2026-12-28

The packed build in `release/work/expertgrid` keeps the full 30-row and 10-slot ABI. The grouped projections place adjacent M tiles for each block of eight outputs next to each other on the grid. The expert loader permutes the existing four-bit codebook exactly. Use the matched plan, up, down, single-row and prefill modules together. The MTP input projection uses the direct kernel for eight or more rows. The full model always checks every proposed token.

One 175 W verification load in `release/work/ten100.xSt4H2/real1.log` used the same saved prefix in ten separate GPU slots with different questions. A 64-token gated depth-one test measured 84.38 tokens/s median on eight and 71.20 on ten. The 96-token ten-worker test measured 77.47 at 8,192, 69.77 at 143,456 and 70.09 at 249,984 cached tokens. The middle checkpoint has different source text. All ten slots recalled all three needles. These are engine timings. The 95-token decode intervals exclude the first predicted token. The hardware run preceded a scheduler test fix that probes an unseen wider tile once when predicted acceptance is near perfect.

Use `M5N_MEASURE=teacher` with the private fixture and a protected working directory containing 640 lane-major teacher token IDs in `truth.i32`. The engine writes three complete traces in width order. Run `python3 -B tools/m5n/teacher_gate.py reference.f32 teacher10.f32 teacher20.f32 teacher30.f32` with paths appropriate to that directory. A reordered projection must have absolute error below 0.0001 on a single-layer capture. Full-model requirements are at least 634/640 top-one predictions, mean KL from reference to candidate below 0.005 and all three retrievals in each of the ten contexts. The saved release replay matched every logit at all three widths.
