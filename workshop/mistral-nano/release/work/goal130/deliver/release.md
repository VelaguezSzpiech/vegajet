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

