# Release and wire driver audit

I inspected the Q8 release based on 0231f4a9, the staged n32fused host and objects, wire.cpp and its scripts. All independent work was on CPU, using existing artifacts and measurements. I did not start a GPU job, a Pi process or a server.

## Findings

P0 count 0. Open P1 count 0. Two defects found during review were corrected and independently retested.

* P1, resolved. The original build_engine.sh used Bash substring expansion under /bin/sh, which is dash on this machine. A minimal packed build case failed with Bad substitution. The revised POSIX expansion emitted identical compiler arguments under dash and bash for all 40 packed cases. All expected objects exist. The production header documents the M5N_PACKED=1 and M5N_FUSED_ROWS=1 flags needed to build this bank.
* P2, resolved. The initial swarm_score.py accepted nine results before Q8RECALL and one after it as a cohort. The corrected boundaries include Q8RECALL, TEACH and CLOCKS. The new negative checks passed.
* P2, reporting. result.py excludes Q8RECALL from the last speed arm, then prints Turbo recall only. I score both recall cohorts separately from raw log records. Client logs also require explicit per-turn checks for ten successful requests, ten independent slots, full lengths and visible recall.

## Release evidence

* The manifest covers every one of the 113 release files, comprising the host and 112 code objects. I recomputed each digest and rejected a synthetic altered digest. All 110 preexisting n32bank code objects are byte-identical. Both additional expert-down objects match the benchmark, portable rebuild and Card 0 objects byte for byte. Standalone row_mix still matches n32bank. The release host references both fused modules and lacks the experimental INT8 symbol.
* The portable rebuild used gfx906 hipcc --genco, with the same EX8 and group flags as build_engine.sh. I reran the strict ABI and resource gate on all three portable objects. Each uses 47 VGPR and zero scratch, with no FLAT, MUL32 or BFE64 diagnostics. Rechecking all 112 deployed objects found 19 exchange polls and zero bad polls. The auxiliary SGPR reservation caveat from AUDIT1.md remains separate from the strict gate.
* hostprod compiles M5N_PACKED, M5N_FUSED_ROWS, M5N_TEN and M5N_WIDE30 together. The release down path chooses group 8 above M17. It enables row transport only at M9–30 with compact fast rows, multiple lanes, cells, FP16 and merging active. Original transport remains available otherwise. It shares the alternating banks and full width-specific sequence with standalone row exchange. The separate latent layout, 8,192-byte stride, rank ordering, release flags and SYSTEM close are retained.
* I checked the production second_batch predicate at both draft depths for all 65 combinations of 1–10 active and 0–active eligible chats. All 130 cases match policy 5. A deliberately incorrect 7/10 threshold failed compilation. The new condition only limits second drafts at nine or ten active chats, when at least eight must be eligible. The 0.80 confidence test, warm curve, target verifier and recurrence remain unchanged.
* The seven CPU test sources match their release counterparts with only the depth cap at two in the test build. I reran wide scheduling, interleaved arrivals, lane tiles, scorer and teacher threshold tests. All passed. Every visible count from raw token IDs matched independent Pi-style re-encoding across all 180 confirmation outputs.
* The independent server parser selects ten lanes, a full 262,144-entry target head, 65,536-entry draft map, 6,144 MiB cache, MTP and wide verification. Resident mode requires chunk 32. The live request parser never sets a per-request chunk override. The physical prefill loop uses min(chunk, remaining). All ten first-turn prompts retokenize exactly to their stored 250,006–250,008 tokens. The identical recall requests use 250,034 + 844 = 250,878 available positions in a 250,880 slot. The separate tool request contains 32,857 tokens including formatting.

## Wire driver

In-memory regeneration reproduced wire.cpp and all five build and launch scripts. Shell syntax passed. The driver requires turbo-fused and executes two repeats per exchange arm for K=1, policy 5 K=2 and standard K=2, with order 0,1,1,0 within each group. Fused experts remain FP16 on both sides. Only standalone fast row transfers change. The experimental INT8 kernel uses the same slot stride and release-flag address. Disjoint phases flush queues before switching. Fast row dispatch requires lane_step, so cached prefill state stays common across the sides.

Both Q8RECALL and RECALL run ten copies with K=2 policy 5. The driver resets the scheduler for each call and evaluates the same prompts using 32-row chunks. It captures all 640 forced predictions over the complete target vocabulary at widths 1, 2 and 3. The four wall-time arms use alternating exchange sides. The launch uses 175 W and the monitor checks memory clocks, RAS and the 30.2 GiB ceiling. The engine heat guard retains 88/78 °C junction and 71/64 °C HBM limits.

## Independent wire replay

I replayed 2,001 verifier rounds and 19,472 lane commits across 12 ten-chat speed cohorts. Every output reached 256 tokens. Maximum timing residual was 0.000495 ms. Each Q8 arm matched 2,560/2,560 positions from the previous release. Each INT8 arm matched 984/2,560. The last column uses the full decode time for visible tokens.

| Side | Scheduler | Median | Slowest | Visible |
| --- | --- | ---: | ---: | ---: |
| Q8 | K=1 | 81.1117 | 79.8481 | 13.5109 |
| INT8 | K=1 | 83.5143 | 82.0783 | 19.3230 |
| Q8 | K=2 policy 5 | 81.3396 | 80.3478 | 13.5283 |
| INT8 | K=2 policy 5 | 83.9267 | 82.8680 | 19.3672 |
| Q8 | K=2 standard | 80.8824 | 78.5109 | 13.5272 |
| INT8 | K=2 standard | 82.2825 | 81.2011 | 19.2814 |

I computed KL independently using sorted lane and position metadata, a full 262,144-entry vocabulary, float64 shifted logits and the log partition-function ratio. All three INT8 widths gave 634/640, mean KL 0.001271809131 and peak KL 0.0354078812. Whole-step savings were 0.546360 ms at M20 and 0.863700 ms at M30. The 1,611 samples peaked at 28.35102 GiB and 75/64 °C. The engine independently reported a higher 76 °C junction peak, zero pauses and zero release errors.

**Standalone INT8 decision — DROP.** Every Q8 lane ended at token 366 with EOS and all three visible answers. All ten INT8 lanes reached 844 tokens without closing the thinking block, giving zero visible answers per copy. The initial Q8 recall used 249,984 cached tokens. Repeating the same prompt for INT8 reused the next exact 32-token prefill checkpoint for 250,016 cached. Neither hidden text nor teacher metrics substitute for visible recall.

## Follow-up full exchange wave

I independently checked whole.log and more.cpp after the standalone exchange failed visible recall. The second driver resets the prior prompt checkpoint, so all five recall cohorts start with 249,984 cached tokens. Repeating standalone INT8 produced the same ten 0/3 failures. The full INT8 variant includes standalone rows, expert rows and the latent exchange. It uses separate width-specific latent banks.

I replayed 2,728 verifier rounds and 26,552 lane commits over 16 ten-chat cohorts. Maximum timing residual was 0.000497 ms. The reported speed rows below use K=2 policy 5. Whole-step savings average the two counterbalanced observations of each side.

| Exchange | Median | Slowest | Visible | Saved ms M20/M30 | Top one | Mean KL | Visible recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Q8 reference | 81.4093 | 80.2599 | 13.5401 | — | 638 | 0.00080019 | 3/3 ×10 |
| INT8 expert and latent | 83.8217 | 82.1570 | 13.7168 | 0.449885 / 0.705680 | 635 | 0.00118293 | 3/3 ×10 |
| INT8 all three paths | 83.9279 | 83.6106 | 15.1707 | 0.988790 / 1.556405 | 634 | 0.00174687 | 3/3 ×10 |
| INT8 FFN output | 83.5658 | 81.7166 | 11.6553 | 0.469190 / 0.578600 | 633 | 0.00144857 | 3/3 ×10 |

The full exchange K=1 rates were 84.0174 / 82.6406 / 15.1966. Its K=2 runs matched 550 of 2,560 previous free-running output IDs per arm. Full-vocabulary KL was recomputed from each side’s width-1 trace. The width-2 and width-3 byte comparisons reported zero mismatched rank-position pairs. The Q8 reference teacher result is carried over from q8.log. The full variant passes the offline Turbo quality thresholds while retaining a different free-running sequence. Final service promotion needs the requested live validation.

The four INT8 objects passed the strict gate independently. The offline checks exercised all 44 row and latent layouts, both epoch banks and all 640 teacher positions. The 2,365 external samples peaked at 28.38132 GiB and 78/68 °C. All four measured arms ended without a thermal pause. The engine reported zero release errors.

## Launcher and scope

PATH resolves nano-swarm to release/src/tools/m5n/nano-swarm. At initial inspection the launcher still selected the original n32bank host. A dry run intercepted the final Python process construction before spawning anything. It confirmed ten lanes, wide verification and max K=2. The release host in n32fused implements policy 5. The separate historical compiler audit addresses the 14 inherited object mismatches between a clean source rebuild and the staged release. The portable rebuild claim above covers the three row objects only.

VERDICT: PASS
