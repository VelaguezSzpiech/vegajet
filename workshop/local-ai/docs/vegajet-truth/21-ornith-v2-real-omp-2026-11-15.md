# Ornith real-OMP v2 candidate: qualification and real-use result

Date: 2026-11-15 · Session d40a54 · Target: 65 t/s decode in installed OMP at 22K–30K occupied context,
configured context 262144, normal sampling.

## Verdict

**65 t/s was NOT reached.** Best verified real OMP decode is **24.5 t/s pooled** (24.4 and 28.9 t/s per
request) at 21.7K–22.6K occupied context, prefill 455–462 t/s. The matched baseline is 23.8–25.0 t/s, so the
v2 candidates produced **no material real-use gain** even though all three activate correctly and speculation
now runs for the first time under normal sampling.

## What was verified

| gate | result | evidence |
|---|---|---|
| Package integrity | sha256 `90496a04…a4d6` matches the stated hash | `sha256sum` |
| Package applied | `check_pass`, 17 changes (14 already present) | `APPLY.sh --check` |
| Candidates in source | all four flags + ordered kernel (17 refs) | grep of `q36_engine.cu` |
| Candidate built | `baf1505a68af646bc6c804f82de99cd3e357c3ef57dea94e01d55c20c4438708`, 42,731,800 B, runs | build + `--help` |
| **GPU parity (8K)** | **64/64 token ids identical** across old binary, candidate baseline, ordered GQA; first divergence `None` | run `20261115T1355Z-d40a54-ornith-v2-parity8k` |
| Baseline unaffected | old 36.0 vs cand_base 36.0 t/s | same run |
| Ordered GQA speed @8K | 36.9 t/s (+2.5%) | same run |
| Old `GQA_ATTN` | 30.2 t/s but **parity broken at token 70 → rejected** | run `20261115T1332Z-d40a54-ornith-gqa-ab` |
| Candidate activation | all three active in the real serve path | engine log, below |

Activation lines from the real OMP run (`run/q36-omp-v2/engine.log`):

```
strata-q36 ATTN_GRAPH_BUCKETS active card1 stage=1 context=262144 position=21683 rows=4 chunks=128 full_chunks=1024 captured=1
strata-q36 GQA_ORDERED active card1 group=16 shared_bytes=60416 (experimental; GPU qualification pending)
strata-q36 MTP_SAMPLED active request=1 reason=target_sample_compare depth=3
```

Buckets cut scheduled chunks 1024 → 128. Sampled MTP engages under the model card's sampling — the gate that
made every prior real OMP run log `drafts accepted 0 of 0`.

## Real OMP measurements (run 20261115T1401Z-d40a54-ornith-v2-omp)

| request | ctx | reuse | prefill | decode | drafts |
|---:|---:|---:|---:|---:|---:|
| 1 | 21,683 | 0 | 461.6 t/s | **24.4 t/s** | **2027 / 5205** (39.0%) |
| 2 | 22,644 | 0 | 455.2 t/s | **28.9 t/s** | 56 / 111 (50.5%) |
| pooled | — | — | — | **24.5 t/s** | — |


## Matched baseline (run 20261115T1407Z-d40a54-ornith-v2-omp-baseline)

Same harness, same config shape, same sampling, working binary, no v2 flags. 13 requests, 21.7K-39.5K.

| request | ctx | prefill | decode | drafts |
|---:|---:|---:|---:|---:|
| 1 | 21,683 | 460.5 | 25.0 | 0/0 |
| 2 | 24,507 | 433.1 | 24.3 | 0/0 |
| 13 | 39,471 | 36.3 | 18.1 | 0/0 |
| pooled | — | — | **20.52** | **0/0** |

### The pooled comparison is NOT apples-to-apples — corrected

Baseline pooled 20.52 t/s spans 21.7K-39.5K; the candidate pooled 24.5 t/s covers only 21.7-22.6K. The
baseline's pooled figure is depressed by its deeper requests, so 20.52 vs 24.5 overstates the candidate.

At matched depth the two are equivalent:

| context | baseline | candidate |
|---:|---:|---:|
| 21,683 | 25.0 t/s | 24.4 t/s |
| ~22.6K | ~24.5 t/s (interpolated) | 28.9 t/s |

Conclusion: **no material gain at matched depth; the difference is within run-to-run noise.**

**Follow-up (2026-11-15, later session): the `reuse 0` column was a real defect, not a footnote.** Four of the eight
requests in the mtp0 real-OMP session re-read 28–33K tokens because OMP rewrites already-sent history in place
(`compaction.supersedeReads`), which the engine's all-or-nothing `match_len` cannot reuse. See
`results/ornith-prefix-reuse-d40a54.md` for the mechanism, the offline proof and the A/B. The candidate's
one clear, reproducible advantage is that speculation runs at all (2027/5205 drafts accepted versus 0/0 on
every baseline request) — but at 39-50% acceptance that does not translate into decode throughput.

Baseline depth decay for the record: 25.0 t/s at 21.7K falling to 18.1 t/s at 39.5K.

## Why it is below 65 — the measured bottleneck

Speculation now runs, but acceptance is only 39–50%. At depth 3 a verify window processes four rows to emit
`1 + p + p² + p³` tokens; at p≈0.4 that is ≈1.6 tokens for roughly twice the cost of one plain row, so the
net decode gain is ≈0. The depth tax also persists: 36.9 t/s at 8K versus 24.4 t/s at 21.7K means
attention still costs ≈+16 ms/token at depth, and the buckets/ordered-GQA changes only recovered ~2.5% of it.

To reach 65 from 24.5 t/s needs 2.65×. Neither lever delivers it: attention fixes are worth single-digit
percent, and MTP at this acceptance rate is a wash. A materially different approach is required — higher
draft acceptance (a better-trained MTP head, or deeper/wider drafting) or a fundamentally cheaper
decode-attention path.

## Working configuration

`$MNT/coding/projects/ornith-prefill-68222e/serve-omp-v2-winning.json`:

```json
{
 "exe": "$MNT/coding/projects/ornith-real-omp-v2/ornith-mi50-real-omp-v2/build/gfx906-candidate/strata",
 "args": ["--model", "$MNT/ai-active/LocalAI/models/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf",
          "--expert-slots", "0", "--cpu-threads", "12", "--max-context", "262144", "--mtp", "3",
          "--gpu", "0,1", "--layer-split", "25", "--chunk", "1024", "--vram-reserve", "0.75,0.75"],
 "env": {"HIP_VISIBLE_DEVICES": "0,1", "LD_LIBRARY_PATH": "/opt/rocm-6.4.1/lib",
         "ROCBLAS_TENSILE_LIBPATH": "$HOME/gfx906-tensile-63", "HSA_ENABLE_SDMA": "0",
         "STRATA_DENSE_MMQ": "1", "STRATA_Q36_SPLIT_MMQ": "1", "STRATA_Q36_PREFILL_PIPE": "1",
         "STRATA_Q36_MOE_OUT_4K": "1", "STRATA_EXP_MODE": "8",
         "STRATA_Q36_ATTN_GRAPH_BUCKETS": "1", "STRATA_Q36_GQA_ORDERED": "1",
         "STRATA_Q36_MTP_SAMPLED": "1"}
}
```

Launch: `bash run-omp-v2-session-test.sh` (starts serve on 127.0.0.1:8101, drives a real
`createAgentSession` with read/edit/bash).

## Rollback

The candidate lives in its own checkout and its own build directory; the working baseline binary
`$HOME/Desktop/strata-tp-work/src/ornith-q36-2gpu/scratch-build/strata` is untouched and remains the
default. To revert the candidate source:

```bash
python3 $MNT/coding/projects/ornith-real-omp-v2/ornith-mi50-real-omp-v2/update/apply_changes.py \
  --rollback /absolute/path/to/printed-backup
```

Source patch for the change set: `update/source.patch` (272,431 B, 31 files,
sha256 `a139f94a9f37dee8b1c50b49409711e6702b8f2b7ae5e75db02c164bccbeea82`).

## Environment

150 W cap per card, all five guards active, no clock/voltage/fan/firmware changes, GPU lock acquired once
per run (no nested flock).
