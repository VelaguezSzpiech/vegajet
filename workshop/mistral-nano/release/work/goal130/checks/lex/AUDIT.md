# W8 independent offline audit

**Source verdict PASS with 0 P0 and 0 P1. Drop the draft expansions.** All checks here are CPU builds, CPU models, source review and independent replay of the lead's measured run. The candidate affects draft selection. W8 has no new teacher trace and no multi-turn server test.

## Dispatch and state

- The exact generated host and included sources match gen8.py. The independent clean builds reproduce words and lexical.co byte-for-byte. The measured bank contains all 121 prior code objects plus the verified lexical object. The gate passes at 17 VGPR for batch_wide and 21 for batch_recent with zero scratch. Argument structures occupy 32 and 96 bytes.
- For n=1…7 every arm still screens the 65,536 common rows in 1-bit form, reranks in Q8, adds rank bases 0, 21856 and 43712, then decodes with draft_map. P5 also uses this mapping for n=8…10 with its original direct Q8 projection. For n=8…10 only, P10…14 add rank bases 0, 87392 and 174784 before using lexical_map. The large storage is built in that order. P11, P12 and P13 score 98,272, 163,840 and 262,144 rows respectively. The complement is sorted by token ID and striped across ranks. P10 and P14 add up to 64 private rare entries per rank per chat.
- The full-size head needs 204 MiB extra per device in this screening binary, including P5. The host pool costs 2,560 bytes per rank. Logit staging has 30×87,392 slots for at most 10×87,392 live scores. Selection writes 192 slots per row. In the dynamic path these are 176 common and 16 private, with a synchronization barrier before the final reduction. The staged weight and scale offsets match the direct Q8 path. The row selector uses the original lane ID for compacted batches.
- P14 samples only the last 4,096 prompt tokens. P10 additionally feeds depth-zero target tokens and committed draft tokens. Rejected proposals are excluded. Existing words do not refresh their ring position. The host resets each lane on its first prefill slice and waits for submitted GPU work before mutating entries again. The fixture prefix is copied into each physical lane. This build omits M5N_COW, so shared_rows is zero.
- map.cpp uses extracted host logic and the real 65K map. All 262,144 positions and 6,094,752 candidate decodes over 60 policy/width cases passed. Tests covered ten-lane isolation, wrap, partial reset, duplicate suppression, prompt truncation and two negative bounds cases. top2.py independently checked 150 score-selection cases against direct ranking, including ties, same-lane winners across slabs, sparse private pools and invalid IDs. Ties in expanded drafts use encoded order, which can differ from raw token ID order.

## Measured output replay

Each paired value is the median of two replays of ten 250K sessions with 256-token outputs. Rate counts 255 timed tokens per session. Visible rate excludes THINK. The last column credits acceptance by scaling ten-active step time to the control token yield using sums over rounds with all ten active.

| Format | Policy | Median | Slowest | Visible | Ten-active tok/chat/rd | Ten-active draft ms | Saved ms/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 | 5 | 89.0525 | 87.9053 | 14.8419 | 1.5399 | 0.9782 | 0 |
| Q8 | 10 | 89.7837 | 88.8830 | 15.0688 | 1.5744 | 1.0097 | 0.1636 |
| Q8 | 11 | 89.7904 | 88.8673 | 15.0196 | 1.5698 | 1.0892 | 0.0915 |
| Q8 | 12 | 88.9945 | 87.7769 | 14.8497 | 1.5994 | 1.2432 | −0.0800 |
| Q8 | 13 | 87.7910 | 86.4216 | 14.6315 | 1.5968 | 1.4944 | −0.2163 |
| Q8 | 14 | 89.7852 | 88.8106 | 14.9495 | 1.5636 | 1.0090 | 0.1164 |
| INT8 | 5 | 93.4078 | 92.6806 | 16.9723 | 1.5483 | 0.9858 | 0 |
| INT8 | 10 | 94.8357 | 92.8690 | 17.1557 | 1.5847 | 1.0120 | 0.2092 |
| INT8 | 11 | 93.2479 | 92.3599 | 16.7732 | 1.5636 | 1.0896 | −0.0210 |
| INT8 | 12 | 92.5057 | 91.2941 | 16.6591 | 1.5563 | 1.2325 | −0.1895 |
| INT8 | 13 | 91.7453 | 90.1796 | 16.5836 | 1.5832 | 1.4964 | −0.3998 |
| INT8 | 14 | 94.3323 | 92.0133 | 17.0484 | 1.5747 | 1.0297 | 0.0772 |

All 4,007 rounds and 39,086 lane steps reconcile with their acceptance counts, K histograms, tries, hits and elapsed times within 0.000496 ms. All 30,720 Q8 speed tokens match the reference and 30,715 of 30,720 INT8 speed tokens match the prior INT8 control. One full-vocabulary INT8 repetition changed lane 4 positions 252…256 at M7 versus M11, crossing the existing M9 exchange cutoff. Both P10 recall arms scored 3/3 on all ten visible answers, each exactly matching the previous control token stream, with Q8 lengths 366 and INT8 lengths 560. Other expansion policies had no recall arms.

The forward-only ABBA probes gave M20/M30 wall times of 16.455365/22.357365 ms Q8 and 15.463755/20.768250 ms INT8. Their Q8 oracle differences were 0/0 and 9/18 respectively, as previously observed. Every rank at both widths showed the stacked selector, packed score and full chunk kernels at the expected counts. These probes exclude the draft. The ten-active measurements above capture the added head cost and acceptance.

All 26 cohorts showed zero pauses. The 2,166 telemetry samples peaked at 28.580738 GiB per card and 77/68 °C junction/HBM. The 175 W / 1140 MHz monitor checks UE/DE on each sample and completed with zero release errors. The host guard uses 88/78 °C junction and 71/64 °C HBM. Speed outputs all used 32-row chunks. Evidence is in build.log, map.log, top2.log, wave.log, tail.log, recall.log and inputs.sha256.
