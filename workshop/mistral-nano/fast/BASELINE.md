# A · Q8 diagnostic baseline

MEASURED on one shared document. Private copies use distinct questions. 8K, 250K and 1M label 8,192, 249,984 and 1,047,552 prefix tokens. The first generated token is excluded from all timing. Speed includes hidden reasoning, with visible counts listed separately. Every decode below has 256 generated tokens. These results diagnose the original server behaviour. The visible-answer suite is recorded separately.

The tokens per round, required tokens, speed, rank gaps and growth are DERIVED from MEASURED wall times and token counts. A thermal wait remains in the wall time. Draft includes the cost of updating the draft cache. The host column includes waits. Required tokens are computed at the median round time for the lower and upper goals.

| Prefix | Chats | Task | Max draft | tok/s med | tok/s min | Visible by chat | Tokens/round | Required | Draft ms | Verify ms | Host ms | Pause ms |
|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 8192 | 1 | prose | 0 | 169.08 | 169.08 | 0 | 1.000 | 1.30–1.66 | 0.000 | 5.910 | 0.004 | 0 |
| 8192 | 1 | prose | 2 | 214.01 | 214.01 | 0 | 1.875 | 1.93–2.45 | 0.553 | 8.167 | 0.041 | 0 |
| 8192 | 1 | code | 0 | 166.52 | 166.52 | 0 | 1.000 | 1.80–2.28 | 0.000 | 6.000 | 0.005 | 0 |
| 8192 | 1 | code | 2 | 201.27 | 201.27 | 0 | 1.848 | 2.75–3.49 | 0.599 | 8.529 | 0.053 | 0 |
| 8192 | 1 | edit | 0 | 165.38 | 165.38 | 0 | 1.000 | 2.42–3.02 | 0.000 | 6.041 | 0.006 | 0 |
| 8192 | 1 | edit | 2 | 215.07 | 215.07 | 0 | 2.107 | 3.92–4.90 | 0.640 | 9.119 | 0.040 | 0 |
| 8192 | 2 | prose | 0 | 121.93 | 121.93 | 0/0 | 1.000 | 1.56–1.97 | 0.000 | 8.197 | 0.005 | 0 |
| 8192 | 2 | prose | 2 | 167.39 | 163.46 | 0/0 | 1.849 | 2.10–2.65 | 0.752 | 10.250 | 0.045 | 0 |
| 8192 | 2 | code | 0 | 119.40 | 119.40 | 0/0 | 1.000 | 2.01–2.51 | 0.000 | 8.369 | 0.006 | 0 |
| 8192 | 2 | code | 2 | 177.67 | 171.41 | 0/0 | 1.958 | 2.64–3.30 | 0.743 | 10.221 | 0.051 | 0 |
| 8192 | 2 | edit | 0 | 120.36 | 120.35 | 0/0 | 1.000 | 2.49–3.32 | 0.000 | 8.304 | 0.005 | 0 |
| 8192 | 2 | edit | 2 | 161.23 | 152.54 | 0/0 | 1.753 | 3.26–4.35 | 0.711 | 10.111 | 0.047 | 0 |
| 8192 | 4 | prose | 0 | 105.87 | 105.86 | 0/0/0/0 | 1.000 | 1.51–1.75 | 0.000 | 9.439 | 0.007 | 0 |
| 8192 | 4 | prose | 2 | 135.20 | 133.49 | 0/0/0/0 | 1.753 | 2.07–2.40 | 0.966 | 11.929 | 0.069 | 0 |
| 8192 | 4 | code | 0 | 104.83 | 104.83 | 0/0/0/0 | 1.000 | 1.91–1.91 | 0.000 | 9.533 | 0.007 | 0 |
| 8192 | 4 | code | 2 | 134.48 | 131.08 | 0/0/0/0 | 1.747 | 2.60–2.60 | 0.914 | 12.010 | 0.068 | 0 |
| 8192 | 4 | edit | 0 | 103.78 | 103.78 | 0/0/0/0 | 1.000 | 2.31–3.08 | 0.000 | 9.629 | 0.007 | 0 |
| 8192 | 4 | edit | 2 | 130.27 | 125.18 | 0/0/0/0 | 1.678 | 3.09–4.12 | 0.857 | 11.950 | 0.072 | 0 |
| 249984 | 1 | prose | 0 | 141.98 | 141.98 | 0 | 1.000 | 1.55–1.97 | 0.000 | 7.037 | 0.006 | 0 |
| 249984 | 1 | prose | 2 | 191.84 | 191.84 | 0 | 1.848 | 2.12–2.70 | 0.599 | 8.985 | 0.048 | 0 |
| 249984 | 1 | code | 0 | 141.77 | 141.77 | 0 | 1.000 | 2.12–2.68 | 0.000 | 7.048 | 0.005 | 0 |
| 249984 | 1 | code | 2 | 210.55 | 210.55 | 0 | 2.125 | 3.03–3.84 | 0.650 | 9.348 | 0.095 | 0 |
| 249984 | 1 | edit | 0 | 142.54 | 142.54 | 0 | 1.000 | 2.81–3.51 | 0.000 | 7.011 | 0.004 | 0 |
| 249984 | 1 | edit | 2 | 206.15 | 206.15 | 0 | 2.090 | 4.06–5.07 | 0.670 | 9.409 | 0.060 | 0 |
| 249984 | 2 | prose | 0 | 117.83 | 117.83 | 0/0 | 1.000 | 1.61–2.04 | 0.000 | 8.481 | 0.006 | 0 |
| 249984 | 2 | prose | 2 | 162.98 | 161.21 | 0/0 | 1.848 | 2.15–2.72 | 0.773 | 10.511 | 0.055 | 0 |
| 249984 | 2 | code | 0 | 117.44 | 117.44 | 0/0 | 1.000 | 2.04–2.55 | 0.000 | 8.511 | 0.004 | 0 |
| 249984 | 2 | code | 2 | 173.22 | 171.45 | 0/0 | 2.048 | 2.84–3.55 | 0.823 | 10.950 | 0.053 | 0 |
| 249984 | 2 | edit | 0 | 117.79 | 117.79 | 0/0 | 1.000 | 2.55–3.40 | 0.000 | 8.484 | 0.005 | 0 |
| 249984 | 2 | edit | 2 | 176.22 | 173.99 | 0/0 | 2.074 | 3.53–4.71 | 0.823 | 10.886 | 0.058 | 0 |
| 249984 | 4 | prose | 0 | 100.85 | 100.84 | 0/0/0/0 | 1.000 | 1.59–1.83 | 0.000 | 9.908 | 0.008 | 0 |
| 249984 | 4 | prose | 2 | 131.90 | 126.17 | 0/0/0/0 | 1.724 | 2.09–2.42 | 0.988 | 12.005 | 0.074 | 0 |
| 249984 | 4 | code | 0 | 100.94 | 100.93 | 0/0/0/0 | 1.000 | 1.98–1.98 | 0.000 | 9.901 | 0.006 | 0 |
| 249984 | 4 | code | 2 | 142.44 | 134.63 | 0/0/0/0 | 2.001 | 2.81–2.81 | 1.119 | 12.850 | 0.077 | 0 |
| 249984 | 4 | edit | 0 | 101.79 | 101.78 | 0/0/0/0 | 1.000 | 2.36–3.14 | 0.000 | 9.819 | 0.006 | 0 |
| 249984 | 4 | edit | 2 | 109.56 | 104.59 | 0/0/0/0 | 1.962 | 4.30–5.73 | 1.098 | 12.725 | 4.083 | 522 |
| 1047552 | 1 | prose | 0 | 113.06 | 113.06 | 256 | 1.000 | 1.95–2.48 | 0.000 | 8.840 | 0.005 | 0 |
| 1047552 | 1 | prose | 2 | 130.68 | 130.68 | 256 | 1.483 | 2.50–3.18 | 0.545 | 10.757 | 0.044 | 0 |
| 1047552 | 1 | code | 0 | 112.23 | 112.23 | 0 | 1.000 | 2.67–3.39 | 0.000 | 8.904 | 0.006 | 0 |
| 1047552 | 1 | code | 2 | 160.68 | 160.68 | 0 | 1.947 | 3.63–4.60 | 0.650 | 11.415 | 0.050 | 0 |
| 1047552 | 1 | edit | 0 | 112.26 | 112.26 | 0 | 1.000 | 3.56–4.45 | 0.000 | 8.902 | 0.005 | 0 |
| 1047552 | 1 | edit | 2 | 154.74 | 154.74 | 0 | 1.875 | 4.85–6.06 | 0.651 | 11.414 | 0.051 | 0 |
| 1047552 | 2 | prose | 0 | 92.16 | 92.16 | 256/256 | 1.000 | 2.06–2.60 | 0.000 | 10.845 | 0.005 | 0 |
| 1047552 | 2 | prose | 2 | 118.33 | 117.39 | 256/256 | 1.599 | 2.57–3.24 | 0.735 | 12.727 | 0.050 | 0 |
| 1047552 | 2 | code | 0 | 90.95 | 90.94 | 0/0 | 1.000 | 2.64–3.30 | 0.000 | 10.989 | 0.006 | 0 |
| 1047552 | 2 | code | 2 | 142.32 | 139.18 | 0/0 | 2.017 | 3.40–4.25 | 0.834 | 13.284 | 0.055 | 0 |
| 1047552 | 2 | edit | 0 | 91.91 | 91.91 | 0/0 | 1.000 | 3.26–4.35 | 0.000 | 10.875 | 0.005 | 0 |
| 1047552 | 2 | edit | 2 | 134.15 | 133.37 | 0/0 | 1.848 | 4.13–5.51 | 0.772 | 12.954 | 0.049 | 0 |

## Fixed teacher-forced continuation

| Chats | Rows | 8K ms | 250K ms | 1M ms | Max growth |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 5.9177 | 7.0972 | 9.0203 | 52.43% |
| 1 | 2 | 8.3847 | 8.8063 | 11.0760 | 32.10% |
| 1 | 3 | 9.2864 | 9.5791 | 11.9136 | 28.29% |
| 1 | 4 | 10.0013 | 10.4449 | 13.0801 | 30.78% |
| 1 | 5 | 10.7770 | 11.3001 | 14.0452 | 30.33% |
| 1 | 6 | 11.4709 | 11.9947 | 14.9407 | 30.25% |
| 1 | 7 | 11.9899 | 12.5585 | 15.6073 | 30.17% |
| 1 | 8 | 12.9622 | 13.6018 | 16.7420 | 29.16% |
| 1 | 9 | 13.0444 | 13.7829 | 17.1703 | 31.63% |
| 1 | 10 | 13.7670 | 14.4698 | 17.8142 | 29.40% |
| 1 | 11 | 14.4591 | 15.2810 | 18.7400 | 29.61% |
| 1 | 12 | 15.1720 | 16.0862 | 19.5490 | 28.85% |
| 1 | 14 | 16.4468 | 17.3837 | 21.0234 | 27.83% |
| 1 | 16 | 17.9055 | 18.8415 | 22.6146 | 26.30% |
| 1 | 18 | 19.7993 | 20.8273 | 24.8279 | 25.40% |
| 1 | 20 | 21.2645 | 22.3359 | 26.5261 | 24.74% |
| 1 | 22 | 23.3812 | 24.5243 | 28.9201 | 23.69% |
| 1 | 24 | 24.0641 | 25.3111 | 29.8947 | 24.23% |
| 1 | 30 | 28.9135 | 30.3680 | 35.5330 | 22.89% |
| 2 | 2 | 8.0030 | 8.2036 | 10.6691 | 33.31% |
| 2 | 3 | 9.2549 | 9.5784 | 11.9495 | 29.12% |
| 2 | 4 | 9.1575 | 9.4336 | 11.9607 | 30.61% |
| 2 | 5 | 10.4714 | 10.7205 | 13.4244 | 28.20% |
| 2 | 6 | 10.3754 | 10.6018 | 13.3810 | 28.97% |
| 2 | 7 | 11.5594 | 12.0138 | 15.1603 | 31.15% |
| 2 | 8 | 11.5261 | 12.1089 | 15.3602 | 33.26% |
| 2 | 9 | 12.4712 | 13.0957 | 16.4080 | 31.57% |
| 2 | 10 | 12.0342 | 12.7031 | 16.1050 | 33.83% |
| 2 | 11 | 13.6376 | 14.3888 | 17.7658 | 30.27% |
| 2 | 12 | 13.1283 | 13.8992 | 17.3775 | 32.37% |
| 2 | 13 | 14.6496 | 15.5180 | 18.9779 | 29.55% |
| 2 | 14 | 14.0199 | 14.9579 | 18.6989 | 33.37% |
| 2 | 15 | 15.6220 | 16.6008 | 20.3529 | 30.28% |
| 2 | 16 | 15.2023 | 16.1212 | 19.8953 | 30.87% |
| 4 | 4 | 8.6916 | 8.9895 | — | 3.43% |
| 4 | 6 | 10.2357 | 10.5924 | — | 3.48% |
| 4 | 8 | 10.9618 | 11.2389 | — | 2.53% |
| 4 | 10 | 11.6314 | 11.9616 | — | 2.84% |
| 4 | 12 | 11.9153 | 12.2926 | — | 3.17% |
| 4 | 14 | 13.6014 | 14.5129 | — | 6.70% |
| 4 | 16 | 13.9553 | 14.8337 | — | 6.29% |
| 4 | 18 | 16.1537 | 17.1298 | — | 6.04% |
| 4 | 20 | 16.2956 | 17.3034 | — | 6.18% |
| 4 | 22 | 18.9534 | 20.1178 | — | 6.14% |
| 4 | 24 | 18.3275 | 19.5567 | — | 6.71% |

## Recall on the original questions

| Prefix | Chats | Index | Draft | Correct out of three by chat |
|---:|---:|---|---:|---|
| 249984 | 1 | stacked | 0 | 2 |
| 249984 | 1 | stacked | 2 | 2 |
| 249984 | 2 | stacked | 0 | 2 / 2 |
| 249984 | 2 | stacked | 2 | 2 / 2 |
| 249984 | 4 | stacked | 0 | 2 / 2 / 3 / 3 |
| 249984 | 4 | stacked | 2 | 2 / 2 / 3 / 3 |
| 1047552 | 1 | stacked | 0 | 3 |
| 1047552 | 1 | stacked | 2 | 3 |
| 1047552 | 2 | stacked | 0 | 3 / 2 |
| 1047552 | 2 | stacked | 2 | 3 / 2 |
| 1047552 | 2 | exact | 0 | 3 / 3 |

## Evidence

The single checkpoint chain was read with the original stacked policy. The exact comparison applies exact selection to the entire question and every decoded row after restoring that same document.

Full vocabulary across four independent 160-token lanes, scalar control and three concurrent widths.

249984-q8w1.f32 top1=639/640 mean_KL=0.0013058222 peak_KL=0.0311933704 max_abs=7.55214548 PASS
249984-q8w2.f32 top1=639/640 mean_KL=0.0013058222 peak_KL=0.0311933704 max_abs=7.55214548 PASS
249984-q8w3.f32 top1=639/640 mean_KL=0.0013058222 peak_KL=0.0311933704 max_abs=7.55214548 PASS

See baseline.log, baseline.jsonl, baseline.json, report-a.log, baseline.sha256, bench-a.sources, capture-a.log and mri-baseline. Three forward splits exceeded the 0.10-logit review threshold. The reverse check is separate in reconcile/paired.log.

## Budget and layer reuse

MEASURED in a separate Q8 load on the same saved prefix. All named facts are the original questions. Quote uses different wording as a diagnostic only. The block budget applies to both the question and its response. Fresh selects on every layer. The exact path scans every position for each sparse layer on these new rows.

| Prefix | Questions | Selection | Correct out of three by copy |
|---:|---|---|---|
| 249984 | facts | exact | 3 / 3 / 3 / 3 |
| 249984 | quote | exact | 3 / 3 / 3 / 3 |
| 249984 | facts | current | 2 / 2 / 3 / 3 |
| 249984 | quote | current | 3 / 2 / 3 / 3 |
| 249984 | facts | double | 3 / 2 / 3 / 3 |
| 249984 | facts | quad | 3 / 2 / 3 / 3 |
| 249984 | quote | quad | 3 / 3 / 3 / 3 |
| 249984 | facts | eight | 3 / 3 / 3 / 3 |
| 249984 | facts | fresh | 3 / 2 / 3 / 3 |
| 249984 | quote | fresh | 3 / 2 / 3 / 3 |
| 249984 | facts | doublefresh | 3 / 2 / 3 / 3 |
| 249984 | facts | quadfresh | 3 / 2 / 3 / 3 |
| 249984 | quote | quadfresh | 3 / 3 / 3 / 3 |
| 249984 | facts | eightfresh | 3 / 3 / 3 / 3 |
| 1047552 | facts | exact | 3 / 3 |
| 1047552 | quote | exact | 3 / 3 |
| 1047552 | facts | current | 3 / 2 |
| 1047552 | quote | current | 3 / 3 |
| 1047552 | facts | double | 3 / 2 |
| 1047552 | facts | quad | 3 / 2 |
| 1047552 | quote | quad | 3 / 3 |
| 1047552 | facts | eight | 3 / 3 |
| 1047552 | facts | fresh | 3 / 2 |
| 1047552 | quote | fresh | 3 / 2 |
| 1047552 | facts | doublefresh | 3 / 2 |
| 1047552 | facts | quadfresh | 3 / 2 |
| 1047552 | quote | quadfresh | 3 / 3 |
| 1047552 | facts | eightfresh | 3 / 2 |

Current, double, quad and eight use 2,048, 4,096, 8,192 and 16,384 blocks. Wide budgets here run a diagnostic selector one row at a time. Only the exact path and 16,384 blocks with reuse pass all original questions at both lengths. The latter must still pass quality and timing.

Across the full baseline suite 42 of 51 drafted continuations matched every raw token. In the nine remaining lanes, replay matched the raw continuation and both rankings put the same two choices first and second in opposite order. Both gaps were below 0.25 logits. See reconcile/paired.log. Forced empty reasoning on the supplementary answer prompts sometimes produced EOS before 256 tokens. Those prompts are excluded from speed decisions. See report-r.log, controls.json, controls.sha256, controls.jsonl and mri-controls.
