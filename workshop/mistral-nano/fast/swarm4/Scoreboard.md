# Track 4 on 3 × MI50, 175 W and 1140 MHz

MEASURED in one warm three-card load. The ten private slots have copies of one 249,984-token document. Responses use distinct English tasks. The 8K supplement uses 8,160 tokens from that same document. The control restores the original packed kernels at a 32,768-block pitch. The teacher uses 640 forced tokens with the complete 262,144-token vocabulary.

## Direct answers

Wall rates include host and suffix work during decode. Each chat must write 256 visible tokens. Only 255 tokens contribute to the rate because the first is excluded. Each cell gives median / slowest per-chat tok/s. The aggregate is the harmonic mean of the three median rates. An incomplete workload has no rate.

Profile | Cached | C | Prose | Code | Edit | Aggregate
---|---:|---:|---:|---:|---:|---:
Golden Q8 | 249984 | 8 | 86.5 / 85.0 | 100.4 / 93.5 | 110.8 / 108.6 | 98.21
Staged Q8 | 249984 | 8 | 85.6 / 84.5 | 97.8 / 94.0 | 107.3 / 104.5 | 96.09
Golden Turbo | 249984 | 8 | 92.5 / 87.7 | 102.6 / 99.2 | 114.2 / 108.9 | 102.33
Staged Turbo | 249984 | 8 | 91.6 / 87.1 | 102.3 / 99.3 | 108.6 / 105.1 | 100.35
Staged Max | 249984 | 8 | 93.9 / 91.0 | 104.7 / 101.7 | 113.0 / 109.7 | 103.24
Golden Q8 | 249984 | 10 | 79.7 / 78.9 | 85.1 / 82.9 | 95.6 / 94.6 | 86.29
Staged Q8 | 249984 | 10 | 78.8 / 78.0 | 84.9 / 82.4 | 96.6 / 94.9 | 86.15
Golden Turbo | 249984 | 10 | 83.6 / 80.4 | 88.4 / 87.3 | 100.6 / 99.4 | 90.30
Staged Turbo | 249984 | 10 | 82.8 / 81.1 | 88.0 / 86.5 | 98.0 / 96.6 | 89.17
Staged Max | 249984 | 10 | 84.2 / 82.6 | 90.2 / 88.5 | 97.0 / 96.5 | 90.18
Golden Q8 | 8160 | 8 | 91.5 / 88.5 | 101.0 / 98.9 | 110.9 / 107.7 | 100.51
Staged Q8 | 8160 | 8 | 91.4 / 88.4 | 100.7 / 99.1 | 109.7 / 100.1 | 100.05
Staged Turbo | 8160 | 8 | 93.7 / 91.2 | 105.7 / 101.9 | 116.6 / 102.6 | 104.49
Staged Max | 8160 | 8 | 96.9 / 94.4 | 109.0 / 107.8 | 115.8 / 110.8 | 106.63
Golden Q8 | 8160 | 10 | 82.5 / 81.6 | 87.8 / 86.0 | 94.6 / 92.9 | 88.03
Staged Q8 | 8160 | 10 | 82.5 / 81.4 | 88.1 / 85.2 | 95.3 / 92.5 | 88.29
Staged Turbo | 8160 | 10 | 85.3 / 84.2 | 90.6 / 88.7 | 101.3 / 93.0 | 91.96
Staged Max | 8160 | 10 | 87.9 / 86.8 | 94.8 / 91.3 | 104.7 / 101.8 | 95.30

## Default and explicit opt-in reasoning

MEASURED. Coding and edit requests have a 732-token budget. Completed answers require EOS and nonempty visible output. The first pair counts all completions. Time-to-Answer is the mean wall time through EOS only for prompts completed by both, including the cached cohort prefill. Capped pairs have no exact completion time. Thought and visible throughput columns include all submitted requests through EOS or the cap. The speed figure uses each request’s visible count divided by that same duration.

Profile | Cached | C | Completed off → on | Pairs | Thought IDs off → on | First visible ms paired | Time-to-Answer ms paired | Visible/s off → on
---|---:|---:|---:|---:|---:|---:|---:|---:
Staged Q8 | 249984 | 8 | 0 → 5 | 0 | 731.0 → 483.6 | — | — | 0.0 → 16.0
Staged Q8 | 249984 | 10 | 0 → 6 | 0 | 731.0 → 492.8 | — | — | 0.0 → 12.9
Staged Q8 | 8160 | 8 | 4 → 7 | 4 | 558.5 → 372.6 | 4357 → 2593 | 5249 → 3396 | 12.4 → 28.6
Staged Q8 | 8160 | 10 | 4 → 9 | 4 | 593.0 → 319.8 | 5237 → 3009 | 6233 → 3877 | 8.4 → 28.0
Staged Turbo | 249984 | 8 | 0 → 4 | 0 | 714.6 → 471.9 | — | — | 2.3 → 19.9
Staged Turbo | 249984 | 10 | 1 → 5 | 1 | 701.7 → 495.4 | 7349 → 5823 | 8044 → 6586 | 3.2 → 15.4
Staged Turbo | 8160 | 8 | 3 → 7 | 3 | 603.2 → 337.2 | 4062 → 2809 | 4883 → 3630 | 10.2 → 29.2
Staged Turbo | 8160 | 10 | 4 → 9 | 4 | 605.5 → 310.9 | 5443 → 2827 | 6302 → 3774 | 8.3 → 27.6
Staged Max | 249984 | 8 | 3 → 6 | 3 | 631.6 → 425.9 | 5061 → 3204 | 5808 → 4119 | 8.8 → 24.4
Staged Max | 249984 | 10 | 4 → 8 | 4 | 629.2 → 414.9 | 6114 → 3633 | 7001 → 4736 | 7.8 → 21.5
Staged Max | 8160 | 8 | 3 → 7 | 3 | 644.4 → 320.8 | 4907 → 2961 | 5563 → 3844 | 9.2 → 32.3
Staged Max | 8160 | 10 | 3 → 9 | 3 | 657.1 → 340.2 | 6059 → 3455 | 6918 → 4485 | 6.4 → 27.3

## Target and transport checks

The parity column counts exact IDs against the same target without drafting. Q8 and Turbo use C10 prose at both lengths. Max uses all direct workloads, the .85 reasoning tasks and both C10 recall runs. The C8 facts are also compared with the first eight C10 raw replies. The native historical prompts have no raw pairs in this run.

Profile | Top-1 / 640 | KL | Widths | Recall off / on (C8 and C10) | Exact IDs | Failed checks
---|---:|---:|---|---|---|---
Golden Q8 | 638 | 0.00080019 | Reproduced original | — | — | None
Golden Turbo | 634 | 0.00174687 | Reproduced original | — | — | None
Staged Q8 | 638 | 0.00080019 | M10=M20=M30 | 24/24 of 24, 30/30 of 30 | 5120 / 5120 | concise_249984-C8, speed_249984-C8, concise_249984-C10, speed_249984-C10, native_249984-C10
Staged Turbo | 634 | 0.00174687 | M10=M20=M30 | 24/24 of 24, 30/30 of 30 | 5120 / 5120 | concise_249984-C8, speed_249984-C8, native_249984-C8, concise_249984-C10, speed_249984-C10, native_249984-C10
Staged Max | 626 | 0.00948109 | M10=M20=M30 | 24/24 of 24, 30/30 of 30 | 53846 / 53846 | concise_249984-C8, concise_249984-C10, speed_249984-C10

## Original historical prompt

Median generated tok/s per chat including hidden IDs. The two repeated runs show the host-inclusive decode rate and the device-only rate. This metric cannot be substituted for visible speed. One early stop invalidates an entire historical cohort.

Profile | Chats | Wall first / repeat | Device first / repeat | Shortest output | Visible IDs (median first / repeat)
---|---:|---:|---:|---:|---:
Golden Q8 | 8 | 99.9 / 100.0 | 100.5 / 100.5 | 256 | 35.5 / 35.5
Golden Q8 | 10 | 88.4 / 88.8 | 89.0 / 89.3 | 256 | 42.5 / 42.5
Golden Turbo | 8 | 104.0 / 104.0 | 104.5 / 104.5 | 256 | 52.0 / 52.0
Golden Turbo | 10 | 92.6 / 93.6 | 93.1 / 94.0 | 256 | 46.0 / 46.0
Staged Q8 | 8 | 100.3 / 100.3 | 101.6 / 101.5 | 256 | 35.5 / 35.5
Staged Q8 | 10 | 88.5 / 88.6 | 89.7 / 89.8 | 256 | 42.5 / 42.5
Staged Turbo | 8 | 103.3 / 103.6 | 104.8 / 105.1 | 256 | 33.0 / 33.0
Staged Turbo | 10 | 92.5 / 93.0 | 94.1 / 94.4 | 256 | 46.0 / 46.0
Staged Max | 8 | — | — | 146 | 26.5 / 26.5
Staged Max | 10 | — | — | 146 | 57.0 / 57.0

## Hardware and decision

The engine and heat guard recorded a maximum junction of 78 °C, HBM of 68 °C and VrMem1 of 120. The per-rank monitor samples independently.

Peak VRAM, junction and HBM on ranks 0–2 were 28.444 GiB and 77/66 °C, 28.409 GiB and 75/62 °C, 27.889 GiB and 76/67 °C. VrMem1 peaked at 120. Between-turn cooling took 794.86 s. Mid-turn pauses took 0 ms. RAS zero = True. Release took 125 ms.

Keep the golden Q8 and Turbo paths unchanged. Both staged profiles lost visible throughput at 8×250K. Max missed the 100 visible tok/s target. The original maximum-depth comparison is deliberately ineligible when a native request ends early. The protected golden hash set stays authoritative.

## Step costs for direct answers

Profile | Prefix | C | Task | IDs/round | Verify ms | Draft ms | Host ms | Required IDs/round for 100 tok/s
---|---:|---:|---|---:|---:|---:|---:|---:
Golden Q8 | 249984 | 8 | prose | 1.378 | 15.038 | 0.817 | 0.074 | 1.593
Staged Q8 | 249984 | 8 | prose | 1.386 | 15.168 | 0.817 | 0.202 | 1.619
Golden Turbo | 249984 | 8 | prose | 1.433 | 14.606 | 0.790 | 0.086 | 1.548
Staged Turbo | 249984 | 8 | prose | 1.433 | 14.632 | 0.792 | 0.214 | 1.564
Staged Max | 249984 | 8 | prose | 1.417 | 14.094 | 0.786 | 0.208 | 1.509
Staged Max | 249984 | 8 | code | 1.635 | 14.563 | 0.847 | 0.203 | 1.561
Staged Turbo | 249984 | 8 | code | 1.661 | 15.151 | 0.855 | 0.225 | 1.623
Golden Turbo | 249984 | 8 | code | 1.651 | 15.135 | 0.866 | 0.089 | 1.609
Staged Q8 | 249984 | 8 | code | 1.645 | 15.779 | 0.849 | 0.192 | 1.682
Golden Q8 | 249984 | 8 | code | 1.729 | 16.141 | 1.000 | 0.079 | 1.722
Golden Q8 | 249984 | 8 | edit | 1.903 | 15.990 | 1.113 | 0.079 | 1.718
Staged Q8 | 249984 | 8 | edit | 1.939 | 16.942 | 0.909 | 0.214 | 1.806
Golden Turbo | 249984 | 8 | edit | 1.759 | 14.389 | 0.938 | 0.079 | 1.541
Staged Turbo | 249984 | 8 | edit | 1.882 | 16.053 | 0.950 | 0.322 | 1.732
Staged Max | 249984 | 8 | edit | 1.771 | 14.517 | 0.899 | 0.262 | 1.568
Staged Max | 249984 | 10 | prose | 1.308 | 14.376 | 0.889 | 0.264 | 1.553
Staged Turbo | 249984 | 10 | prose | 1.314 | 14.792 | 0.870 | 0.213 | 1.587
Golden Turbo | 249984 | 10 | prose | 1.321 | 14.853 | 0.859 | 0.100 | 1.581
Staged Q8 | 249984 | 10 | prose | 1.314 | 15.587 | 0.886 | 0.210 | 1.668
Golden Q8 | 249984 | 10 | prose | 1.314 | 15.526 | 0.875 | 0.098 | 1.650
Golden Q8 | 249984 | 10 | code | 1.513 | 16.758 | 0.939 | 0.095 | 1.779
Staged Q8 | 249984 | 10 | code | 1.527 | 16.810 | 0.920 | 0.250 | 1.798
Golden Turbo | 249984 | 10 | code | 1.466 | 15.544 | 0.935 | 0.097 | 1.658
Staged Turbo | 249984 | 10 | code | 1.457 | 15.410 | 0.918 | 0.235 | 1.656
Staged Max | 249984 | 10 | code | 1.433 | 14.756 | 0.902 | 0.225 | 1.588
Staged Max | 249984 | 10 | edit | 1.453 | 13.943 | 0.807 | 0.226 | 1.498
Staged Turbo | 249984 | 10 | edit | 1.765 | 16.886 | 0.836 | 0.265 | 1.799
Golden Turbo | 249984 | 10 | edit | 1.777 | 16.557 | 1.026 | 0.089 | 1.767
Staged Q8 | 249984 | 10 | edit | 1.789 | 17.383 | 0.845 | 0.302 | 1.853
Golden Q8 | 249984 | 10 | edit | 1.835 | 18.035 | 1.042 | 0.108 | 1.919
Golden Q8 | 8160 | 8 | prose | 1.433 | 14.814 | 0.773 | 0.073 | 1.566
Staged Q8 | 8160 | 8 | prose | 1.433 | 14.817 | 0.773 | 0.078 | 1.567
Staged Turbo | 8160 | 8 | prose | 1.397 | 14.067 | 0.768 | 0.074 | 1.491
Staged Max | 8160 | 8 | prose | 1.371 | 13.317 | 0.754 | 0.076 | 1.415
Staged Max | 8160 | 8 | code | 1.635 | 14.082 | 0.833 | 0.083 | 1.500
Staged Turbo | 8160 | 8 | code | 1.656 | 14.754 | 0.831 | 0.075 | 1.566
Staged Q8 | 8160 | 8 | code | 1.645 | 15.423 | 0.835 | 0.078 | 1.634
Golden Q8 | 8160 | 8 | code | 1.656 | 15.459 | 0.854 | 0.074 | 1.639
Golden Q8 | 8160 | 8 | edit | 1.939 | 16.191 | 1.227 | 0.075 | 1.749
Staged Q8 | 8160 | 8 | edit | 1.733 | 14.815 | 0.892 | 0.086 | 1.579
Staged Turbo | 8160 | 8 | edit | 1.784 | 14.333 | 0.882 | 0.087 | 1.530
Staged Max | 8160 | 8 | edit | 1.651 | 13.318 | 0.858 | 0.081 | 1.426
Staged Max | 8160 | 10 | prose | 1.294 | 13.776 | 0.859 | 0.091 | 1.473
Staged Turbo | 8160 | 10 | prose | 1.298 | 14.260 | 0.859 | 0.091 | 1.521
Staged Q8 | 8160 | 10 | prose | 1.314 | 14.988 | 0.860 | 0.094 | 1.594
Golden Q8 | 8160 | 10 | prose | 1.314 | 14.979 | 0.859 | 0.086 | 1.592
Golden Q8 | 8160 | 10 | code | 1.541 | 16.507 | 0.955 | 0.095 | 1.756
Staged Q8 | 8160 | 10 | code | 1.496 | 15.989 | 0.901 | 0.092 | 1.698
Staged Turbo | 8160 | 10 | code | 1.445 | 14.950 | 0.900 | 0.091 | 1.594
Staged Max | 8160 | 10 | code | 1.453 | 14.326 | 0.906 | 0.096 | 1.533
Staged Max | 8160 | 10 | edit | 1.706 | 15.366 | 0.831 | 0.095 | 1.629
Staged Turbo | 8160 | 10 | edit | 1.729 | 16.069 | 0.887 | 0.095 | 1.705
Staged Q8 | 8160 | 10 | edit | 1.667 | 16.510 | 0.883 | 0.092 | 1.749
Golden Q8 | 8160 | 10 | edit | 1.678 | 16.564 | 1.068 | 0.094 | 1.773
