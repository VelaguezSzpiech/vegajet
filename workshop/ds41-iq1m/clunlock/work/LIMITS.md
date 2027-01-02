# Physical limits, DeepSeek V4.1 Flash 1214 IQ1_S on three MI50 (clunlock, 2026-12-24)
Labels: MEASURED (source), DERIVED (arithmetic below), ESTIMATE.

## Constants
| constant | value | label, source |
|---|---:|---|
| HBM2 read, one card | 842 GB/s (840 to 862 in different probes) | MEASURED, gate hw spec bw_hbm_gbs; COMMON UPDATE 41 |
| FP32 multiply-add | 6.62 T/s per card (60 CU x 64 lanes x 1.725 GHz) | DERIVED; UPDATE 50 measured 1.07 cycles per instruction |
| LDS read, one CU | 2.1 cycles linear b32, 4.1 random b32 per 64 lanes | MEASURED UPDATE 50 |
| peer write | 12.98 GB/s between the x16 cards, 6.85 with card 1 (x8) | MEASURED MEASURED_LESSONS; link widths confirmed in sysfs (<pci-43> is x8 Gen3) |
| host RAM to card | 14 / 7 / 14 GB/s | MEASURED COMMON UPDATE 11 |
| start and tail of one launch | 5 to 8 us | MEASURED attn, UPDATE 63; 5 used |
| dependent stages per layer | 11 (hc, q_a, q_b, csa, o_a, o_b, hc, router, gate/up, down, collect) | DERIVED from the chain code |
| bytes per layer, rank 0, without experts | 52.6 MB (Q5_K 35.0 split by 3; q_a/kv 9.7, router 3.9, HC 3.9 not split) | DERIVED from the GGUF header |
| bytes of one expert on one card | 2.12 MB mean over the 40 layers | DERIVED from the GGUF header |
| head | 151.7 MB per card | DERIVED |
| weights per row and layer, one card | 60 M dense + 71 M experts = 131 M | DERIVED |

## Floors
| | bytes from HBM | multiply-adds in FP32 | PCIe, 4 crossings of 20 KB per row and layer at x8 | launches 11 x 5 us | floor | today |
|---|---:|---:|---:|---:|---:|---:|
| one row | 3.28 ms (2.7 if q_a, router and HC were spread over the cards) | 0.79 | 0.48 | 2.2 | **about 6.0 ms = 168 tok/s** | 13.87 ms (MEASURED staging 81e9bdae, position 16) |
| six rows, 22 distinct experts | 4.9 ms (6.3 when each row reads its experts itself) | 4.7 (overlaps the reads only in part) | 2.9 | 2.2 | **about 10 to 11 ms** | 37 to 38.6 ms |
| DSpark loop, code | six-row floor + draft 1.78 + head 0.38 (MEASURED) | | | | **about 13 ms = 360 tok/s at 4.74 accepted** | loop not joined |
| prefill, long passes | all 384 experts once per pass: 39 ms per pass on the cards, plus 9.41 GiB from RAM: 0.48 s per pass on the x8 card | 0.79 ms per token | 0.48 ms per token | negligible | **about 0.8 to 1.3 ms per token = 800 to 1,200 tok/s from passes of 1,024 on; at 256 tokens RAM alone costs 1.9 ms per token** | 14.6 ms per token |

Floor = bytes + PCIe + launches; multiply-adds are listed because they can overlap the reads. All DERIVED.
Not reachable by better kernels alone: the serial chain (2.2 ms) and the x8 link (0.5 to 2.9 ms).

## What the floors say
1. One row: 7.9 ms above the floor. The reads would take 3.3 ms; kernels run at 25 to 40 % of the read bandwidth.
2. Six rows: 27 ms above the floor. The time is instructions per weight and row, not bytes: decoding IQ1_S/Q1_0/Q5_K.
3. Prefill is an instruction problem first (0.79 ms of FMA against 14.6), then a PCIe problem.
