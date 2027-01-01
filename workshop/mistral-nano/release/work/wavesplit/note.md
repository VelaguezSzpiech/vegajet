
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

The serving binary is in release/work/banked. The launcher retains release/work/production/sessions for existing cache files. From release/work/banked, run `python3 -B ../production/report.py pi.log` to read the test results. The RAM fixture was copied into ten distinct buffers with different questions. All ten cached traces matched raw across 640 tokens and 18 draft rejections. All requests reused at least 249,984 input tokens. Results below include full Pi client time in aggregate and visible rates. Median decode excludes prefill.

| Active | Turn 1 decode/chat | Turn 2 decode/chat | Turn 2 aggregate | Visible/chat | Read median/max ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 66.83 | 67.60 | 178.52 | 5.88 | 154.82 / 181.26 |
| 10 | 55.89 | 58.39 | 341.14 | 9.33 | 176.51 / 216.52 |

Eight return requests finished in 11.90 seconds alongside a 32,857-token uncached tool read. The reader finished in 38.08 seconds. Worst-card usage was 29.64 GiB. Maximum junction and HBM temperatures were 80 and 70 °C with zero pauses, UE or DE. The prior 57.66 tok/s ten-chat result is a separate run. Timing noise limits the comparison. The target of 100 decode tok/s/chat and sub-200 ms reads on every return remains open.
