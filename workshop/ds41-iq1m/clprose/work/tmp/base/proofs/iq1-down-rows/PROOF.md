# iq1-down-rows: six-row IQ1_S Down with one output row per lane

Switch `downrows` (bit 30 of VJ_FLOW_OPT, off by default). Without it nothing changes.

## What changes
Old: a wave holds 4 output rows, its lanes split the 256 input columns. Every wave reads all activations into vector registers
and adds 32 lanes at the end. New: a wave holds 64 output rows, all lanes work on the same 8 columns.
- Activations are the same for all lanes: scalar loads, used directly by v_fma_mix_f32. No vector loads for them.
- The sum over the 32 column groups runs in one lane, as the same pairwise tree. No lane exchange.
- The grid table holds ready offsets into a dense table of 81 trit patterns x 2 signs, which spreads the reads over the banks.
- 80 strips of 64 rows on 60 units: a group takes one strip and one token pair of an extra strip. 16 waves, one group per unit.
- Tokens that share an expert share the decoded weights in pairs.

## Forecast (kernel simulator, frozen copy e33db385d28ee36e, same times with 81b9c7ea7d1414cb; layer 4, 22 experts, 36 rows). Written before the card run.
| | current | balanced (VJ_DOWN_EVEN) | rows |
|---|---|---|---|
| us per launch | 136.0 | 121.2 | 87.0 |
| address unit, us per compute unit | 84.8 | 85.0 | 46.4 |
| local memory, us per compute unit | 77.0 | 77.6 | 56.7 |
| arithmetic, us per SIMD | 64.8 | 69.0 | 44.4 |
| vector loads | 808,320 | 812,820 | 77,280 |
| card memory MB | 17.2 | 17.1 | 17.0 |

Card, current kernel: 134.3 us (MEASURED, offsets3). 134.3 - 87.0 = 47.3 us per launch, 1.23 ms per step of 26 layers if the forecast holds.
The simulator missed v12 and v13 by 13 to 16 %, both too fast. This kernel is of another kind than all calibrated ones.
Not in the model: card memory and level 2 are channels that switch every 4 KB; waves starting at the same offset of a 4 KB grid collide.
This kernel has another group count and read order, so the card can be slower than the forecast.

## Card (MEASURED, one card, clunlock/work/cards/rows1.log, 20 passes of 24 launches, all candidates in one load)
| layer | current | rows | saved, middle half | balanced |
|---|---|---|---|---|
| 4 | 135.09 | 87.45 | 47.59 [47.35, 47.84] | 127.50 |
| 7 | 135.05 | 87.89 | 47.13 [46.91, 47.46] | 127.44 |
| 20 | 135.07 | 87.67 | 47.49 [47.07, 47.75] | 127.49 |
| 30 | 135.06 | 87.61 | 47.43 [47.27, 47.88] | 127.48 |

Forecast 87.0. Bit-identical on the card, add 0 and 1. The balanced kernel was forecast at 120.8 and saves only 7.6 us.
47.4 us x 26 layers = 1.23 ms per six-row step, DERIVED. The whole step is not measured.

## Bits
clunlock/work/opus/full.log and same.log: whole Down output, add 0 and 1, against the current kernel, simulator run of the real object.
All checks were repeated with the simulator fixed on 25 December (UPDATE 124); the earlier log is void (full_void_before0440.log).
neg.log: the same probe rejects a kernel with wrong values, between two good ones and last.
Real experts of layers 4, 7, 20, 30. Nine random cases with experts of 512, 768 and 1024 inputs, one to six tokens per expert,
tokens in any order, some with fewer than six experts per token. Layers 0 and 9 have another Down format.

## Which launches take it
down_rows_fits() in core/ds41_iq1m_m6_step.hpp: six tokens, IQ1_S, widths 512/768/1024 on this card, at most six experts per token, a token
once per expert, packed slots, 18 to 36 rows. Every other phase keeps the old kernel: one to five tokens, width 256 (the new kernel would skip
such an expert without a word), small phases after a RAM miss. Below 18 rows the old kernel is as fast or faster in part of the shapes.
"DOWN_ROWS ran launches=N old kernel=M" counts both.

## Missing experts and mixed rows
clunlock/work/opus/sparse.log: real blocks, 1 to 36 experts with 1 to 6 rows, tokens with fewer or no experts, widths mixed, add 0 and 1,
compared with the current kernel. Engine test: test_iq_prefill_flow_m6 runs 40 layers with RAM misses and with experts of 256 and 768 inputs,
same tokens and states with the switch, both kernels used. test_iq_m6_step checks every rule of down_rows_fits().

## Not measured
Task tables in host memory (taskdirect): the one-card probe had them in card memory. Whole step: open, clmega.

## Build
40 VGPR, 100 SGPR, 58,640 bytes of local memory, no spills. Strict, hsaco and compiler gates pass.
