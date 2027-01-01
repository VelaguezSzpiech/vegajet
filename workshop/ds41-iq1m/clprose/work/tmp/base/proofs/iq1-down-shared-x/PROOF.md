# iq1-down-shared-x: REFUTED (no speed claim, nothing dispatched)

Idea: the four waves of a group of the six-row IQ1_S Down read the same activations. Read them once per group into local memory.

## Counts per launch
IRONGATE SIMULATOR, frozen copy 032ab6006bd540e6, not calibrated for this kernel. 22 real experts, 36 rows, layer 4. 1,280 waves (balanced: 360 groups, 1,440 waves; its column is also divided by 1,280).

| | current | activation reads removed (wrong values) | one read per group | same, 40 registers declared (simulator only) |
|---|---|---|---|---|
| vector loads per wave | 632 | 416 | 442 | 442 |
| of these activations | 216 | 0 | 26 | 26 |
| first-level cache MB | 368 | 85 | 120 | 120 |
| second-level cache MB | 97.5 | 19.3 | 56.7 | 57.6 |
| card memory MB | 17.1 | 17.1 | 17.2 | 17.2 |
| local memory us per CU | 88.3 | 88.3 | 134.7 | 134.7 |
| wait for memory us per wave | 28.8 | 22.2 | 11.9 | 11.7 |
| registers / waves per SIMD | 40 / 6 | 32 / 7 | 56 / 4 | 40 / 6 |
| forecast us | 129.2 | 126.7 | 192.6 | 182.2 |

Activations are 34 % of the loads, 77 % of the first-level and 80 % of the second-level traffic, but they cost little time: they hit the caches and overlap with other work.

## Cause of the refutation
1. Removing every activation read forecasts 2.5 us per launch (65 us per step of 26 layers). Card, older kernel v9, reads of the single rows only removed: 151.39 -> 141.75 us (xdown/work/cards/v9-c.log, noact-v9-c.log). This is a limit without the cost of sharing.
2. Reading them back from local memory adds 46 us of local-memory service per CU.
3. The build without spills needs 53 registers (56 allocated): 4 waves instead of 6. With a 40-register limit it spills 11, with 48 it spills 2. Even with 40 registers declared, the forecast is 53 us slower.
4. An earlier kernel with a shared activation cache (iq-m6-f32v4) measured 217 us on the card. It differs in other ways too, so this only supports the result.

## Bits
Simulator, whole Down output, add 0 and 1: bit-identical to the current kernel on layers 4, 7, 20 and 30. Layers 0 and 9 have no IQ1_S Down (Q1_0 and IQ2_XXS), so they cannot test this kernel. The default object with the patch is byte-identical (948b66062d68).

## Limits of the simulator
Address cost `ta` is 4 cycles by default. Card values marked * were measured with 38 rows, the simulator used 36.

| kernel | ta 4 | ta 8 | ta 12 | card us |
|---|---|---|---|---|
| current (v11) | 129.0 | 133.8 | 152.1 | 134.3 |
| offsets | 109.7 | 128.9 | 148.7 | 136.3 |
| v9 | 141.1 | 145.4 | 161.5 | 151.4* |
| v9 without single-row activation reads | 139.6 | 142.4 | 150.8 | 141.8* |
| v12 | 168.9 | 171.1 | 176.7 | 236* |
| v13 | 126.7 | 136.3 | 156.6 | 185.0* |

No value fits all. Less local-memory service (offsets) did not help on the card, so local memory is not proven to be the limit.

Patch of the prototype: shared.patch (VJ_DOWN_X=2, VJ_W=4).
