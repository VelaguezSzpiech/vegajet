# Measured lessons on three MI50s

Results from the cards. They outrank any formula. Conditions are DS4.1 at TP=3 unless stated. "Card test" means one card alone, which has mispredicted the full engine more than once.

## What limits raw decode
- Standard T3 raw decode: 66 tok/s, 15.2 ms per token (mean of 6 runs, 2026-12-21).
- T3 streaming reaches only 0.49–0.50 of memory bandwidth because unpacking the 3-bit format is compute-bound. FP8 reaches 0.78. The 2-bit streamer reaches 0.965.
- 2-bit experts gave 89 tok/s but **failed quality**: KL 0.228 and 84.7% same top token against T3. The loosest accepted limit is 0.035 and 96%.
- Fewer launches alone does not help: 240 fewer per token saved nothing.

## PCIe is slower than the card reports
The card's own sysfs link (16 GT/s x16) is the hop inside the board. The slot above it is Gen3: x16 for two cards, x8 for the third. Measured peer writes:

| Pair | GB/s |
|---|---:|
| The two x16 cards | 12.98 |
| Any pair with the x8 card | 6.84–6.88 |

Read the whole path up to the root port before trusting a link speed.

## Worked
| Change | Result |
|---|---|
| Kernel arguments in card memory, queue ring in host memory | −0.82 ms raw |
| Quantize an activation once into scratch, reuse it | 6.6× on the draft WoA kernel |
| At most 40 VGPRs (6 waves), wide loads issued before the first wait | 536 → 638 GB/s on gate/up |
| Push reduction tiles while the GEMV still runs | +9.8 µs, against +38.1 µs for a separate reduction kernel |
| Prebaked packet replay for the draft head | 255 → 74 packets, 6.88 → 3.81 ms |
| Post-only trunk + coalesced restore | small gain on all cases, exact output |
| Persistent engine with template reuse and wide loads | parity (66 tok/s); without them, 39 tok/s |

## Did not work
| Idea | Result | Why |
|---|---|---|
| More than 40 BAR0 reduction tiles | 34 → 44 ms per verify, though 1.55× faster in a card test | peer streams contend on the x8 link |
| Whole feed-forward in one launch | no gain | unpacking is the limit, and the code reached 30 KiB |
| One small kernel in its own 360-workgroup launch | +1.37 ms | dispenser overhead |
| Skipping experts on a fixed grid | +1.27 ms | empty slots still cost launch time |
| Lookahead (`GU_R`), paired 37-group GU | −2% each | |
| Fused shared-combine and MLA decode | −13.8 tok/s on repeated text | |
| `sol_csa_v2`, `sol_dual_v2` | 27.8 against 19.2 µs, 27.2 against 22.9 µs | predicted faster, measured slower |
| `fitq_shared_gu_v2` | slower, wrong output | |
| 40-layer packet compaction on top of RC2 | invalid argmax | |
| Cutting streaming kernels below about 240 waves | −10% to −24% | too few loads in flight |
| 40 waves per CU | 192 GB/s | use 5–6 waves per SIMD |
| Workgroups that spin on each other, with more than 60 groups | half the bandwidth | waiting groups hold the compute units |
| One workgroup per attention head, serial tails | 2× to 33× slower | |
| Queue ring in card memory | flat raw, −0.6 ms worse verify | |
| Re-quantizing activations in every workgroup | 0.30–0.72× | |
| 2-bit without a Hadamard rotation | gibberish | |

Older entries: [seed list](DEAD_ENDS_SEED.md). Machine-readable: `catalogs/NEGATIVE_EVIDENCE_DB.json` in the [Iron Rule](../../.agents/skills/vegajet-iron-rule/SKILL.md) tree.

## Adding a result
One row: change, measured number, reason if known. Include failures. State the baseline and whether it was the full engine or a card test.
