# Four-block streaming layout — HYPOTHESIS, not a pass

`iron-rule ram-prove --model ds41_iq1m_tp3 --proposal p.json` returned HYPOTHESIS (sealed inputs verified). No kernel built. The conditional forecast 10175.77 -> 9855.77 us is a model delta only; the engine does not have this measured baseline. ESTIMATE 40 x 8 us = 320 us/step, rounding 2729.5 us x 0.25 x 9/20 to the nearest us/layer. The sensitive share is unknown, not a derived speedup. Sector requests can hit the same cached line. Do not relabel an assumption to pass the gate.

See `../dense-row1-occupancy/DESIGN.md` for bytes, instructions, launches, target and alternatives. The fixed-kernel diagnostic has no new layout and cannot directly measure the line-sensitive fraction. Need line service or equivalent measured evidence before repricing. Preserve 3/2/3 partitions, four-block alignment, exact lane order and multi-row compatibility. No duplicated weight image.
