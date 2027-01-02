# hy41-gate-beside: attention core in the shadow of the gate matrix
Dependencies of one attention half: x -> q_a, kv_a, gate, index_k; q_a, kv_a -> norm -> q_b -> k_b -> core -> values(lat, gate) -> out; index_k -> index_store (used by later steps only).
`gate` is 72 % (window) of the first launch's bytes and nobody needs it before `values`. The core waits on latency and L2, not on the HBM.
Launches on one queue never overlap here (flow pair1, 0 %), so the overlap has to come from one launch with independent groups (mixpair1: 444 of 376 us claimed).
Before: [q_a kv_a gate (ik)] 29.3/19.9, core 9.6/9.2 (27.3 at position 1000), index_store 0/21. After: [q_a kv_a (ik)] 8.9/9.4, [core | index_store | gate] 23.6/13.4 plus interference 1.0/2.5 (ESTIMATE).
Difference to the refuted fusions (oneattn, fold1): no group waits. Tiles count down per head group; the last one folds and everyone else has left.
Core kernel: 256 threads. Four heads per group, a wave per head; 16 positions are read ONCE into LDS for the four heads (the slice kernel read them once per head). 16 scores reduced together: 4 exchange steps instead of 16 wave sums. Up to 4 position blocks per group, sums rescaled by exp(max - new max).
index_store: weights stored transposed (128x128, 1.5 MB per card for 12 layers), so a lane reads whole lines; same order of operations, same bits.
Long context (not booked in step_us_saved): 27.3 -> about 0 beyond the launch, 30*(29.3+27.3-33.5) + 12*(...) = about 1280 us.

## After the first card run (beside3, 12-25 03:05, one card, real weights, us per layer pair)
MEASURED before to beside: window 36.89 to 35.16 (position 14), 54.66 to 44.68 (1200); sparse 45.70 to 25.76 (14). Forecast missed for window layers: the gate as its own launch costs 4 us, and the core slows it by 10 us at 512 positions.
Index values differed in the last bits once a key closes: simd::expf1 is the native exponential on the card and the full one in the CPU emulator. The store role now uses expf like the plain kernel.
New arm `alone`: gate stays in the first launch, new core (and index_store) as one launch of its own.
