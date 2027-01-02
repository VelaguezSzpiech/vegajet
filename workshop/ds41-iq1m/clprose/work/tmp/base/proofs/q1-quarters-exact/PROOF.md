# All-token, full-precision Q1_0 quarter trees — offline screen

Iron Rule `ram-prove --model ds41_iq1m_tp3 --proposal p.json`: PROVED, modeled per-row 8354.639 → 8303.074 µs. This is a bound relative to the planar path, **not** a gain against the 30.269 ms nonplanar mega5-p16 arm.

Two-token groups need 26 reads on 21×36. This distinct layout shares a single weight load across all hitting tokens by holding just 32 columns of full tables per token (6×4×256×4 = 24576 B). Each of the four 32-column quarters yields one unscaled subtree. Preserve original eight-term sequential construction and combine `(q0+q1)+(q2+q3)` before scaling. Do not copy `q1_sh.hip`'s approximate pair or per-quarter scale. Keep final five-term GU reduction unchanged.

The 7 shared experts have multiplicities 6,4,3,3,2,2,2; 14 singletons remain. With one accumulator tile per lane, 42 shared chunks in 11 groups plus 6 singleton groups exceed the old 16-group descriptor. Repartitioning for 18 groups and 198 items still fits 3456 B. Sorted token unions per shared group are 6,6,4,3,6,3,2,4,2,2,2. Including singleton groups yields 46 token table builds per block versus 6 now, or 46×20×32×256×8 = 60.3M lane operations before lookup. Increasing to two accumulator tiles requires up to 36 live FP32 values (three subtrees × six tokens × two tiles) before addresses and temporaries.

MEASURED `experts/work/cards/q1_lut_v4.log` t1024_p36+odd: distinct GU 59.55 µs, shared 50.11 µs before sum. DERIVED 1,105,920 B per expert and 4,423,680 B partial writes. At the distinct probe's effective streaming rate, `(21+4)/(36+4) × 59.55 = 37.21875 µs`, optimistic saving 12.89125 × 24 = 309.39 µs before extra builds/barriers. No launch credit. This is not a cache counter or live speed. Reject below the historical threshold.
