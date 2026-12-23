# Wave dictionary for IQ1_S Down

Same exact replicated nibble-to-half2 VGPR map as iq1-wave-gu, after the 4744 B GU dictionary exceeded the gate. Retain one publication barrier, 4KiB table, x and accumulation order, 4.608 MB unique weight reads, launch count, exchange and copies. Compare with slot-matched decoder; no credit for slot stream. MEASURED rank 0 hs42 IQ1_S Down stamped sum 724.14 us/step.

DERIVED hs42 2 entries per paired row iteration x (16 extracts and conversions minus 4 shifts) x 1280 waves x 18 iterations / (60 CU x 1725 MHz) = 5.34 us peak issue opportunity. Half exposure sensitivity over 16 layers = 42.74 us/step; overhead 549.2-42.74/40 (repriced UPDATE 28f). Additional permute service priced separately at 8 x 4 cycles x 1280 x 18 /103500 = 7.12 us at peak; may overlap issue. ram-prove cannot model this contention, setup, mixed throughput or other dependencies. Reject below sensitivity, missing mixed FP32 instructions or incorrect results.
