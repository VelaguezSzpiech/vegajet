# Full-table two-token sharing: screening only

Iron Rule `ram-prove --model ds41_iq1m_tp3 --proposal p.json` PROVED the modeled per-row bound 8354.639 → 8311.812 us. This is not a measurement. Compare only against planar Q1_0, not the pre-planar trace.

Unlike q1-gu-lut-sh, each group keeps the sequential 8-sign construction, full 16-term reduction before each scale, and the original five-part tree. Two rows × 16 tables × 256 values × 4 bytes fill 32 KiB LDS. One weight fetch can serve at most two rows per group. For the 21×36 fixture, 14 singleton loads plus 3+2+2+2+1+1+1 yield 26 reads, not 21. Output order, number of writes and launches stay fixed.

MEASURED baseline 50.11 us without sum (experts/work/cards/q1_lut_v4.log). DERIVED full-stream time (26×1,105,920 B + 4,423,680 B) / 842,000 B/us = 39.403 us. At ideal streaming the difference is 10.707 us × 24 = 256.96 us per six-row step, before extra builds, barriers and incomplete pairs. Cache hits or write buffering can alter this estimate; no hardware speed claim. Drop if history leaves less than 200 us.
