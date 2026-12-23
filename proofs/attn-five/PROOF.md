# Five-block static Q5 query relay

MEASURED hs42 rank 0 35 us/layer (UPDATE 28d). DERIVED conditional sensitivity, not a measured gain. MEASURED hs48 main/work/t47/a48/mri.tsv rank 0 qb 36.9975 us (sum/320), use smaller UPDATE 28d. No credit for issue of X itself after oneload refutation. Large rank 24*512*1280*176/256=10813440 weight bytes, 13.74 us at 787 GB/s with copies. Four of five cold weight tuples can overlap the preceding odd dot if the static trip count avoids the live ranges of the failed dynamic relay, keeping the first cold. A 5 us saving needs 5/(35-13.74)/0.8=29.4% of non-stream time hidden on the four transitions, including the removed loop work. No shared state, barriers or reordered sums. Only K=1280 changes; no guarantee the compiler keeps lookahead without spills. Compare against hs50.

No added dispatch, exchange, RAM or HBM payload. Same sealed link and miss terms both sides. Overhead 549.2 - 5 = 544.2 us/layer, times 40 in ram-prove. The tool does not model instruction scheduling. Do not stack with trials on the same block.

Qualification before paired fallback: full relay spills 396 B and even the rolled loop with peeled tail spills 20 B. Try two independent pairs and one tail instead. Only two of five transitions can hide a fetch, requiring 5/(35-13.74)/0.4 = 58.8% net latency exposure for the same threshold. No gain attributed to the peeled tail.
