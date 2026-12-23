# Q5 byte offsets and one VM group per dot

MEASURED hs34 rank 0 123 us/layer (UPDATE 28). DERIVED conditional sensitivity, not a measured gain. Replace per-lane 64-bit adds for the two packed payload vectors with offsets relative to the scalar wave base (two fewer carry chains). Issue high stream before low, which is consumed first. Target one compiler wait instead of two in 1D34..1D3C. Rank 0 172032 blocks = 86016 wave iterations. At 1745 MHz peak, two saved VALU instructions x 86016 / 60 / 1745 = 1.64 us of issue (four SIMD per CU). To save 6 us the remaining VM schedule improvement must hide 4.36*1745*60/86016 = 5.31 CU cycles per iteration after any added offset updates. Same loops and only compiler scheduling hints. No GU credit.

No added dispatch, exchange, RAM or HBM payload. Same sealed link and miss terms both sides. Overhead 642.7 - 6 = 636.7 us/layer, times 40 in ram-prove. The tool does not model instruction scheduling. Do not stack with trials on the same block.
