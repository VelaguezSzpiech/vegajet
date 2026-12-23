# Paired Q8 blocks in one VM issue group

MEASURED hs34 rank 0 27 us/layer (UPDATE 28). DERIVED conditional sensitivity, not a measured gain. QA+KV 1792*5120*34/32=9748480 weight bytes; 11.31 us at 862 GB/s (UPDATE 10), leaving 15.69 us. In hs34 ISA at 272C..27C4 the two halves are serialized (two vmcnt(0) per block). Pair two blocks before arithmetic to collapse four dependent VM rounds into one, retaining the ordered FP32 chain. To recover 5 us needs at least 5*4/3=6.67 us of the 15.69 non-read budget to be exposed VM stalls. 896 waves (3.73/SIMD), 20 blocks per wave, 5*1745*60/(896*30) = 19.48 CU cycles per removed round at 1745 MHz peak. Conditional on retaining enough waves and no spill. No hardware barriers or manual waits.

No added dispatch, exchange, RAM or HBM payload. Same sealed link and miss terms both sides. Overhead 642.7 - 5 = 637.7 us/layer, times 40 in ram-prove. The tool does not model instruction scheduling. Do not stack with trials on the same block.
