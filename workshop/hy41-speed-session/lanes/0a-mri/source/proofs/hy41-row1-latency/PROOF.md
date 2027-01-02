# hy41-row1-latency
MEASURED (pack_2): t = 5.5 us + bytes / 842 GB/s for one matrix (gate_w 18.38 MB 27.37 us, gate_full 53.48 MB 69.06 us); two matrices (qakv) 7.3 us + bytes.
So the streaming part is at the read floor and only the fixed part is left. An empty launch is 1.27 us + 2.6 ns per group (qwen4-race UPDATE 32), about 1.9 us at 240 groups.
The ISA has 4 to 5 dependent s_load + s_waitcnt pairs before the first weight is asked for (abi, count, wg_end per matrix, matrix, rows), each a new line of host memory.
Change 1: s_load of all 200 bytes at once, matrix chosen from registers. ESTIMATE 0.5 to 0.8 us per trip saved, 3 trips.
Change 2: BF16 and F32 lanes read 16 bytes each from a contiguous KiB per wave and step, instead of every second (fourth) 16 bytes, which asks for each cache line two (four) times.
Refuted if the burst saves < 0.7 us on qakv, the head stays above 345 us, or relL2 > 1e-6.
