## DERIVED from real routing, not a 118K card sample
`cd work; nice -n19 python3 -B routes.py >routes.log && OPENBLAS_NUM_THREADS=1 nice -n19 python3 count.py >counts`. CPU GGUF reference (q4_source + q4_ref), real embedding, PLE and 40 trunk layers on 64 consecutive English tokens. Reuses attention state in one sequence, NOT independent 118K histories; a distribution proxy. Top 8 distinct IDs, renormalized softmax. First 16 / 30 / 64 positions, all 40 layers. idx and weights hold picks/probabilities, layers{16,30,64}.tsv gives per-layer counts and traffic, counts includes read multiplicities. Launch grid is capacity, NOT task count.

192-wide card; MB decimal; weight payload only, not hardware counters. Per routed task b=192*2048/32, bytes=b*(2*up+down), up 20 or 24, down 24 or 28 by trace layer (repacked planes, not GGUF disk sizes). Q8 shared 3*b*34 per task. Read multiplicity per expert ceil(rows/4), new ceil(rows/8), shared also. At 64 actual planner requires two 32 chunks, counted separately vs ideal global once. Floors are requested bytes/842 GB/s assuming streams from HBM, ignoring cache reuse, padding, activations and all other costs.

Rows  unique (range) T4 routed / T8    mean reads now   total MB/step now -> 8 -> once   us/step now -> 8 -> once
16    45.25 (31-67)   56.48 / 47.78     1.248             2136 -> 1738 -> 1601              2537 -> 2064 -> 1902
30    64.80 (45-94)   93.62 / 73.90     1.445             3603 -> 2730 -> 2269              4279 -> 3242 -> 2694
64    88.90 (66-120) 194.50 /151.20     2.188             7450 -> 5570 -> 3085              8849 -> 6615 -> 3664

At 30, of 2592 layer-experts: 1976 read once, 339 twice, 138 three times, 67 four, 39 five, 18 six, 14 seven, 1 eight. 25.8 singles and 11.5 pairs per layer. Shared additional reads 4/8/16. Simulate layer 13 (second nearest to both means by Euclidean distance on unique, T4, T8): 46/56/48 and 64/94/74; apply each format to that same histogram, synthetic nonconstant weight planes and activations. 24 Q4K/16 Q5K up; 16 Q5K/24 Q6K down.
