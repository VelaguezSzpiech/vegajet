# M=1 critical path, before changing the kernel

MEASURED (`clstep` trace 8e886b4b, `DIAGNOSIS.md`): 4.679/4.767 ms dense at 16/1200. This includes some head work and excludes overlapped launches. It isn't the sum of warm microbenchmarks. Target 2 ms = 50 us/layer. The following DERIVED rank-0 budget counts layer matrices only. Q5_K is 176 B/256, Q8_0 34 B/32. Bandwidth 842 GB/s (optimistic). Vector issue estimate for Q5 is 75 instructions per 16 weights per lane in the row1 loop, not a measured utilization. Q8 counts only conversion and FMA. All counts exclude epilogues.

|product|bytes|us read|wave instructions|launches|WGs x waves|
|---|---:|---:|---:|---:|---:|
|Q_A + KV|9748480|11.58|286720+|1|120 x 5|
|Q_B|10813440|12.84|1152000|1|120 x 5|
|O_A|8650752|10.27|921600|1|240 x 4|
|O_B|10813440|12.84|1152000|1|240 x 3|
|shared gate + up|5406720|6.42|576000|1|120 x 5|
|shared down|2703360|3.21|288000|1|240 x 3|

DERIVED: 48,136,192 B / layer = 57.17 us, **2.287 ms at peak**. The serial path cannot hit 2 ms even with zero launch overhead. Removing only instructions or only launches cannot close this gap. Q5 costs 4,089,600 loop instructions (39.51 us at ideal issue); at half peak bandwidth the bytes alone take 91.2 us for Q5. Do not equate line references with HBM bytes.

1. Streaming order: group four consecutive blocks as `[512 low | 128 high | 64 header]`. At 64 B alignment each wave issues the same 3 loads but references 11 instead of 20 lines (`traffic.py`). No extra bytes or alternate precision. K=1280 and 768 require four-row partitions so a wave never straddles two tiles. Preserve all lane mappings, FMA order, DPP and serial block reduction. Measure O_A first with the occupancy control. Loader changes require M6 agreement; no duplicate weights.
2. Q_A and KV are already one launch when contiguous. The normalized input exists first on rank 0. Splitting to idle peers would send 20,480 B each and return partial outputs; even ideal x8 costs 2.99 us outbound before synchronization. Only a shared producer with local activations justifies this. Do not redo v3's fused prepare (measured regression). Keep the 3/2/3 attention group split; sharding reduction columns differently changes rounding.
3. O_A -> O_B requires every intermediate element before O_B finishes. A safe one-launch design needs a resident barrier, not a spin on the current grid. At 1.44 us best historical barrier versus 4.7 us launch the ideal saving is 3.26 us x40 = 0.130 ms before lost occupancy, below the standalone threshold. Recomputing O_A per O_B WG is worse. Keep two launches until a combined resident path justifies that cost.
4. Even fully hiding shared GU and down behind other work leaves 47.54 us at peak, only 2.46 us for all four attention launches, and competes for bandwidth. Thus the 2 ms critical-path target requires moving traffic off the critical rank or hiding additional work, not just changing tiles. No measured claim for that target.
