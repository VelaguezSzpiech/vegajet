# DeepSeek V4.1 Flash GIGA FITQ · 27 Dec 2026
MEASURED · 3 MI50, high 1725/1140 MHz, 200 W, TP3, one slot, greedy streaming. Frozen 08c4a71e source rebuilt with measurement hooks; original HSACOs, weights and policy. Not the installed executable.
61-token Sleep → 96: plain 111.1, drafts 123.8 tok/s. 8,081-token Harbour → 39: plain 88.1, drafts 120.6. Client intervals after first chunk; no cache hits.
Dec 22 Harbour with drafts: 122.0 tok/s, 55.84 s to first token; now 120.6, 55.17 s. Different loads, short answer, no speed claim. No same-text short baseline.
Read plain / drafts: Sleep 325 / 233 ms, Harbour 30.85 / 55.17 s including 11.55 / 36.39 s cooling (419 / 430 active tok/s DERIVED). 1M limit, not a 1M read.
Inner decode stamped − control: short −2.10 / −0.54%, long −1.88 / −0.44%; drift exceeds apparent cost. Read deltas −26.4 / +2.8%, +79.5 / +17.7% include warmth and cooling, not probe costs.
Output IDs, client hashes, positions and widths agree in all four stamp pairs; plain vs drafts differ at short answer index 69, not on Harbour.
DERIVED gaps µs/output token · long drafts: compression/index 964 (idx_score_mx4_m12 782), sparse attention 845 (split-KV 759), output B/exchange 779, routed gate/up 519, other projections 427.
Long plain: attention 2147, output B/exchange 1125, compression/index 1092. Short drafts: output B/exchange 891, attention 592, host/uncovered 512.
Bounds: modeled bytes / 842 GB/s, work and launch cost. Unmodeled traffic and fused waits inflate gaps; not independent savings. No SIMULATED speed claims.
388 windows incl. terminal checks · 1,551,055 dispatches · 143 symbols joined via loaded descriptors. Step sums use inner clocks; server and client times in timing.csv. Up to 15 µs boundary overhang.
Resident expert map (6,248 retained layer/expert pairs) and per-layer work; no selected IDs. In-kernel WOB scratch readbacks all zero, timestamps guard timeouts. ISA static, no dynamic counters.
