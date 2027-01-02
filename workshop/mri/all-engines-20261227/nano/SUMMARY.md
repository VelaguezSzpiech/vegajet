# Mistral 5 Nano · r7 / f2bb092 · 27 Dec
MEASURED · 3 MI50 at 1725/1140 MHz, 200 W each, guard active; Q8/MXFP4 real 95B model. Peak junction 75°C, 0 heat pause.
One four-lane load. Exact release long600 / long8000 inputs; staggered last 32 rows on lanes 1–3. Cache restore before timing.
Middle of three matching unstamped replays after warm-up; one step, not sustained rates. Greedy, tok/s per chat at 600 / 8000:
Plain: one chat 205.4 / 180.5; four 142.5 / 122.9. MTP: one 311.9 / 419.0; four 143.7 / 128.0.
MTP includes retirement of deferred cache writes. One chat kept 1/1 and 3/3 checked guesses; four chats kept 2/4 and 2/3.
Reading the last 32 rows including final logits: 1135 / 1063 tok/s. Not cold ingestion of the entire prompt.
One plain long step 5541 µs, 6144 with profiling (+603), 951 launches over 40 layers plus endpoints. Every pair in runs.csv.
DERIVED · Largest gaps here in µs/token: exchange + mixing 578; stage 1 + routing 459; context index 412; fused attention + expert down 261; FFN down 230.
At 8000 the 2048-key threshold adds scoring/selection in eight sparse blocks; idx_select alone accounts for 369 µs. No select at 600.
Before: r7 release on these texts over 200 tokens, 213.2 / 186.2 plain, 313.5 / 274.7 MTP. Current single step −7.8 / −5.7 plain.
Same build, not a regression test. The 419 rate reflects one lucky accepted chain on repetitive text, not a general gain.
DERIVED · Slowest card per part/layer/submission scaled to submit-through-join budget, plus host residual. Floor: known packed weights once at 862 GB/s.
No activation, peer, state or KV bytes. kvik offset views are not separate allocations. Fused work and internal waiting cannot be separated by these signals.
10 steps, 12,930 launches, 132 kernels, 155,298 static instructions. No finer counters exposed; no simulation.
All 40 unstamped replays matched instrumented IDs; 120 lane-0 IDs including repeats also matched the old greedy run. Queue release: 0 errors.
