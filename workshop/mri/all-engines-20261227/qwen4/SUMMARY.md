# Qwen4-35B-A3B · 27 Dec · abliterated UD-Q4_K_XL only
MEASURED · 3 MI50, TP3, 1725/1140 MHz, 200 W each, guard active. ctx118/0 with numbered review tails. No network, tokenizer, load or prefix restore.
/current changed today. Three separate loads: server = current 8b0dc9d6; swarm = vj_q4_swarm_final/k10; live = original ccb80696 (8 chats max).
MEASURED · Engine calls, middle matching unstamped step excluding heat pauses, not sustained. Rates in tok/s per chat at 256 / 118,048 tokens:
Server plain 1 chat 179.8 / 158.6; 8 chats 91.4 / 84.7; 30 chats 59.2 / 53.0. Drafts 1 chat 251.1 / 227.7, 8 chats 98.6 / 89.0.
At 30 the server skips drafts by design. Its count-policy sample after ten prior rounds gave 56.2 / 51.9, with 0 proposals.
Exact swarm plain 1 chat 180.3 / 159.4, 8 chats 91.3 / 85.2, 30 chats 59.6 / 53.0.
Swarm drafts 1 chat 258.9 / 229.7, 8 chats 100.1 / 91.2, 30 chats 50.4 / 56.4. At 30: no checks short, 25 of 25 held long.
Original live, 256 / 16,384 tokens: plain 1 chat 204.9 / 180.1; 8 chats 92.2 / 76.9. Drafts 1 chat 288.5 / 238.4; 8 chats 68.3 / 66.5.
Read 32 new rows with logits: server 1545 / 1408, swarm 1551 / 1403, original 1118 / 916 tok/s. Not cold ingestion of the entire prefix.
MEASURED · Server 30 plain long: 18,866 µs → 20,168 µs instrumented (+1,302); 2,413 launches. See runs.csv for each pair.
DERIVED · Largest server gaps here, µs/output token (µs/30-chat step): attention exchange 106.1 (3183), expert exchange 53.7 (1610),
linear state 43.0 (1291), four-stream mixing 41.7 (1252), experts up 40.1 (1203). Row reduction accounts for 2461 µs of the first gap.
That exchange includes peer waiting. In the separate original live 2-chat long probe, waves polled 2.21 / 4.68 / 5.34 µs on cards 0/1/2.
Before: rows13 exact 30 plain at 118,082 averaged 19,016 µs. Server 150 µs lower; different words and loads, no speed claim.
Only 11.95 distinct experts/layer on the first long 30-chat server step vs 41.30 after ten rounds; not independent long conversations.
DERIVED · Slowest card per part/layer/submission scaled to phase 2; residual closes wall time. One packed weight read at 862 GB/s, not a traffic counter.
No KV/state/peer bytes in floor. HSA wait = uncovered interval, not spin. ar_waves.csv: 30,720 internal records only on eligible original live exchanges.
42 steps, 89,002 launches, 902 kernel records, 564,630 static instructions across loads. All 168 unstamped outputs matched stamped IDs.
982 common IDs compared between server and swarm, none differ (cross_engine.csv). No simulation.
