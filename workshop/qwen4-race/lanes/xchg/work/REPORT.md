# Exchange at 118K, 30 chats, us per site
MEASURED original trace_layers.csv (`python3 work/account.py`):
                   n   card0   card1   card2   path  mean(min cards)
linear            30   61.74   49.44   61.65  49.44    49.44
full              10   49.35  763.08   48.11  48.11    47.96
experts           40   64.00   49.05   64.03  49.05    49.05
all               80   61.32  138.45   61.15  49.08    49.06
DERIVED skew proxy 0.02 us on path; x8 waits ~715 us per full site, x16 peers 12–15 at other sites.
Packed x8 duplex 247680 B / 6.5 GB/s = 38.10 us. Remaining 10.96 us unresolved: illustrative 1.6 empty
launch + 1.24 to poll + 4.8 arithmetic/norm tail (prior small-row timings) + 3.3 other.
Table4: MEASURED 2.70 ms exchange, ~33.75 us/site. Split x8 124800 B per direction = 19.20 us DERIVED duplex.

## Round 18 KEEP fb3f72c8 — VJ_Q4_BACK_BATCH=1, off by default; 0 provisions for in-load A/B
Rebuild vj_q4_xchg.co (new vj_q4_back_batch). After verification, update each card's replay counts and
restore all rejected convolution states in one launch instead of CPU BAR reads + 31 launches/rejection.
Copies use the same snap offsets and slots; each SID has exactly one replay writer. Wait for all ranks
before returning. 4–32 distinct chats, 1–32 linear layers, per-card conv dimension divisible by 256;
other shapes and prepared queues keep the old path. Descriptor is per chat, not per drafted row.

MEASURED 118K, one draft per chat, forced DRAFT_TRIAL, MAX_ROWS=64, heat pauses excluded.
Warm disk-free pair, 30 chats: 41.75 -> 41.36 ms/round, p95 45.20 -> 44.15, 41.7 -> 42.2 tok/s each,
slowest 37.8 -> 38.6. Mean rollback time 436.4 -> 45.9 us. Average 50.9 rows both arms.
16 chats: 24.58 -> 24.26 ms/round, p95 26.00 -> 25.77, 73.2 -> 73.8 tok/s each; slowest 64.1 -> 63.9.
Mean rollback time 316.9 -> 42.5 us, 29.3 rows. First 16 pair also disk-free, 24.47 -> 24.11.
EXACT: 17174 tokens compared with an earlier run of the same prompt, 0 runs differ (rc=0).
Do not use the first 30 control (106589 disk reads). No gain claimed for plain decoding.
`bash work/build-back18.sh && python3 -B work/ab-back18.py` via gpuq, work/ab_1226-052908.log, work/SCORES.tsv.
Uses lanes/ab.sh long plan with K1 instead of K0, two helpers, GTT_VERIFY, MTP tails/head60/query-prefix,
draft warm, verify warm and GDN_FAST. Temporary header overlay d5f1ba5e; prints existing st.ms[2] at
BatchChats destruction, outside timing. No merge or shared file writes. Not yet combined with MTP_IQ4.

Proof `../kbuild.sh xchg vj_q4_xchg` PASS 9 VGPR, no scratch/spills. `bash work/back18.sh` (work/back18.log):
PASS rollback samples: rejected and untouched slots, pending banks and convolution snapshots
CPU 4,8,9,16,17,30,32 chats, zero/one/half/all cut, distinct shuffled SIDs, both PLE and no PLE, 10/12 heads.
FORECAST d6476e8ccf61 old separate launches (overlap, do NOT add) -> new single kernel, us per rollback:
30 with 2 cuts: 60x3.09 + 2x5.36 -> 14.68; 16 with 1 cut: 30x3.09 + 5.38 -> 9.79. Replay words exact.
Zero cuts: host writes -> 2.47 us. 4 cuts: 120x3.09 + 4x5.33 -> 21.78. Width sweep work/back-sweep.py
64/128/256/512 threads: 14.77/14.68/14.68/14.74 at 30, retained 256. DERIVED pre-run target -0.36 ms.

Separate MTP transport idea WITHDRAWN before GPU submission (draft lane covered it); only BACK_BATCH tested.
Next: check combined GTT_VERIFY + MTP_IQ4 + BACK_BATCH on the next 118K draft table; plain still best at 30.
No queued jobs. Shared SCORES.tsv absent; results recorded in lane-local work/SCORES.tsv.
