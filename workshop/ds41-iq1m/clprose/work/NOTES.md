# clprose: plan for drafts on prose (MEASURED / DERIVED / ESTIMATE)
Python with torch: /srv/dev/opt/venvs/rocm-kl-lora/bin/python. Recorded drafts: cache/all16.npz (conv.py), 6 prose texts x 155 anchors.
- plan.py -> plan_table.log (acceptance), oracle.py -> oracle.log (tok/s by cost and rule), tree.py -> tree.log (second guesses).
- DERIVED prose: chain of five gives 2.44 tokens per step (rows 2..6: 1.68 2.07 2.27 2.39 2.44); first draft token right 0.68, later ones 0.57-0.62.
- DERIVED tok/s prose: today's costs, rule 85, knowledge of the future 109, all six always right 159. Newest kernels + dspark v8: 92 / 116 / 170.
  170 needs both one row 6.67 ms and six rows about 15 ms (rule 181; with six rows at 20 ms 160).
- DERIVED tree in six rows: 2.53 instead of 2.44 tokens (+3.5 %). Engine cannot do it (rows are consecutive positions): dropped.
- Text differs: rep-prose2 shows same width = same bits, undo exact, six rows against one row differs. c3 log prose2 token 17: 334 against 67320, margin 0.127 plain, 0.089 the other way in the draft arm.
  Token 54: 2.5e-5 against 1.41, large; within the spread of rep2 (relL2 up to 0.14) but NOT proven to be rounding there.
- Placement changes results too: depth-5 kept lists equal between bundle_mega6_3 and c3 (same placement), different in c4 (genprose placement).
  Cause FROM THE CODE, not tested: ram_load.hpp:37 splits resident experts 3/3/3 blocks, RAM experts 4/2/3 or 3/2/4, so Down's sums across cards group differently.
- Rows 2..5 miss the six-row switches (n==6 / m==6): flat+live grid, mixpair, csa t3, downrows. MEASURED target ms code1 c4 rows 1..6: 11.2 18.3 20.9 25.4 31.3 30.0 (five slower than six).
- Next: midsim.py (dense launches at 1..6 rows), then switch for rows 2..5.
- 25 Dec, options.py (DERIVED, prose tok/s): base 91.8; flat+live at rows 2..5 92.8; plus paired mix and faster attention 93.7; dense at 2 and 3 rows near one-row time 95.1; both 98.4. Rule with the true cost curve: +0.1, dropped.
- split16.py: MEASURED one against six rows by kernel (mega12 trace). Rows 2..5 have never been traced on the cards.
- Switch VJ_IQ_MID_ROWS (21cdd68a): CPU test PASS for rows 2..5 (work/t/pf_none.log). With start mask 0x5f5b5ffe the older test part fails, also without my change (6d0eb2d6).
- Margin lines were 0 because only the winner is read back; VJ_SPEC_EXPLAIN=1 (d97fb387) replays. Run text1 refused by the gate (no exactness runs for clprose). A request to accept to run it instead was withdrawn; the coordinator decides.
- 25 Dec 12:30, TEXT DIFFERENCE CLOSED (survey1-6, details in TRIALS.md): six rows and one row differ by fp32 rounding (about 5e-7); the model enlarges it when a stored 8-bit window value falls to the neighbouring code (107 of 696 places above 1e-3) or, more rarely, inside layers 38/39 (code1 40: 2.3e-4). Double precision reproduces the growth. gu1q is as accurate as the older kernel.

## Next: early fetch (B0), what must be built
1. Card 0 writes the normalised expert input of layer L-1 (20 KB per row) to host memory. Cost not priced yet.
2. Host: 8-bit keys of layer L with the norm weights of L over L-1 folded in (79 MB RAM), four threads, first 6 per row.
3. ram_cache.hpp lets ONE guess per card be in flight (`guessing && bank.queued`, Bank::guess): needs a queue of guesses, demand first, a wrong one never reused before its fence.
4. A real miss that is already in flight must count as pending in the overlap path of ds41_iq1m_m6_step.hpp (ready_now says false: right).
5. Proof: values unchanged because the real router decides; two arms in one load on held-out texts.

## 25 Dec, ON HOLD until track 3 (user reset, TRACK.md): early fetch, state 14:03
Better way than the host path planned above (nothing built yet, no card run):
- Card 1 runs the one-row router kernel (bf16_row1_pub_m1) before its shared experts, card 2 does not. trace1, MEASURED (one sample layer each, tick 40 ns): card 2 idles 14 us between shared and routed experts at one row, 53 us at six; the router takes 10 us and 15 + 4 us.
- So card 2 could run the SAME kernel with the router weights of layer L+1 on the expert input of layer L. The code says the weights are replicated on all cards (default Replicated in ds41_iq1m_loader.cpp); only a handle router_w_r2 is missing (ds41_iq1m_runtime.cpp:782). Then no host copy, no 8-bit copies, no new kernel.
- OPEN, decides it: the input then carries the norm weights of layer L instead of L+1. coldmem/earlynorm.py measures the hit rate; output so far: real experts among the first 6: own norm weights 0.694, norm weights of the layer before 0.693 1 row(s) norm of the layer before, first 4, start 25 us late: waits 1088 -> 727 us; early 0.35, for nothing 1.25 . Slow: run it in the background, about 5 minutes or more.
- Then: several guesses in flight per card (ram_cache.hpp allows one; real miss first; never evict an expert needed in this step), CPU test with guesses all wrong / all right / mixed and undo of rejected rows, proof, ONE paired run (plain and drafts). Plain decode: 3.5 fetches per step, not priced yet.
- Router launch goes into enqueue_rank_shared (ds41_iq1m_flow_m6.hpp:1653), epochs of cached packets in flow_m6_chain_to_router (ds41_iq1m_kfd_backend.cpp).
- Build mem2 on processors 9 to 11: 13:39:11 to 13:40:48. By the ledger only clrace3 exact9 (value check, no speed claim) can have overlapped; ops5 and held20_2 began later.
- Track 3 also: 5 of 20 held-out texts differ from plain decode. Approved by the user only if the first differing token is a near tie: log largest logit difference and top-1/top-2 margin there (VJ_SPEC_FULL_LOGITS=1). A real jump is a bug.
- Uncommitted: nothing. Code: iq1m/clprose-staging 8d5a61a7. Data for the hit rates: coldmem/early.bin (1.3 GB), keep.
