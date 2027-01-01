# NOTES clpipe: the prompt across the three cards
State: exchange beside the products + equal rows (bits 40, 80 of VJ_IQ_TILE_ARMS), src e80fc3ec, off by default. Proof iq-tile-second-queue.
Checks: bounds.sh NN (addresses, gates, signals), order.sh NN (race check of every packet of a 1,200-token prompt), side/run.sh NN (bits of the side kernels, simulator). Build: build.sh NN. Card run: side1.sh.
Time per card (joint23.tsv, 2,745 ms): products 2,302 / 2,018 / 2,312, copies 285 / 277 / 274, waits for a card 67 / 359 / 68, host 92 each.
Card 1 waits in the attention (2 head groups against 3). That needs 288 MB of o_b weights on card 1, not another order.
Two tiles at once: at most 90 ms of idle time left to fill, an extra pass of 40 layers costs 117 ms (MEASURED 3 -> 2 passes): loss. 1,200 in one tile is best.
Exchange: nothing is sent twice or unread, padding 0.3 %.
Second queue: base owned here, clrace4 builds product chains on it (RACE.md).
The gate gives second_queue alone 0 us (two decode cases without idle time); the run is only admitted through the bundle with iq-tile-launch-ends (258 us).

## 2026-12-25 13:45, cycle 2 (C3)
- Branch iq1m/clpipe, build b10, checks: scr/all10.rc (bounds10.log, order10.log). Bits (hex, all need 80): 100 two attention chains, 800 fewer groups per push, 1000 push of x behind the router product, 2000 query products + AVX2 pooling while the host builds the index. 40 equal rows, 80 second queue. 200 clprefill, 400 clrace4.
- trace2 (fa24.tsv, lines A = second queue; check_trace.py): router product 2,520 us beside the push, 886 alone.
- Gate credits second_queue 52 % in the prompt (decision of the coordinator, side1). side2.sh = card run, 8 sets, needs bounds and order PASS, then loop.py CPU.
- 288 MB of output weights on card 1: not built (coordinator agreed): bits change, 128 experts leave.
- Next structures: expert waves in two chains (replay only -41 ms); equal attention on three cards by moving 128 tokens of cards 0 and 2 to card 1 with weights streamed during the expert phase (limit 90 ms, about 60 MB per layer over the narrow link).
- 13:50 467c392e passed bounds and order, joined to clprefill's combined prompt run (arms 0,ba,fa,10fa,11fa,31fa,33fa,37fa). I evaluate 1000, 100, 2000, ba.
- Cycle 3: card 1 waits 6.9 ms per layer in attention. Structure: card 1 computes about 75 % of the OUTPUT ROWS of the output product of strip 0 for cards 0 and 2 (bit-equal, unlike a split by head groups); weights (16 MB per layer) streamed in the second queue during the expert phase, inputs of strip 0 (15 MB) while strip 1 runs. Own partial of card 0 needs a mailbox. Limit 90 ms today, about 57 after 100 and 400 (ESTIMATE). Decide after the combined run, its gap is the input.

## 2026-12-25, PAUSED by the reset of the user (one track at a time, TRACK.md; the prompt is track 4)
- 467c392e (bounds and order PASS) is with clprefill for the combined run; no speed measured. Later commits on this branch are NOT checked: 0x4000 = score_live (waves without visible rows calculate nothing) + value_ahead (rows of the next batch requested early). They only compile; bits, bounds, order and simulator are open. Next: `att/run.sh s0 0 608 24 2 score score_live value value_ahead` and the same with POS 608 N 592, then build, bounds, order.
- Ranking outside Q5_K and expert products (rank.py, fa24.tsv, critical card, ms per prompt, MEASURED): score 131, BF16 105 (99 router product, mostly the push beside it, 0x1000), value 91, idle 90 (index 39, begin 24, experts 22), q8 51, copies 30, reduce_dir 27, hcmix 23, only second queue 22, gather 17, post 9.
- Structures, savings are ESTIMATES: (1) score/value 70 to 90; (2) engram layers 1 and 14 take 41 and 44 ms at the start of the layer, 10 ms each idle while the host fetches rows: the products need only token ids, so fetch ahead and let card 1 do part of layer 14 in its attention wait, about 50; (3) signals between cards instead of a host round trip at attention->router and at the end of a layer, about 25; (4) output rows of strip 0 on card 1, about 57, needs 16 MB of weights per layer over the link.
- att/s0.log finished after the pause (simulator 3d90b9a1ce3b, first strip, 608 tokens, 24 heads, ratio 2):
    att FAIL FATAL: hsaco manifest preflight: SHA-256 manifest `$MNT/coding/projects/ds41-iq1m/clpipe/work/att/mod/SHA256SUMS`: cannot open $MNT/coding/projects/ds4
- No result: att/mod needs a SHA256SUMS file (hsaco manifest preflight) before the simulator can run it; add it to att/mod.sh.
