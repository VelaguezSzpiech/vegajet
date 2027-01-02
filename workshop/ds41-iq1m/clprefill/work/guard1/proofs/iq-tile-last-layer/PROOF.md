# Last layer of a prompt only for the last row
After the prompt, only the logits of the last row are read. Every other row still needs its key and value of layer 39 (window),
but not what attention and experts of that layer add. The DSpark draft reads the streams that enter layers 37, 38 and 39.
Change: stage A of layer 39 unchanged; then the last block of 16 rows moves to the front of its card (streams and carry
coefficients), and attention, router and shared expert run for that block, the routed experts for the last row.
Same values: rows are independent in every kernel; the products of one row add in the same order for K = 1, 2, 4, 8 and 16
(vj_ds41_iq1m_tile_gemm.hip, product()), so a row may move to another group size.
Path of layer 39 after its attention mark: 73.2 ms, 8.2 of it a host hiccup (work/scr/last-layer-path.log). 50.2 ms claimed.
Only for the last tile, set by the caller; off by default. No effect when all rows or the routes are wanted.
CPU: work/scr/last-bounds.log, prompt lengths 1 to 1,280 and two tiles, window rows of all positions complete.
Refuted: Any difference in window rows of any position, compressed state, routes, picks, last logits or the logits of 16 steps after the prompt, or less than 1 percent of the whole 1200-token prompt.

# Host work beside the cards
1. Layers 2, 8, 14 and 20: the host pools and normalises the compressor rows on one thread while all cards are empty (about 7 ms per
   layer). Every output row depends only on its own input rows, so four threads give the same bits.
2. Layers 1 and 14: before every engram chunk (7 each) the host copies its rows, 0.89 ms, cards empty. Now it writes them into the
   other half of the stage while the cards multiply the chunk before.
Claimed 17 of 34 ms on host index and 11 of 12.5 ms on host begin. Off by default (host_ahead).
"change" in proof.json: products of the 74 blocks of 16 rows that go, on the card that the path runs through; key bytes for score and value.
