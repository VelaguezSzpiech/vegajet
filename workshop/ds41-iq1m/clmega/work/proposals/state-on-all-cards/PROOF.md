# Every card keeps the four streams; q_a and KV cut by rows into three (proposal, not built)
**Now (mega12, one row, 1,200):** card 0 alone runs both posts, q_a+KV with the mix (20.9 us) and prepare (7.2 us); cards 1 and 2 wait for y and for the packed rows. Work without waiting per step: 10.94 / 8.19 / 8.24 ms.
**Change:** each card writes its part to the other two cards (now cards 1 and 2 write to card 0 and card 0 writes y back). Each card runs the same post itself. Rows of q_a+KV: 600 / 592 / 600, exchanged, then prepare on each card. The mix moves into the q_b launch.
**Same bits:** the post is the same program with the same inputs in the same order on each card. A row of q_a or KV is one independent sum, so a cut between rows changes no sum.
**Times per layer, us:** post 7.7, publish 3.8 (+2 for the second target, assumed), flag 3.4, all from the trace; q_a+KV third 11 (DERIVED: simulator 14.90 -> 7.29 for the product, scaled to the measured launch = 9.3, plus about 1.5 for the mix in q_b).
**Step, dag.py:** 12,069 -> 11,768 us at 1,200, 10,731 -> 10,423 at 16. With 8 us instead of 11: -421 / -428. Posts alone: -133 / -114, not worth building without the cut.
**Card memory:** mix weights 2 x 1.97 MB x 40 = 157 MB more on each card; q_a+KV 390 MB move from card 0 to 130 MB on each. Net +287 MB on cards 1 and 2, about 137 of 13,188 resident experts. The time of the additional misses is NOT in the number above.
**Refuted if:** see p.json. First check before building: hit rate with 137 experts fewer.
