# hy41-stripe-core: this card's share of a striped sparse attention
Now: 32 groups of 512 threads on 60 CUs, one per head. Every wave walks the list for the scores, then the whole group walks it again one pool after the other: 180 us per sparse layer, the same at 200,000 and 1,048,575 (MEASURED).
Work: 683 of 2048 positions x 32 heads, 0.8 MB read once per head group = 6.3 MB. judge.py: best possible 10.1 us.
New: 8 head groups x 22 rows = 176 groups (180 places). A group takes ceil(blocks/22) tiles of 16 positions, reads each once for its four heads, and leaves its part; the last of a head group folds and sends. No wait.
The number of pools per card is only known on the card, so the grid is fixed and rows without work leave at once.
