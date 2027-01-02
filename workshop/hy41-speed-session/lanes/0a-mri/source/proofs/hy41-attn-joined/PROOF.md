# hy41-attn-joined: the small attention launches that depend on each other, without waiting groups
After beside the half is: [q_a kv_a (ik)], query_norm, q_b, k_b, [core | index_store | gate], values, out. Kernels from lane q8 (q8s_struct), one change: cache address 0 writes no row.
Head: every group norms q_a itself in LDS, group 0 writes qr and the cache row, q_b tile per group, the last of the three groups of a head runs k_b. Tail: every group computes the values of its head again (weights shared in L2), its share of the out columns, and the last head sums.
DERIVED 300 us per step: head 4.57, tail 2.57 us per layer. Not certain: judge.py books 0 for dependent fusions, and the tail reads each v_b up to six times from L2.
The run holds each part alone against its own launches, and whole halves with beside, in one load. A part under its own limit is dropped, the other stays.

## After the card run (joined1, 12-25 03:31): REFUTED, both parts
MEASURED: head 21.3 against 19.15 us (window), 16.4 against 13.6 (sparse); tail 56.6 at best against 30.2, 33.2 against 18.5. All values right. Not to be repeated in this form.
