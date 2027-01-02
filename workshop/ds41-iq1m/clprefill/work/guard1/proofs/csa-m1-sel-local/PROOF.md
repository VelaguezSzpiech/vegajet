# Selection list of the one-row attention in card memory
idx_select on card 0 writes 512 positions into host memory, because the host and the other cards need them. With rawsel, csa_m1 reads this
list itself: 128 to 192 groups per launch, 38 layers, each time over PCIe (41 us in the step, 22 us simulated with a local list).
Now each card copies the list once per selector layer into its csa_union buffer, which a raw selection does not use. The words and their order
are unchanged, so csa_m1 adds the same rows in the same order: bit-equal to mega6. It is NOT bit-equal to unioncache, whose list is
ordered by the hash table; raw selection and unioncache already differed at 1,200 (mega7-single1200).
Order: card 0 copies beside q_b. q_b has a barrier, so idx_select is finished; the CSA launch has a barrier, so the copy is finished, and its
acquire makes the words visible. The barrier of q_b also waits for the CSA of the layer before, which may still read the old list. Cards 1 and 2 copy
behind their wait for the selection flag with a system acquire. Layers without an own selector reuse the copy under the same condition as unioncache.
