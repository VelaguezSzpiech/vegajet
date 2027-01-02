# One launch for the routed Down of all six tokens (layers 0-3, 9, 16)
Token q of the flat launch reads slots first[q]..first[q]+count[q] and writes y + q*5120; the group (x, q) does exactly what group x of the
old launch for token q did: same slots, same order, same partial sums, same scaled fused additions. Different tokens write disjoint rows, so the
six launches never depended on each other. Rows of a token still come from one group, so no sum crosses groups.
In flight: a load of a lane is only used by that lane; the barrier protects the LDS table alone, and the LDS counter is waited for before it.
Checked on real weights of layers 0, 4 and 9 with both kernel sources compiled for the CPU (clunlock/work/opus/cpu.sh), every address inside its buffer.
The same probe also times gu_flat_f32_q1_0 (loads in flight in the grouped layers); it gets its own proof only if the probe shows a gain.
