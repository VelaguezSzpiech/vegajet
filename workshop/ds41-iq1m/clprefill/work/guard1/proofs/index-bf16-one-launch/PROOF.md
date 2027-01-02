# Independent BF16 products of a selector layer in one launch
Weights (32 x 5120, input y_out), query (4096 x 1280, input packed), compressor value and gate (512 x 5120, input y_out) only read what the
attention core wrote before its barrier. They write idx_w, idx_q and the two halves of the compressor output: four separate ranges.
One queue runs one launch after the other, with or without barrier bit, so the four groups of the 32-row product held 60 units for 14 to 33 us.
The kernel includes both old kernel bodies as inline functions. A group picks its op; the op's weight and output pointers are moved back
by the rows of the groups before it, so row = 2 or 8 x blockIdx still finds its own row. Split and sum order per row are unchanged.
probe.cpp runs the old and the new .hsaco in the simulator on real weights (layers 2, 20, 24; 1 and 6 rows): all bits equal, no value missing.
