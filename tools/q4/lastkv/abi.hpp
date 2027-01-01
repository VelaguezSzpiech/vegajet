// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// Pass by value as a gfx906 kernarg. Device addresses belong to the SAME rank.
struct LastKVConsumerArgs {
    int heads, dim, rotary, rank, first_head, count_heads, position, selected_count;
    int chunk, sink, ring, packed, own_heads, own_first; // own_home may have only 1 head
    const int* ids; // unique causal absolute tokens from THE CONSUMER'S own indexer
    const float *q, *gate; // local heads, contiguous vectors
    const void *ok,*ov,*dk,*dv; // own sink+ring; donor full horizon, BOTH heads
    const float *nope,*ra,*rb,*mv,*qw1,*qw3,*qw2,*ow1,*owq,*ow2; // per-consumer adapter row
    float *scores,*out; // external workspace [local_heads,selected_count], output [local_heads,D]
};
