# IDEAS: exact savings, ranked (lane math, first version 23:3x; numbers from the real weights, scripts s1..s6.py)
Units: MB per token over all cards; us on one card if the work is split in three equal parts, at 842 GB/s. "In step" = what I expect to survive after new fixed costs.

| # | idea | MB saved | us (read floor) | fixed cost added | risk | evidence | owner |
|---|---|---|---|---|---|---|---|
| 1 | HEAD SCREEN: greedy / top-k only: read an int8 copy of `output` (1 byte per weight, one scale and one error norm per row), then the BF16 rows only of tokens that can still win. Same best token, same logit bits for all candidates | 371 | 147 | one short launch, about 5 to 10 us | needs +124 MB per card; full BF16 pass stays for sampling over all tokens | bound DERIVED (vj_hy41_head_abi.hpp); 0 violations in 2.9 M rows with made-up activations, no real hidden states yet; kernels pass the emulator on random matrices only; never compiled for the card | kexp (head), core (loader, budget) |
| 2 | ROUTER IN BF16: all 64,487,424 router values have zero low halves, so BF16 is the same number, bit for bit | 129 | 51 (with thirds; 153 while every card reads the whole router) | none | none: the loader checks the low halves and refuses otherwise | PROVEN on all 41 tensors | core (loader), kexp |
| 3 | `indexer.proj` the same (sample of 12 layers' type: middle layer) | 1.2 | 0.5 | none | none | MEASURED on a sample | attn |
| 4 | Prefill: LAST LAYER only for the last token. All other rows of layer 41 need kv_a and the index keys, nothing else | - | 1.9 % of the prefill arithmetic, 1/12 of the index scans | none | the draft reads the cache of layer 41 (kept) | DERIVED from FORWARD.md | prefill |

## Dead, with the reason
- **Fewer bits for Q8_0 values.** Entropy 7.62 to 7.69 of 8 bits in every matrix that matters (per column 7.7 to 7.8). Every block is scaled to its own largest value, so all 255 levels are in use; only 0.5 to 2 % of blocks would fit 7 bits with one exception. An ideal coder would save 4 %, no fixed width saves anything.
- **Shorter Q8_0 scales.** Every one of the sampled scales is exactly FP16(BF16 / 127), so 9 to 10 bits carry it (codec exact on all samples). In 8 bits with a base per record 9 to 100 % of records fit, with one more base per row 28 to 100 %. Ideal gain 2.9 % (77 us), but 0.05 to 5 % exceptions per scale need their 32 weights read again; one record of exceptions per tile eats what the row saved. Realistic gain below 30 us for a new layout in every kernel.
- **Smaller expert formats.** Grid indices 7.83 to 7.91 of 8 bits, signs 7.00 / 7 and 8.00 / 8, IQ4_XS levels 3.92 of 4, sub-block scales 3.2 to 3.9 of 4. At most 3 %, and these kernels are bound by unpacking.
- **HC matrices** (F32, 33 MB): low halves are not zero (sample: one layer).
- **Zero, repeated or dead structure.** In samples: no zero blocks in Q8_0, no repeated pieces in the experts, no zero rows in `output` (239 repeated rows of 120,832 = 0.2 %). No dead heads: sinks lie between -8.2 and 6.8, and v_b heads differ by a factor of 2 at most, so the FP32 weight of a head is never provably zero. Router bias -0.46 to 0.04: no expert is excluded for good.
- **Merging products.** q_b after q_a: a norm sits between them (diagonal, so allowed) but the product is 16384 x 3072 instead of 1024 x 3072 + 16384 x 1024: more bytes. k_b after q_b: 32,768 x 1024 against 16,384 x 1024 + 3 M: more. v_b before the gate cannot move into attn_output (the gate changes per token).
- **Router screen in int8**: 64 MB, 26 us per token, but 41 more dependent passes of at least 1.3 us each.
- **Second, shorter head screen** (4 to 6 bits): MEASURED on the whole matrix with 24 made-up activations, worst case of rows left: 8 bits 247, 7 bits 2,971, 6 bits 66,367.
- **Strassen / Winograd in prefill**: FMA makes additions as dear as products; one level saves at most 12 % and loses about two bits.
- **Look-up tables for experts**: 1,296 entries per four IQ2 inputs against 1,536 rows; an LDS read costs as much as the two FMAs it saves.

## Prefill arithmetic, priced and OFF (changes how activations are represented: owner decides)
- Activations as fixed point in slices of 7 bits, exact integer sums with v_dot4_i32_i8 (4 products per instruction). Three slices (21 bits) keep the error near 1e-6 or below, but give only 32 x 3 / 4 + 5 = 29 instructions per 32 weights against 32 FMAs: 1.1x. Weights stay packed (a quarter of the registers), which may be worth more than the count. Two slices (14 bits): about 1.6x, error about 7e-5: breaks the rule. One slice: about 3x, error about 1e-2.
- v_dot2_f32_f16 with activations split in two FP16 parts: 2 instructions per 2 products = same as FMA. Dead.

### Expert weights without grid look-up (paper answer, lane math, 12-24; nothing built, nothing run on a card)
Levels, read from ggml's tables: IQ3_S 1,3,..,15 (all even steps, no uneven level); IQ3_XXS 4,12,..,52,**62**; IQ2_S and IQ2_XXS 8,25,43.
Bit tricks below: checked in Python on 20,000 random words per form (synthetic codes, not real tensors). Counts are by hand, not from compiled code.

| form | layout per 32 weights | how to unpack | lane instr. per weight | bits per weight | read us | unpack us | extra GiB |
|---|---|---|---|---|---|---|---|
| IQ3_S as nibble | 16 B, code k = -8..7, value 2k+1 | `(w<<4)&f0..\|08..` and `w&f0..\|08..` give signed bytes 8(2k+1): 3 instr. per 8 weights | **2.5** | 4.19 | 15.6 | 9.5 | 3.48 (33 tensors) |
| IQ3_XXS as nibble | 16 B, sign + 3-bit level | v_perm_b32 on the level (8-byte table), sign mask by a second v_perm, v_xad_u32 | 4.0 | 4.19 | 15.6 | 15.2 | 2.21 (14) |
| IQ2_S, 3 bits | 12 B: each byte holds two 3-bit indices, its top 2 bits form 8 more | index = sign + level, 6 of 8 table bytes, so ONE v_perm gives the signed byte | **3.0** | 3.31 | 12.4 | 11.4 | 2.00 (19) |
| IQ2_XXS, 3 bits | the same | the same | **3.0** | 3.19 | 11.9 | 11.4 | 1.58 (10) |
| IQ4_XS (no new bytes) | nibbles as in the file | two v_perm (codes 0-7, 8-15), mask from bit 3, v_bfi | 4.3 | 4.25 | 15.9 | 16.3 | 0 |

us = gate+up of 16 experts on one of three cards (25.2 M weights; down is half). DERIVED: read at 842 GB/s, unpack at 60 CU x 64 lanes x 1.725 GHz with every slot used, no start or tail. Time is at least the larger one.
Every count = bytes + 2 (v_cvt_f32_i32_sdwa, v_fmac) + 4 per 32 weights for the scale. IQ2 as nibbles would cost 7.7 GiB instead of 3.6 and read slower: dead.

- **Scale once per sub-block, after the sum** (32 weights; 16 in IQ2_S, 0.1 more): products weight x activation stay exact integers times FP32; put d, sub-scale and the constant factor (1/8 and so on) into one FP32 scale. Only the order of sums changes; the 1e-6 still has to be shown per kernel. d can be an FP16 subnormal (rule, 23:09).
- **Layout for wide loads**: as in q8s, one matrix row per lane, 16 B per lane and load, 64 rows side by side, activations from scalar registers. One load = 32 weights (nibbles); three 16 B loads = 128 weights (3 bits: 4 pieces of 12 B). Scales in their own load. VOP3 reads one scalar register on this GPU: keep the v_perm tables in vector registers (2, IQ4_XS 4).
- **Memory**: all four together 9.27 GiB = 3.1 GiB per card. NOT checked against balance's table; the coordinator's 11 GiB free is before buffers, and the head screen wants 0.35 more.
- **Order to build**: IQ3_S first (cheapest unpacking, 22 gate/up and 11 down tensors), then IQ3_XXS gate/up, IQ2_S, IQ2_XXS. Measured today (dsexp, bench_r1_v5, best arm) for gate+up: IQ2_S 32.6, IQ2_XXS 29.9, IQ3_XXS 49.5 us, against bounds of 12.4, 11.9, 15.6. IQ3_S is not in that log.
- **Down is a different problem**: IQ3_XXS down takes 41.8 us for 12.6 M weights = 22 lane instructions per weight. Decoding alone does not explain that; look for waiting (dependent loads, few reads in flight, reduction) before spending memory on it.
