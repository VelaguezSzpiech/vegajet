# Weights unpacked once for 64 tokens (dense Q5_K of the prompt)
Now a wave owns 64 weight rows and 16 tokens: 512 multiply-adds per 32 weights and about 110 other vector instructions, mostly unpacking.
A group now has four waves on the same 64 rows, 16 tokens each. Each wave unpacks a quarter of the next 32 weights of every row (input quads q and q+4)
into local memory; all four read the 32 values back. About 50 other vector instructions remain per 512 multiply-adds.
Two buffers of 8 KB, one barrier per 32 inputs. Between barrier g and g+1 the waves write buffer (g+1)&1 and read buffer g&1. The barrier makes sure that
step g is written completely and that nobody still reads step g-1, whose buffer is overwritten next. All waves pass the same number of barriers,
also those without tokens (last group of a launch) and without a live row.
Inputs are loaded 4 tokens ahead. Same products, same order: per 256 inputs, then over the blocks. No sums in local memory any more.
Used for q5k_1280, q5k_2048, q5k_3072, q5k_4096 (attention) and gate, up and Down of the shared expert (gu, dn: jobs that follow each other). Below three
blocks of 16 tokens the old launch stays. gate and up are one launch with two matrices, wz = bytes between them modulo 2^64.
Values: work/sh/same.log (modules of pre36, real Q5_K weights of the output matrix; the shared expert ran with those weights, not with its own).
Addresses, arguments, every launch: work/scr/ends-bounds37.log, modes 12 and 13. Races with the second queue: work/scr/order37.log.
Claim: traced time of each launch on card 0 times the simulated gain, less 3 percent. No claim for the shared expert of the other cards' rows and for q5k_2048.
Off by default, switch bit 0x4000. Refuted: any difference, or a paired range that contains 0.
