#!/usr/bin/env python3
"""Lane-utilisation table for DS41-1214 per-GPU GEMV shapes (gfx906 wave64, one dwordx4 = 16 B/lane/load)."""
import math
rows = [  # name, K per GPU, bytes per weight, comment
 ("w1/w3 routed  (Q2 g64, K=hidden)", 5120, 2.5/8), ("w2 routed (Q3 g64, K=d_ff/TP=768)", 768, 3.5/8),
 ("shared w1/w3 (W4, K=5120)", 5120, 0.5625), ("shared w2 (W4, K=768)", 768, 0.5625),
 ("wq_a (FP8, K=5120)", 5120, 1.0), ("wq_b (FP8, K=q_lora=1280)", 1280, 1.0), ("wq_b (W4, K=1280)", 1280, 0.5625),
 ("wkv (FP8, K=5120)", 5120, 1.0), ("wo_a (FP8, K=4096/group)", 4096, 1.0), ("wo_b (W4, K=3072 = 3 groups x 1024)", 3072, 0.5625),
 ("wo_b rank2 (W4, K=2048 = 2 groups)", 2048, 0.5625), ("LM head (FP8, K=5120)", 5120, 1.0),
 ("markov row (fp16, rank 256)", 256, 2.0), ("indexer wq_b (FP8, K=1280)", 1280, 1.0)]
print(f"{'tensor':44s} {'B/row':>7s} {'x4':>4s} | util@64  @32  @16  @8  @4 lanes/row  | best pow2")
for n, K, b in rows:
    B = K * b; x4 = math.ceil(B / 16)
    u = {}
    for L in (64, 32, 16, 8, 4):
        it = math.ceil(x4 / L); u[L] = x4 / (it * L)
    best = max(u, key=lambda L: (round(u[L], 3), -abs(L - 8)))
    print(f"{n:44s} {B:7.0f} {x4:4d} | " + "  ".join(f"{u[L]*100:4.0f}%" for L in (64, 32, 16, 8, 4)) + f"  | {best} ({u[best]*100:.0f}%)")
print("vocab shard rows:", [43094, 43093, 43093], "mod 64 =", [r % 64 for r in (43094, 43093, 43093)], " pad-to-64 ->", math.ceil(43094/64)*64)
print("AR tiles (256-row tile): hidden 5120 ->", 5120//256, "tiles/token; M=3 ->", 3*20, " M=6 ->", 6*20, "(limit 64: kPeerFlagU32Stride=1024, tile&63)")
