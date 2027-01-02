#!/usr/bin/env python3
"""Lines of x (64 bytes, scalar loads) that all waves of a launch fetch per cycle of the card. us MEASURED (prefill/work/cards/micro32-c0, v7-128-c0, own ov1); the rest DERIVED.
Full arithmetic needs 240 SIMDs / 4.24 cycles / 16 multiply-adds per line = 3.54 lines per cycle with one row per lane, 1.77 with two rows per lane."""
R = [("r1t32 7168x3072, 32 tokens, unsplit", 112, 3072, 32, 1, 763.2), ("r2t16 7168x3072, 32 tokens, unsplit", 112, 3072, 16, 2, 523.8), ("r1t32 split 1024", 336, 1024, 32, 1, 279.6), ("r1t32 split 512", 672, 512, 32, 1, 213.6),
     ("r1t32 split 256", 1344, 256, 32, 1, 234.4), ("ov1 1536x3072, 96 rows", 864, 256, 32, 1, 174.6), ("ov1 1536x3072, 128 rows", 576, 512, 32, 1, 229.4), ("gate|q_a|ik 6656x3072, 128", 2496, 512, 32, 1, 627.9),
     ("out 3072x5632, 128", 2112, 512, 32, 1, 594.8), ("out 3072x2816, 128", 1152, 470, 32, 1, 328.9)]
print(f"{'launch':40}{'waves':>6}{'us':>8}{'lines/cycle':>13}{'cycles per column and wave':>28}{'arithmetic':>12}")
for n, w, c, t, r, us in R:
    clk = us * 1725; lines = w * c * t / 16; f = w * c * t * r; per = clk / c / max(1, w / 960)
    print(f"{n:40}{w:6}{us:8.1f}{lines / clk:13.2f}{per:28.0f}{100 * f * 4.24 / 240 / clk:11.0f}%")
