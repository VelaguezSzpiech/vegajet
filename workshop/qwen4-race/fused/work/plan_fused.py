#!/usr/bin/env python3
"""Fused plan: Neon's merged launches with the claude lane's measured kernels and MTP. Times in us, slowest card (12 of 32 value heads).
M = MEASURED on card 1 (claude/work/bench/kernels1_card1_1201.log), D = DERIVED from it, E = ESTIMATE. A forecast, not a proof."""
FLOOR, SH = 4.1, .375                                   # M: launch with almost no work; share of the slowest card
part = lambda t: FLOOR + SH * (t - FLOOR)               # D: the card's share of a measured kernel
qkvz, gdn, out, down1, up1 = part(27.8), part(18.9), part(19.8), 5.0, 10.9
route, e_up, e_down = 8.0, part((16.8 + 19.4) / 2), part((11.0 + 13.0) / 2)   # route E, others D
HEAD = 572.1 / 3 / (572.1 / 694) + 2 * FLOOR + 10       # D from M: head 694 us on one card
def layer(exchange, ahead, fused):
    """exchange: net cost of card-to-card transfer; ahead: us saved per dependent launch by loading weights early."""
    if not fused:                                       # claude plan: a launch per stage, exchange joined with the norm
        launches = 12
        t = 2 * (down1 + up1 + exchange + 0) + qkvz + gdn + out + route + e_up + e_down
        return t - (launches - 2) * ahead, launches
    # Neon steps 2-5: product + push + residual + norm + mix down + mix up in one launch, three on-card waits of 0.5 us (E)
    site = exchange + 3 * .5 + (down1 - FLOOR + 1.9) + (up1 - FLOOR)          # mix down: 2.26 MB at 0.8 MB/us instead of the bare difference
    return out + e_down + 2 * site + qkvz + gdn + route + e_up - 4 * ahead, 6
print(f"{'':44s}us/layer launches   raw ms  tok/s | MTP 3: ms, tok/s at 3.20 (M, one chat) and 2.45 (Neon) tokens per step")
for name, a in (("claude plan, no early loading", (9.8, 0, 0)), ("claude plan, early loading", (9.8, 1.8, 0)),
                ("fused, exchange as in Nano (9.8)", (9.8, 0, 1)), ("fused, exchange overlapped (6.0)", (6.0, 0, 1)),
                ("fused + early loading, exchange 9.8", (9.8, 1.8, 1)), ("fused + early loading, exchange 6.0", (6.0, 1.8, 1))):
    t, n = layer(*a)
    raw = 40 * t + HEAD + 50
    mtp = raw + 1570 + 3 * (t + HEAD + 15)              # rows 2..4: D, from claude/work/plan250.py; a draft is one layer, the head and eh_proj
    print(f"{name:44s}{t:7.1f} {n:7d} {raw / 1e3:9.2f} {1e6 / raw:6.0f} | {mtp / 1e3:6.2f} {3.2e6 / mtp:6.0f} {2.45e6 / mtp:6.0f}")

print("\nTargets 280 raw and 500 with MTP (3.20 tokens per step):")
t = (1e6 / 280 - HEAD - 50) / 40
print(f"  280 raw needs {t:.1f} us per layer; best case above {layer(6.0, 1.8, 1)[0]:.1f}")
t2 = (3.2e6 / 500 - 1570 - 45 - 50 - 4 * HEAD) / 43
print(f"  500 MTP needs {t2:.1f} us per layer")
for n in (3.2, 2.8, 2.45, 2.2): print(f"  at 280 raw and {n} tokens per step: MTP {n * 1e6 / (40 * t + HEAD + 50 + 1570 + 3 * (t + HEAD + 15)):.0f}")
# Prefix cache, slowest card: 30 states of 12 heads, 11 attention caches
state = 30 * 12 * 128 * 128 * 4 + 30 * 4 * 24 * 128 * 4
row = 11 * (1024 + 1024 + 256 + 64)
for p in (1127, 8000): print(f"  cached prompt of {p}: {(state + p * row) / 1e6:.0f} MB to copy per card")
