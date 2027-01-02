# SPDX-License-Identifier: AGPL-3.0-only
"""DERIVED bytes and ESTIMATE times of one draft step and one multi-row verify step (DFly2.1 on three MI50).
Every assumption is a constant below; lane rule owns the gate model, this only picks the draft length."""
MiB, D = 2 ** 20, 3072
BW = 840e9            # B/s per card, measured copy/read speed of this rig (2.52 TB/s for three)
VCOLS = 2816          # value columns of a sparse layer on card 0 (the largest share)
VOCAB = 40320         # vocabulary share of card 0
EXCH = 6e-6           # s per small exchange, ESTIMATE
LINK = 6.85e9         # B/s, MEASURED x8 link in MEASURED_LESSONS.md
M = 7                 # DFly2.1 draft slots (the target also verifies the bonus)
DENSE_READ = 7.6e9    # B per target step, all cards (COMMON.md)
# DERIVED from en.experts.tsv, 42 target tokens, nonoverlapping complete blocks,
# as in math lane reuse.py: for each layer, union size times bytes per expert,
# summed then averaged over blocks. Optimistic: rejected routes need not look like this.
GROUPED_EXPERT_BYTES = (0, 2007171072, 3271204279, 4142042990, 5153880269,
                        5912895744, 6778902528, 7464658944, 8124464333)
RATE = 24e12          # FLOP/s of three cards on packed dense work, ESTIMATE (about 0.6 of FP32 peak)
FLOPS_ROW = 22.6e9


def draft_bytes():
    b = lambda r, c: r * c * 2
    # The loader stores all 32 sparse heads to support stripes. DraftProgram
    # touches only the local 11 in the mirrored region, including q_b and k_b.
    layer = (b(1024, D) + b(576, D) + b(VCOLS, 1024) + b(VCOLS // 256 * 192, 512) + b(VCOLS, 512) + b(VCOLS, D) + b(D, VCOLS)
             + b(3072, D) * 2 + b(D, 3072))
    history = 2048 * 1152
    fusion = b(D, 2 * D)
    base_logits = b(VOCAB, D)
    lc_slot = b(1024, 2 * D) * 2 + b(128, 1024) + b(VOCAB, 128)    # gate/up split by rows, vocabulary by rows
    return {"layers": 5 * layer, "history": 5 * history, "fusion": fusion, "base_logits": base_logits, "lc": 7 * lc_slot}


def draft_seconds():
    # Sequential all-peer sums (no overlap). Two outgoing copies share the x8
    # uplink. No protocol overhead included in the large-payload floor.
    large = max(EXCH, 2 * M * D * 4 / LINK)
    return sum(draft_bytes().values()) / BW + 10 * large + 2 * M * EXCH


def verify_seconds(rows, lat=0.0):
    if not 1 <= rows <= 8:
        raise ValueError('DFly2.1 verify uses 1..8 rows')
    read = DENSE_READ + GROUPED_EXPERT_BYTES[rows]
    return max(read / (3 * BW), rows * FLOPS_ROW / RATE) + lat


def tokens(p, drafts):
    return 1 + sum(p ** k for k in range(1, drafts + 1))


def main():
    b = draft_bytes()
    print("draft bytes per card (DERIVED), MiB:", {k: round(v / MiB, 1) for k, v in b.items()}, "total", round(sum(b.values()) / MiB))
    print("DERIVED reads %.3f ms at 840 GB/s; 10 unoverlapped all-peer sums >=%.3f ms on x8" %
          (sum(b.values()) / BW * 1e3, 10 * 2 * M * D * 4 / LINK * 1e3))
    print("draft ESTIMATE (no launch overhead) %.2f ms; one-row target floor %.2f ms" % (draft_seconds() * 1e3, verify_seconds(1) * 1e3))
    print("verify ESTIMATE ms by rows (perfect grouping of English target routes):", [round(verify_seconds(r) * 1e3, 2) for r in range(1, 9)])
    plain = 1 / verify_seconds(1)
    print("plain floor %.0f tok/s" % plain)
    # p = per-slot acceptance given the earlier ones; 0.82 / 0.72 reproduce the DFly2 (Hy4) block means of 3.96 / 3.13
    for extra in (0.0, 6e-3):   # fixed launch and sync time of a target step; 6 ms stands for a young engine
        for p in (0.55, 0.72, 0.82, 0.92):
            row = [tokens(p, L) / (verify_seconds(L + 1, extra) + (draft_seconds() if L else 0)) for L in range(8)]
            row[0] = 1 / verify_seconds(1, extra)
            best = max(range(8), key=lambda L: row[L])
            print("fixed %.0f ms p %.2f: best L=%d %.0f tok/s (%.2fx of no draft), L=7 %.0f" %
                  (extra * 1e3, p, best, row[best], row[best] / row[0], row[7]))


if __name__ == "__main__":
    main()
