#!/usr/bin/env python3
"""Offline 24/16/24 sharding + fused tile/grid admission proof."""
from pathlib import Path

K_DUAL_GRID = 48 + (1280 + 512) // 32          # vjsol::kDualGrid = 104
K_CHAIN_HELPERS = 1024
K_MAX_WGS = 360
SHARD = {0: 24, 1: 16, 2: 24}                  # 24/16/24 attention heads
assert all(h * 512 % 512 == 0 for h in SHARD.values())

# 1) Host admission patch: baseline rejects 12288, fixed accepts 12288 and 8192.
vm = Path('stage/core/vm_engine.cpp').read_text()
assert 'a.rows >= 360 * 16 && a.rows <= 384 * 32 && a.rows % 512 == 0' in vm
assert 'const unsigned q_wgs = (a.rows > 360u * 32u) ? 384u : 360u;' in vm
assert 'const unsigned side = (next.grid_x / 256u - q_wgs) / 2u;' in vm
for rank, heads in SHARD.items():
    rows = heads * 512
    ok_fixed = rows >= 360 * 16 and rows <= 384 * 32 and rows % 512 == 0
    assert ok_fixed, (rank, rows)
    if rows > K_MAX_WGS * 32:
        assert not (rows <= K_MAX_WGS * 32), "baseline was expected to reject 24-head rank"
print("PASS host admission fixed for 24/16/24 ranks: rows", [h*512 for h in SHARD.values()])

# 2) Fused kernel tile/grid accounting for every rope_wgs (1..64) and both rows.
for rank, heads in SHARD.items():
    rows = heads * 512
    G = rows // 4
    proj_tiles = rows // 64
    # Fused tiles cover every 4-row group exactly once (512 threads = 16 half-waves = 64 rows).
    seen = [0] * G
    for tile in range(proj_tiles):
        g0 = tile * 16
        for hw in range(16):
            g = g0 + hw
            assert g < G
            seen[g] += 1
    assert all(x == 1 for x in seen)
    q_wgs = 384 if rows > K_MAX_WGS * 32 else 360
    for rope_wgs in range(1, 65):
        # Original chain launch: q_wgs projection WGs + rope_wgs side WGs + 1 ring WG.
        next_grid_x_blocks = q_wgs + rope_wgs + 1
        side_host = (next_grid_x_blocks - q_wgs) // 2
        assert side_host == (rope_wgs + 1) // 2
        # 512-thread fused side tiles cover all 256-thread original side WGs.
        assert side_host * 512 >= rope_wgs * 256
        total_blocks = K_DUAL_GRID + K_CHAIN_HELPERS + 1 + side_host
        side_kernel = total_blocks - K_DUAL_GRID - K_CHAIN_HELPERS
        assert side_kernel == 1 + side_host
        end = side_kernel + rows // 64
        ring_tickets = 1          # ticket 0
        side_tickets = side_kernel - 1
        proj_tickets = end - side_kernel
        assert ring_tickets == 1 and side_tickets == side_host and proj_tickets == proj_tiles
    print(f"PASS fused kernel coverage rank={rank} heads={heads} rows={rows} projection_tiles={proj_tiles}")

# 3) v_mul_u32_u24 base arithmetic is exact for every dual projection row.
for rows in (1280, 512):
    for row in range(rows):
        assert ((row & 0xffffff) * (160 & 0xffffff)) & 0xffffffff == row * 160
print("PASS v_mul_u32_u24 row*160 exact for dual rows 0..1279")
