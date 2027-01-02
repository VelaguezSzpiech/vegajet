#!/usr/bin/env python3
"""Offline ISA audit comparing B/joint/latent/latent.isa against B/agents/latent/base.isa."""
import re
import sys
from pathlib import Path

LATENT_ISA = Path("/srv/dev-bulk/builds/m5n/fast/joint/latent/latent.isa")
BASE_ISA = Path("/srv/dev-bulk/builds/m5n/fast/agents/latent/base.isa")

def main() -> int:
    lat = LATENT_ISA.read_text()
    base = BASE_ISA.read_text()

    checks = []

    # 1. No flat instructions, no v_mul_lo_u32 / v_bfe_u64 in latent.isa
    flat_hits = re.findall(r"^\s*flat_", lat, re.M)
    mul32_vec = re.findall(r"^\s*v_mul_lo_u32\b", lat, re.M)
    bfe64_hits = re.findall(r"^\s*v_bfe_u64\b", lat, re.M)
    checks.append(("no flat_* in latent.isa", len(flat_hits) == 0, f"count={len(flat_hits)}"))
    checks.append(("no vector v_mul_lo_u32 in latent.isa", len(mul32_vec) == 0, f"count={len(mul32_vec)}"))
    checks.append(("no v_bfe_u64 in latent.isa", len(bfe64_hits) == 0, f"count={len(bfe64_hits)}"))

    # 2. v_add_f32 vX, 0, vY: 30 in reduce (0.0f + x[k]), 3 in ar_cells (0.0f + rank0), 1 in total = 0.0f + lds_sq[0]
    add0_cnt = len(re.findall(r"\bv_add_f32_e32 v\d+, 0, v\d+", lat))
    fma0_cnt = len(re.findall(r"\bv_fma_f32 v\d+, s\d+, v\d+, 0\b", lat))
    fmac_reduce_cnt = len(re.findall(r"\bv_fmac_f32_e32 v\d+, s\d+, v\d+", lat))
    mixlo_cnt = len(re.findall(r"\bv_fma_mixlo_f16 v\d+, s\d+, v\d+, v\d+", lat))
    checks.append(("34x (0.0f + x) v_add_f32 (30 reduce + 3 ar_cells + 1 total)", add0_cnt == 34, f"count={add0_cnt}"))
    checks.append(("3x e_k=0 v_fma_f32(...,0)", fma0_cnt == 3, f"count={fma0_cnt}"))
    checks.append(("24x e_k=1..8 v_fmac_f32", fmac_reduce_cnt == 24, f"count={fmac_reduce_cnt}"))
    checks.append(("3x e_k=9 v_fma_mixlo_f16", mixlo_cnt == 3, f"count={mixlo_cnt}"))

    # 3. 3-way wave_add XOR 32: 3x v_mul_f32, 3x ds_bpermute (0x80), 3x v_fmac_f32_e32 vA, vB, vB
    fmac_wave_cnt = len(re.findall(r"\bv_fmac_f32_e32 (v\d+), (v\d+), \2\b", lat))
    checks.append(("3x wave_add XOR-32 v_fmac_f32", fmac_wave_cnt == 3, f"count={fmac_wave_cnt}"))

    # Compare base.isa also uses v_fmac_f32_e32 for XOR-32 in latent branch (lines >= 1648)
    base_tail = "\n".join(base.splitlines()[1647:])
    base_fmac_wave_cnt = len(re.findall(r"\bv_fmac_f32_e32 (v\d+), (v\d+), \2\b", base_tail))
    checks.append(("base.isa latent branch also uses 3x XOR-32 v_fmac_f32", base_fmac_wave_cnt == 3, f"count={base_fmac_wave_cnt}"))

    # 4. DPP sequence for wave_add (3x row_mirror, 3x row_half_mirror [XOR 8], 3x row_half_mirror + 3x quad_perm:[3,2,1,0] [XOR 4],
    # 3x quad_perm:[2,3,0,1] [XOR 2], 3x quad_perm:[1,0,3,2] [XOR 1])
    rm = len(re.findall(r"v_mov_b32_dpp .* row_mirror row_mask:0xf bank_mask:0xf", lat))
    rhm = len(re.findall(r"v_mov_b32_dpp .* row_half_mirror row_mask:0xf bank_mask:0xf", lat))
    qp4 = len(re.findall(r"v_mov_b32_dpp .* quad_perm:\[3,2,1,0\] row_mask:0xf bank_mask:0xf", lat))
    qp2 = len(re.findall(r"v_mov_b32_dpp .* quad_perm:\[2,3,0,1\] row_mask:0xf bank_mask:0xf", lat))
    qp1 = len(re.findall(r"v_mov_b32_dpp .* quad_perm:\[1,0,3,2\] row_mask:0xf bank_mask:0xf", lat))
    # Note: store_q8_lane also emits 1x row_mirror, 2x row_half_mirror, 1x quad_perm:[3,2,1,0], 1x [2,3,0,1], 1x [1,0,3,2]
    checks.append(("DPP row_mirror count (3 wave_add + 1 q8)", rm == 4, f"count={rm}"))
    checks.append(("DPP row_half_mirror count (6 wave_add + 2 q8)", rhm == 8, f"count={rhm}"))
    checks.append(("DPP quad_perm:[3,2,1,0] count (3 wave_add + 1 q8)", qp4 == 4, f"count={qp4}"))
    checks.append(("DPP quad_perm:[2,3,0,1] count (3 wave_add + 1 q8)", qp2 == 4, f"count={qp2}"))
    checks.append(("DPP quad_perm:[1,0,3,2] count (3 wave_add + 1 q8)", qp1 == 4, f"count={qp1}"))

    # 5. Normalization constant 1.0f/768.0f = 0x3aaaaaab and FMA with eps
    has_inv768_lat = "v_fmac_f32_e32 v2, 0x3aaaaaab, v1" in lat
    has_inv768_base = "v_fmac_f32_e32 v8, 0x3aaaaaab, v7" in base_tail
    checks.append(("both ISAs use v_fmac_f32 with 0x3aaaaaab + eps", has_inv768_lat and has_inv768_base,
                   f"lat={has_inv768_lat}, base={has_inv768_base}"))

    # 6. Barrier and fence before LDS read
    has_barrier_fence = "s_waitcnt vmcnt(0) lgkmcnt(0)" in lat and "s_barrier" in lat
    checks.append(("waitcnt vmcnt(0) lgkmcnt(0) + s_barrier present", has_barrier_fence, str(has_barrier_fence)))

    # 7. ar_cells timeout constants 50000000 (0x2faf081 for >) and 1250 (0x4e2)
    has_timeouts = "0x2faf081" in lat and "0x4e2" in lat
    checks.append(("ar_cells timeout constants 0x2faf081 and 0x4e2", has_timeouts, str(has_timeouts)))

    all_ok = True
    for name, ok, info in checks:
        status = "PASS" if ok else "FAIL"
        print(f"{status}: {name} ({info})")
        if not ok:
            all_ok = False
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
