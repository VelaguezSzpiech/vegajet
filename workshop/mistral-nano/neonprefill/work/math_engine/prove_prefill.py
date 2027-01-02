#!/usr/bin/env python3
"""Iron Rule math prover for NemoChonk prefill proposals against sealed 3x_mi50_gfx906, nemochonk_nano_tp3, and sealed baseline."""
import hashlib, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from engine import registry

def load_sealed():
    docs, entries = registry.snapshot(ROOT / "specs")
    hw = docs["hw/3x_mi50_gfx906.json"]
    model = docs["models/nemochonk_nano_tp3.json"]
    bpath = ROOT / "nemochonk_prefill_baseline.json"
    spath = ROOT / "nemochonk_prefill_baseline.sha256"
    raw = bpath.read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    expected = spath.read_text().strip().split()[0]
    if h != expected:
        raise RuntimeError(f"TAMPERED BASELINE: {h} != {expected}")
    base = json.loads(raw)
    return hw, model, base

def occupancy_waves_per_simd(hw, vgpr, lds_bytes, block_size):
    isa = hw["isa_constants"]
    w_vgpr = 1
    for row in hw["vgpr_occupancy_table"]:
        if row["vgpr_min"] <= vgpr <= row["vgpr_max"]:
            w_vgpr = row["waves_per_simd"]
            break
    waves_per_wg = math.ceil(block_size / isa["wavefront_size"])
    wgs_lds = isa["lds_bytes_per_cu"] // max(lds_bytes, 1) if lds_bytes > 0 else 40
    w_lds = (wgs_lds * waves_per_wg) / isa["simd_per_cu"]
    return min(w_vgpr, w_lds)

def hbm_eff(hw, waves_per_simd):
    pts = {p["waves_per_simd"]: p["efficiency"] for p in hw["hbm_efficiency_vs_waves_per_simd"]["points"]}
    w = max(1, min(6, int(waves_per_simd)))
    return pts[w]

def prove(proposal_path):
    hw, model, base = load_sealed()
    p = json.loads(Path(proposal_path).read_bytes())
    isa = hw["isa_constants"]
    bw_hbm = hw["min_gpu_hbm_bw_gbs"] * 1e9
    dp4a_peak = hw["compute_peaks_per_gpu"]["dp4a_int8_tops"] * 1e12
    fp32_peak = hw["compute_peaks_per_gpu"]["fp32_tflops"] * 1e12
    # Use honest measured rig BAR0 x8 bandwidth (6.85 GB/s per vegajet-iron-rule/SKILL.md)
    bar0_bw_real = 6.85e9
    bar0_lat_us = hw["pcie_bar0"]["sync_overhead_us_per_allreduce"]
    aql_us = hw["launch_overhead"]["aql_launch_us"]

    violations = []
    if p.get("chunk_size", 32) >= 64:
        violations.append("HARDWARE_RULE: chunk_size >= 64 is forbidden")
    if p.get("uses_64x64_gemm", False):
        violations.append("HARDWARE_RULE: 64x64 GEMM kernel is forbidden")

    # Compute baseline target bucket time
    bk = base["real40_p512_chunk32"]["kernels_per_chunk"]
    base_ms = 0.0
    for name in p["target_buckets"]:
        if name == "HOST_FLUSH_GAP":
            base_ms += base["real40_p512_chunk32"]["host_flush_gap_ms_per_chunk"]
        elif name in bk:
            base_ms += bk[name]["ms"]
        else:
            violations.append(f"unknown target bucket: {name}")

    min_floor_ms = 0.0
    for k in p["kernels"]:
        if k["vgpr"] > 64:
            violations.append(f"{k['name']}: vgpr {k['vgpr']} > 64")
        if k["lds_bytes"] > isa["lds_bytes_per_cu"]:
            violations.append(f"{k['name']}: lds {k['lds_bytes']} > {isa['lds_bytes_per_cu']}")
        if k["text_bytes"] > 24576:
            violations.append(f"{k['name']}: text_bytes {k['text_bytes']} > 24576")
        if k.get("spills", 0) != 0 or k.get("flat_load", 0) != 0:
            violations.append(f"{k['name']}: spills or flat_load nonzero")
        wps = occupancy_waves_per_simd(hw, k["vgpr"], k["lds_bytes"], k["block_size"])
        eff = hbm_eff(hw, wps)
        t_hbm_ms = k["hbm_bytes"] / (bw_hbm * eff) * 1e3
        t_dp4a_ms = k.get("ops_dp4a", 0) / dp4a_peak * 1e3
        t_fp32_ms = k.get("flops_fp32", 0) / fp32_peak * 1e3
        t_bar0_ms = (k.get("bar0_bytes_x8", 0) / bar0_bw_real) * 1e3 + k.get("bar0_syncs", 0) * bar0_lat_us * 1e-3
        t_aql_ms = k["dispatches"] * aql_us * 1e-3
        # Physical lower bound for this kernel across the chunk
        floor_k = max(t_hbm_ms, t_dp4a_ms, t_fp32_ms, t_bar0_ms, t_aql_ms)
        min_floor_ms += floor_k
        print(f"  kernel {k['name']:32s} wps={wps:.1f} hbm_eff={eff:.2f} floor={floor_k:.3f}ms "
              f"(hbm={t_hbm_ms:.3f} dp4a={t_dp4a_ms:.3f} fp32={t_fp32_ms:.3f} bar0={t_bar0_ms:.3f} aql={t_aql_ms:.3f})")

    claimed_after_ms = base_ms + p["expected_chunk_ms_delta"]
    if claimed_after_ms < min_floor_ms:
        violations.append(f"VIOLATES_ROOF: claimed_after_ms {claimed_after_ms:.3f} < physical floor {min_floor_ms:.3f}")
    if p["expected_chunk_ms_delta"] >= 0:
        violations.append("non-improving delta")

    verdict = "PROVED" if not violations else "DISPROVED"
    print(f"PROPOSAL {p['id']}: {verdict} | base={base_ms:.3f}ms -> claimed={claimed_after_ms:.3f}ms (floor={min_floor_ms:.3f}ms, delta={p['expected_chunk_ms_delta']:+.3f}ms)")
    for v in violations:
        print("  VIOLATION:", v)
    return 0 if verdict == "PROVED" else 2

if __name__ == "__main__":
    raise SystemExit(prove(sys.argv[1]))
