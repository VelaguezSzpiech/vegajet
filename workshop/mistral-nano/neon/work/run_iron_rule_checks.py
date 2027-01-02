#!/usr/bin/env python3
"""Execute every Iron Rule check, proof, offload simulation, and shard audit.
Records exact commands, exit codes, and JSON outputs for FORECAST.md."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MATH = ROOT / "math_engine"
VJ_MATH = MATH / "vj-math"
sys.path.insert(0, str(MATH))

from engine import bounded, equations, registry


def run_cmd(label, cmd):
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60)
    out = p.stdout.strip()
    try:
        parsed = json.loads(out)
    except Exception:
        parsed = out
    return {
        "label": label,
        "cmd": " ".join(str(x) for x in cmd),
        "exit_code": p.returncode,
        "stdout": parsed,
        "stderr": p.stderr.strip(),
    }


def main():
    results = []

    # 1. Spec lock verification & listing
    results.append(run_cmd(
        "seal_verify",
        [sys.executable, str(MATH / "tools" / "seal_specs.py"), "--verify"],
    ))
    results.append(run_cmd(
        "vj_math_list",
        [sys.executable, str(VJ_MATH), "list"],
    ))

    # 2. vj-math offload on rebuilt nemochonk_nano_tp3 (f=0.0 resident vs f=0.10 cpu_moe / pcie_stream)
    for mode, frac in (("cpu_moe", 0.0), ("cpu_moe", 0.1), ("pcie_stream", 0.1)):
        results.append(run_cmd(
            f"offload_m5n_{mode}_f{frac}",
            [sys.executable, str(VJ_MATH), "offload", "--hw", "3x_mi50_gfx906",
             "--model", "nemochonk_nano_tp3", "--mode", mode, "--offload-frac", str(frac), "--batch", "1"],
        ))

    # 3. Fail-closed prove attempt on nemochonk_nano_tp3 (demonstrates why unmeasured model returns exit 3)
    results.append(run_cmd(
        "prove_m5n_unmeasured_fail_closed",
        [sys.executable, str(VJ_MATH), "prove", "--hw", "3x_mi50_gfx906",
         "--model", "nemochonk_nano_tp3", "--proposal", "proposals/m5n_k1_gdp_stream.json"],
    ))

    # 4. Static scalar verify-code checks on NemoChonk kernel proposals (0=DIAGNOSTIC_ONLY, 2=DISPROVED on L1I >16KiB)
    for prop_path in (
        "proposals/m5n_k1_gdp_stream.json",
        "proposals/m5n_k2_mxfp4_expert.json",
        "proposals/m5n_k3_l1i_violation.json",
        "proposals/m5n_k4_prefill_q8_gemm.json",
    ):
        pobj = json.loads((ROOT / prop_path).read_text(encoding="utf-8"))
        k = pobj["kernels"][0]
        results.append(run_cmd(
            f"verify_code_{pobj['id']}",
            [sys.executable, str(VJ_MATH), "verify-code", "--proposal", prop_path,
             "--actual-vgpr", str(k["vgpr"]), "--actual-spills", "0",
             "--actual-dispatches", str(k["dispatches"]), "--actual-grid", str(k["grid"]),
             "--actual-text-bytes", str(k["text_bytes"])],
        ))

    # 5. Sealed hardware physics equations (occupancy + roofline + L1I penalty) on NemoChonk proposals
    host_bundle = registry.load_host_bundle("nemochonk_nano_tp3", "3x_mi50_gfx906")
    hw, model = host_bundle.hw, host_bundle.model
    kernel_physics = []
    for prop_path in (
        "proposals/m5n_k1_gdp_stream.json",
        "proposals/m5n_k2_mxfp4_expert.json",
        "proposals/m5n_k3_l1i_violation.json",
        "proposals/m5n_k4_prefill_q8_gemm.json",
    ):
        pobj = json.loads((ROOT / prop_path).read_text(encoding="utf-8"))
        k = pobj["kernels"][0]
        occ = equations.calc_occupancy(hw, k["vgpr"], k["sgpr"], k["lds_bytes"] + k["dynamic_lds_bytes"], k["block_size"])
        t = equations.calc_kernel_time_us(hw, k)
        kernel_physics.append({"proposal_id": pobj["id"], "kernel": k["name"], "occupancy": occ, "timing_us": t})

    # 6. Iron Rule dense_shard_audit on sealed nemochonk_nano_tp3 replicated sites (+ counterfactual shared_experts / latent_up)
    shard_groups = [
        {"site": "router_gate_f32 (own collective)", "patterns": ["blk.N.ffn_gate_inp.weight"], "layers": 28, "per_layer_sites": 1},
        {"site": "latent_down_q8 (own collective)", "patterns": ["blk.N.ffn_latent_down.weight"], "layers": 28, "per_layer_sites": 1},
        {"site": "latent_up_q8 (own collective)", "patterns": ["blk.N.ffn_latent_up.weight"], "layers": 28, "per_layer_sites": 1},
        {"site": "latent_up_q8 (riding shared-expert AR, 0 extra colls)", "patterns": ["blk.N.ffn_latent_up.weight"], "layers": 28, "per_layer_sites": 0},
        {"site": "sattn_kv_plus_indexer (own collective)", "patterns": [
            "blk.SATTN.attn_k.weight", "blk.SATTN.attn_v.weight",
            "blk.N.indexer.attn_q_b.weight", "blk.N.indexer.attn_k.weight", "blk.N.indexer.proj.weight",
        ], "layers": 8, "per_layer_sites": 1},
    ]
    shard_audit = bounded.dense_shard_audit(hw, model, shard_groups, tp=3, collective_us=equations.LL_COLLECTIVE_US)
    # Also evaluate MTP eh_proj (20.054 MB, 1 layer) and counterfactual shared_experts (26.739 MB/layer) at eta=1.0 and eta=0.782
    extra_sites = []
    for name, b_layer, layers in (
        ("shared_experts (26.74 MB/layer, 28 layers, eta=1.0)", 26738688, 28),
        ("shared_experts (26.74 MB/layer, 28 layers, eta=0.782)", 26738688, 28),
        ("mtp_eh_proj (20.05 MB, 1 layer, eta=1.0)", 20054016, 1),
        ("mtp_eh_proj (20.05 MB, 1 layer, eta=0.782)", 20054016, 1),
        ("router_gate_f32 (6.29 MB/layer, 28 layers, eta=0.782)", 6291456, 28),
    ):
        eta = 0.781833 if "0.782" in name else 1.0
        res = equations.dense_shard_site(hw, b_layer, tp=3, sites=1, collective_us=equations.LL_COLLECTIVE_US, eta=eta)
        extra_sites.append({"site": name, "layers": layers, "eta": eta, **res,
                            "net_ms_per_token": res["net_us"] * layers / 1000.0,
                            "verdict": "NET_POSITIVE" if res["net_positive"] else "NET_NEGATIVE"})

    # 7. Shared-mechanism rig proofs against sealed w33_anchors (DS41 proxy — explicitly labeled as rig proxy!)
    for label, prop in (
        ("rig_proxy_fusion_chain_proved", "math_engine/radical_examples/fusion_gu_m12_act_repeat128.json"),
        ("rig_proxy_async_bar0_proved", "math_engine/radical_examples/async_bar0_wob_ar_repeat128.json"),
        ("rig_proxy_phrase_mtp_proved", "math_engine/radical_examples/phrase_mtp_prose64_M4.json"),
        ("rig_proxy_prefill_trim_proved", "math_engine/examples/proved_prefill_grid_trim.json"),
        ("rig_proxy_ep3_dispatches_disproved", "math_engine/examples/disproved_ep3_120_dispatches.json"),
    ):
        results.append(run_cmd(
            label,
            [sys.executable, str(VJ_MATH), "prove", "--hw", "3x_mi50_gfx906",
             "--model", "ds41_giga_fitq_tp3", "--proposal", prop],
        ))

    report = {
        "cli_runs": results,
        "nemochonk_kernel_physics": kernel_physics,
        "nemochonk_dense_shard_audit": shard_audit,
        "nemochonk_extra_shard_checks": extra_sites,
    }
    (ROOT / "iron_rule_outputs.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== IRON RULE CLI RUN SUMMARY ===")
    for r in results:
        st = r["stdout"].get("verdict") or r["stdout"].get("status") if isinstance(r["stdout"], dict) else r["stdout"][:60]
        extra = ""
        if isinstance(r["stdout"], dict):
            if "tok_s" in r["stdout"]:
                extra = f" tok_s={r['stdout']['tok_s']:.1f} bottleneck={r['stdout']['bottleneck']}"
            elif "proof" in r["stdout"]:
                m = r["stdout"]["proof"].get("metrics", {})
                if m.get("proposed_tok_s"):
                    extra = f" {m['baseline_tok_s']:.1f}->{m['proposed_tok_s']:.1f} tok/s ({m['gain_pct']:+.2f}%)"
                elif r["stdout"]["proof"].get("disproof_reasons"):
                    extra = f" reasons={r['stdout']['proof']['disproof_reasons'][:2]}"
            elif "violations" in r["stdout"]:
                extra = f" violations={r['stdout']['violations']}"
            elif "error" in r["stdout"]:
                extra = f" error={r['stdout']['error']}"
        print(f"  rc={r['exit_code']} | {r['label']:36s} | status={st}{extra}")

    print("\n=== NEMOCHONK KERNEL PHYSICS (SEALED 3x_mi50_gfx906) ===")
    for kp in kernel_physics:
        o, t = kp["occupancy"], kp["timing_us"]
        print(f"  {kp['proposal_id']:40s} | waves/SIMD={o['active_waves_per_simd']:.1f} occ_eta={o['hbm_efficiency']:.2f} "
              f"HBM={t['t_hbm_us']/1e3:.2f}ms VALU={t['t_valu_us']/1e3:.2f}ms L1I={t['t_l1i_us']/1e3:.2f}ms total={t['total_us']/1e3:.2f}ms ({t['limiting_bound']})")

    print("\n=== NEMOCHONK DENSE SHARD AUDIT (LIVE G3 12.80 us LL-BAR0, 839.7 GB/s) ===")
    for s in shard_audit:
        print(f"  {s['site']:54s} | {s['replicated_bytes_per_layer']/1e6:5.2f} MB/L | save={s['saving_us_per_layer']:5.2f}us vs coll={s['collective_us_per_layer']:5.2f}us -> net={s['net_us_per_layer']:+6.2f}us/L ({s['net_ms_per_token']:+.3f}ms) | {s['verdict']}")
    for s in extra_sites:
        print(f"  {s['site']:54s} | {s['replicated_bytes']/1e6:5.2f} MB/L | save={s['saving_us']:5.2f}us vs coll={s['collective_us']:5.2f}us -> net={s['net_us']:+6.2f}us/L ({s['net_ms_per_token']:+.3f}ms) | {s['verdict']}")


if __name__ == "__main__":
    main()
