#!/usr/bin/env python3
"""
Phase 4 Deterministic SHA-256 Logit, Thermal (<70 C TMem @ 150W), and Zero-ECC Soak Harness
Supports both Tier 1 (llama-cli / llama-server) and Tier 2 (mi50_kfd_bench) workloads on N in {2, 3} MI50s.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone


def find_mi50_cards():
    cards = []
    for c in sorted(glob.glob("/sys/class/drm/card[0-9]*")):
        base = os.path.basename(c)
        if not base[4:].isdigit():
            continue
        dev = os.path.join(c, "device")
        try:
            ven = open(os.path.join(dev, "vendor")).read().strip().lower()
            did = open(os.path.join(dev, "device")).read().strip().lower()
        except OSError:
            continue
        if ven == "0x1002" and did in ("0x66a0", "0x66a1", "0x66a3"):
            bdf = os.path.basename(os.path.realpath(dev))
            hwmons = sorted(glob.glob(os.path.join(dev, "hwmon", "hwmon*")))
            cards.append({"card": base, "bdf": bdf, "dev": dev, "hwmon": hwmons[0] if hwmons else ""})
    cards.sort(key=lambda x: x["bdf"])
    return cards


def read_telemetry(cards):
    snap = []
    for c in cards:
        dev, h = c["dev"], c["hwmon"]
        def rint(p):
            try:
                return int(open(p).read().strip())
            except Exception:
                return -1

        ras_features = ""
        try:
            ras_features = open(os.path.join(dev, "ras", "features")).read().strip()
        except Exception:
            pass
        bad_pages = ""
        try:
            bad_pages = open(os.path.join(dev, "ras", "gpu_vram_bad_pages")).read().strip()
        except Exception:
            pass

        total_ue = total_ce = 0
        ras_blocks = {}
        for rf in sorted(glob.glob(os.path.join(dev, "ras", "*_err_count"))):
            bname = os.path.basename(rf).replace("_err_count", "")
            raw = ""
            try:
                raw = open(rf).read().replace("\n", " ").strip()
            except Exception:
                continue
            b_ue = b_ce = 0
            parts = raw.replace(":", " ").split()
            for i, p in enumerate(parts):
                if p == "ue" and i + 1 < len(parts):
                    b_ue = int(parts[i + 1])
                elif p == "ce" and i + 1 < len(parts):
                    b_ce = int(parts[i + 1])
            ras_blocks[bname] = {"ue": b_ue, "ce": b_ce}
            total_ue += b_ue
            total_ce += b_ce

        snap.append({
            "card": c["card"],
            "bdf": c["bdf"],
            "edge_c": rint(os.path.join(h, "temp1_input")) / 1000.0,
            "junc_c": rint(os.path.join(h, "temp2_input")) / 1000.0,
            "mem_c": rint(os.path.join(h, "temp3_input")) / 1000.0,
            "power_w": rint(os.path.join(h, "power1_input")) / 1e6,
            "power_cap_w": rint(os.path.join(h, "power1_cap")) / 1e6,
            "ras_features": ras_features,
            "bad_pages": bad_pages,
            "ras_blocks": ras_blocks,
            "umc_ue": total_ue,
            "umc_ce": total_ce,
        })
    return snap


def run_deterministic_sha256_iter(cmd, env, mode):
    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"Command failed rc={p.returncode}: {p.stderr[-500:]}")
    payload = p.stdout
    if mode == "tier1":
        # Strip llama-cli's animated "Loading model... <spinner>" banner; hash only prompt + generated tokens
        marker = "> "
        idx = payload.find(marker)
        if idx != -1:
            payload = payload[idx:]
        payload = payload.strip()
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return digest, dt, len(payload)
    # Tier 2: hash exact binary float32 GPU logits written by tier2_logit_runner if present
    cand_bin = "/tmp/soak_tier2_logits.bin"
    if os.path.exists(cand_bin):
        raw = open(cand_bin, "rb").read()
        digest = hashlib.sha256(raw).hexdigest()
        return digest, dt, len(raw)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return digest, dt, len(payload)


def main():
    ap = argparse.ArgumentParser(description="MI50 Deterministic SHA-256 & Zero-ECC Thermal Soak Harness")
    ap.add_argument("--iterations", type=int, default=5, help="Number of soak iterations")
    ap.add_argument("--max-tmem", type=float, default=70.0, help="Maximum allowed HBM2 TMem (C)")
    ap.add_argument("--max-cap-w", type=float, default=150.0, help="Required power1_cap ceiling (W)")
    ap.add_argument("--mode", choices=["tier1", "tier2"], default="tier1")
    ap.add_argument("--llama-cli", default="$MNT/coding/projects/mi50-clean/engines/llama-qwen4exp-mtp/bin/llama-cli")
    ap.add_argument("--model", default="$AI_MODELS/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")
    ap.add_argument("--kfd-bench", default="$MNT/coding/projects/mi50-clean/kfd-engine/build/mi50_kfd_bench")
    ap.add_argument("--out", default="$MNT/coding/projects/mi50-clean/benchmarks/phase4_soak_report.json")
    args = ap.parse_args()

    cards = find_mi50_cards()
    if not cards:
        print("FATAL: no MI50 cards detected", file=sys.stderr)
        sys.exit(1)

    n = len(cards)
    hip_devs = ",".join(str(i) for i in range(n))
    split = ",".join(["1"] * n)

    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = hip_devs
    env["GGML_HIP_NO_VMM"] = "1"
    env["LD_LIBRARY_PATH"] = f"$MNT/coding/opt/therock-7.12/lib:{env.get('LD_LIBRARY_PATH', '')}"

    if args.mode == "tier1":
        cmd = [
            args.llama_cli,
            "-m", args.model,
            "-ngl", "999",
            "-sm", "layer",
            "--tensor-split", split,
            "-fa", "on",
            "-c", "4096",
            "--seed", "42",
            "--temp", "0",
            "--top-k", "1",
            "-n", "96",
            "--single-turn",
            "--simple-io",
            "--no-show-timings",
            "--no-perf",
            "-p", "Explain why AMD gfx906 (Vega 20) benefits from glc=1 slc=1 streaming loads during decode GEMV:"
        ]
    else:
        cmd = [
            "$MNT/coding/projects/mi50-clean/kfd-engine/build/tier2_logit_runner",
            "--hsaco", "$MNT/coding/projects/mi50-clean/kfd-engine/build/mi50_megakernel.hsaco",
            "--ref-out", "/tmp/soak_tier2_ref.bin",
            "--cand-out", "/tmp/soak_tier2_logits.bin",
        ]

    pre_tel = read_telemetry(cards)
    baseline_sha = None
    peak_mem_c = 0.0
    peak_junc_c = 0.0
    peak_power_w = 0.0
    iters_log = []
    violations = []

    print(f"=== MI50 Soak Test ({args.mode}, N={n}, iters={args.iterations}, TMem<{args.max_tmem}C, Cap<={args.max_cap_w}W) ===")
    for it in range(1, args.iterations + 1):
        sha, dt, out_len = run_deterministic_sha256_iter(cmd, env, args.mode)
        tel = read_telemetry(cards)
        if baseline_sha is None:
            baseline_sha = sha
        sha_match = (sha == baseline_sha)
        if not sha_match:
            violations.append(f"iter {it}: SHA-256 mismatch {sha} != {baseline_sha}")

        for t in tel:
            peak_mem_c = max(peak_mem_c, t["mem_c"])
            peak_junc_c = max(peak_junc_c, t["junc_c"])
            peak_power_w = max(peak_power_w, t["power_w"])
            if t["mem_c"] >= args.max_tmem:
                violations.append(f"iter {it} {t['bdf']}: TMem={t['mem_c']}C >= {args.max_tmem}C")
            if t["power_cap_w"] > args.max_cap_w + 0.1:
                violations.append(f"iter {it} {t['bdf']}: power_cap={t['power_cap_w']}W > {args.max_cap_w}W")
            if t["umc_ue"] > 0 or t["umc_ce"] > 0:
                violations.append(f"iter {it} {t['bdf']}: ECC error total_ue={t['umc_ue']} total_ce={t['umc_ce']}")
            if not t.get("ras_features") or "0x0" in t.get("ras_features", ""):
                violations.append(f"iter {it} {t['bdf']}: RAS/ECC disabled ({t.get('ras_features')})")
            if t.get("bad_pages"):
                violations.append(f"iter {it} {t['bdf']}: non-empty gpu_vram_bad_pages")

        print(f"  [iter {it}/{args.iterations}] dt={dt:.2f}s sha256={sha[:16]} match={sha_match} "
              f"mem_c={[t['mem_c'] for t in tel]} junc_c={[t['junc_c'] for t in tel]} "
              f"ue={[t['umc_ue'] for t in tel]} ce={[t['umc_ce'] for t in tel]}")
        iters_log.append({
            "iter": it,
            "duration_s": round(dt, 3),
            "sha256": sha,
            "deterministic_match": sha_match,
            "output_bytes": out_len,
            "telemetry": tel,
        })

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "mi50_count": n,
        "iterations": args.iterations,
        "baseline_sha256": baseline_sha,
        "peak_tmem_c": peak_mem_c,
        "peak_tjunc_c": peak_junc_c,
        "peak_power_w": peak_power_w,
        "max_tmem_limit_c": args.max_tmem,
        "power_cap_limit_w": args.max_cap_w,
        "status": "PASS" if not violations else "FAIL",
        "violations": violations,
        "pre_telemetry": pre_tel,
        "iterations_log": iters_log,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"=== SOAK STATUS: {report['status']} (peak TMem={peak_mem_c:.1f}C, peak TJunc={peak_junc_c:.1f}C, report={args.out}) ===")
    if violations:
        for v in violations:
            print(f"  VIOLATION: {v}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
