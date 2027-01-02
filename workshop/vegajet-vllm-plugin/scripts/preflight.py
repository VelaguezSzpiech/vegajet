#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only offline preflight for vegajet-vllm-plugin (zero GPU/KFD access)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

REQUIRED_ROCM102_SONAMES = (
    "libamdhip64.so.7",
    "libhiprtc.so.7",
    "libhipblas.so.3",
    "librocblas.so.5",
    "libhipblaslt.so.1",
    "libhipsparse.so.4",
    "libhipsolver.so.1",
    "librocsolver.so.0",
    "libhipsparselt.so.0",
    "libMIOpen.so.1",
    "libhipfft.so.0",
    "libhiprand.so.1",
    "librocrand.so.1",
    "libamd_smi.so.27",
    "librocprofiler-register.so.0",
    "libroctx64.so.4",
    "libhsa-runtime64.so.1",
    "librocm-core.so.1",
)

EXPECTED_SHARDS = (
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
)


def check_rocm_abi(rocm_dir: Path, tensile_dir: Path | None = None) -> tuple[bool, list[str]]:
    lib_dir = rocm_dir / "lib"
    if not lib_dir.is_dir():
        return False, [f"missing ROCm lib dir: {lib_dir}"]
    missing = [s for s in REQUIRED_ROCM102_SONAMES if not (lib_dir / s).exists()]
    tdir = tensile_dir if tensile_dir is not None else (lib_dir / "rocblas" / "library")
    has_tensile = any(tdir.glob("*gfx906*.dat")) if tdir.is_dir() else False
    issues = []
    if missing:
        issues.append(f"missing ROCm 10.2 SONAMEs in {lib_dir}: {', '.join(missing)}")
    if not has_tensile:
        issues.append(f"missing gfx906 Tensile files in {tdir}")
    ver_file = rocm_dir / ".info" / "version"
    if ver_file.is_file():
        ver = ver_file.read_text().strip()
        if not ver.startswith("10.2"):
            issues.append(f"ROCm version {ver} != 10.2.x at {rocm_dir}")
    return len(issues) == 0, issues


def check_model_shards(model_dir: Path) -> tuple[bool, list[str]]:
    issues = []
    for name in EXPECTED_SHARDS:
        p = model_dir / name
        if not p.is_file() or p.stat().st_size == 0:
            issues.append(f"missing or empty shard: {p}")
    return len(issues) == 0, issues


def check_assets_manifest(assets_dir: Path, manifest_path: Path) -> tuple[bool, list[str]]:
    issues = []
    if not manifest_path.is_file():
        return False, [f"missing manifest: {manifest_path}"]
    for line in manifest_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, fname = line.split("  ", 1)
        p = assets_dir / fname
        if not p.is_file():
            issues.append(f"missing asset: {p}")
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != expected:
            issues.append(f"digest mismatch for {fname}: got {h.hexdigest()} expected {expected}")
    return len(issues) == 0, issues


def check_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) != 0


def check_topology() -> dict[str, str]:
    topo_path = Path("/run/mi50/topology.env")
    out: dict[str, str] = {}
    if topo_path.is_file():
        for line in topo_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"')
    return out


def check_guard_services() -> dict[str, str]:
    res = {}
    for svc in ("gpuq", "gpuq-safety", "mi50-guard", "mi50-vrmem1-watch"):
        try:
            r = subprocess.run(
                ["systemctl", "is-active", svc],
                capture_output=True,
                text=True,
                timeout=3,
            )
            res[svc] = r.stdout.strip() or f"rc={r.returncode}"
        except Exception as exc:  # noqa: BLE001
            res[svc] = f"error:{exc}"
    return res


def check_clearance(checkpoint_path: Path | None) -> tuple[bool, str]:
    import datetime as dt  # noqa: PLC0415

    if checkpoint_path is None or not checkpoint_path.is_file():
        return False, "no clearance checkpoint provided"
    try:
        data = json.loads(checkpoint_path.read_text())
    except Exception as exc:  # noqa: BLE001
        return False, f"malformed clearance checkpoint: {exc}"
    gc = data.get("gpu_clearance")
    if not isinstance(gc, dict):
        return False, "missing gpu_clearance section"
    expiry_raw = gc.get("expiry_utc")
    if (
        gc.get("status") == "CLEARED"
        and gc.get("owner_approval")
        and gc.get("safety_signoff")
        and gc.get("exclusive_lease")
        and isinstance(expiry_raw, str)
    ):
        try:
            expiry_dt = dt.datetime.fromisoformat(expiry_raw.replace("Z", "+00:00"))
        except ValueError:
            return False, f"invalid expiry_utc format: {expiry_raw}"
        if expiry_dt <= dt.datetime.now(dt.timezone.utc):
            return False, f"GPU clearance expired at {expiry_raw}"
        return True, f"cleared until {expiry_raw}"
    return False, gc.get("reason", "GPU clearance is HOLD")


def check_plugin_entrypoint() -> tuple[bool, str]:
    try:
        eps = importlib.metadata.entry_points(group="vllm.general_plugins")
        names = [ep.name for ep in eps]
        if "vegajet" not in names:
            return False, f"vegajet entry point missing (found: {names})"
        import vegajet_vllm_plugin  # noqa: PLC0415

        sha = vegajet_vllm_plugin.verify_hsaco_integrity()
        return True, f"version={vegajet_vllm_plugin.__version__} hsaco_sha256={sha}"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm-dir", type=Path, default=Path(os.environ.get("ROCM_HOME", "/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z/rocm-10.2")))
    ap.add_argument("--tensile-dir", type=Path, default=Path(os.environ.get("ROCBLAS_TENSILE_LIBPATH", "/srv/dev/opt/therock-7.12/lib/rocblas/library")))
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("AI_MODELS", "/srv/ai/models")) / "qwen/qwen4-35b-a3b/unsloth/UD-Q4_K_XL")
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--require-gpu-ready", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rocm_ok, rocm_issues = check_rocm_abi(args.rocm_dir, args.tensile_dir)
    shards_ok, shard_issues = check_model_shards(args.model_dir)
    plugin_ok, plugin_msg = check_plugin_entrypoint()
    port_free = check_port_free(args.host, args.port)
    topo = check_topology()
    guards = check_guard_services()
    clear_ok, clear_msg = check_clearance(args.checkpoint)

    assets_ok, asset_issues = (True, [])
    if args.assets_dir and args.manifest:
        assets_ok, asset_issues = check_assets_manifest(args.assets_dir, args.manifest)

    report = {
        "python": sys.version.split()[0],
        "plugin": {"ok": plugin_ok, "detail": plugin_msg},
        "model_shards": {"ok": shards_ok, "issues": shard_issues},
        "assets": {"ok": assets_ok, "issues": asset_issues},
        "rocm102_abi": {"ok": rocm_ok, "rocm_dir": str(args.rocm_dir), "issues": rocm_issues},
        "port_free": {"ok": port_free, "host": args.host, "port": args.port},
        "topology": topo,
        "guards": guards,
        "gpu_clearance": {"ok": clear_ok, "detail": clear_msg},
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for k, v in report.items():
            print(f"{k}: {v}")

    offline_ok = plugin_ok and shards_ok and assets_ok
    gpu_ready = offline_ok and rocm_ok and port_free and clear_ok and all(v == "active" for v in guards.values())
    if args.require_gpu_ready:
        raise SystemExit(0 if gpu_ready else 2)
    raise SystemExit(0 if offline_ok else 1)


if __name__ == "__main__":
    main()
