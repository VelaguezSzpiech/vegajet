#!/usr/bin/env python3
"""Build gfx906 HSACO + C++ HIP/CPU adapter and enforce VegaJet code-object gates (CPU-only)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSRC = ROOT / "csrc"
ARTIFACTS = ROOT / "src" / "vegajet_vllm_plugin" / "artifacts"

STREAM_KERNELS = {"vj_q4x_gemv_q4k", "vj_q4x_gemv_q5k", "vj_q4x_gemv_q6k"}
TILED_KERNELS = {"vj_q4x_quant_q8_any", "vj_q4x_silu_mul_quant_q8", "vj_q4x_moe_weighted_sum"}
EXPECTED_KERNELS = STREAM_KERNELS | TILED_KERNELS

MAX_CODE_BYTES = 24576
MAX_STREAM_VGPR = 48
MAX_TILED_VGPR = 64


def find_rocm_clang() -> tuple[Path, Path, Path]:
    candidates = [
        Path(os.environ["VEGAJET_ROCM_TOOLCHAIN"])
        if os.environ.get("VEGAJET_ROCM_TOOLCHAIN")
        else None,
        Path("/opt/rocm/core-10.2"),
        Path("/srv/dev/opt/therock-7.12"),
        Path("/opt/rocm-6.4.1"),
    ]
    for base in candidates:
        if base is None:
            continue
        clang = base / "lib" / "llvm" / "bin" / "clang++"
        objdump = base / "lib" / "llvm" / "bin" / "llvm-objdump"
        if clang.is_file() and objdump.is_file():
            return base, clang, objdump
    raise SystemExit("HOLD: No ROCm LLVM clang++/llvm-objdump found for gfx906 HSACO build")


def find_llvm_readelf(rocm_base: Path) -> Path:
    for p in [
        rocm_base / "lib" / "llvm" / "bin" / "llvm-readelf",
        Path("/opt/rocm/lib/llvm/bin/llvm-readelf"),
        Path("/usr/bin/llvm-readelf"),
    ]:
        if p.is_file():
            return p
    raise SystemExit("HOLD: llvm-readelf not found for AMDGPU metadata inspection")


def parse_hsaco_gates(hsaco_path: Path, objdump: Path, llvm_readelf: Path) -> dict:
    notes = subprocess.check_output([str(llvm_readelf), "--notes", str(hsaco_path)], text=True)
    header = subprocess.check_output(["readelf", "-h", str(hsaco_path)], text=True)
    syms = subprocess.check_output(["readelf", "-sW", str(hsaco_path)], text=True)
    disasm = subprocess.check_output([str(objdump), "-d", "--mcpu=gfx906", str(hsaco_path)], text=True)

    # Parse symbol sizes from readelf -sW
    sym_sizes: dict[str, int] = {}
    for line in syms.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[3] == "FUNC":
            name = parts[7]
            try:
                size = int(parts[2], 0)
            except ValueError:
                continue
            sym_sizes[name] = size

    # Parse AMDGPU metadata YAML blocks from llvm-readelf --notes
    # Note: keys inside each kernel entry are alphabetically sorted, so .name comes after .kernarg_*
    kernels: dict[str, dict] = {}
    in_kernels = False
    cur_block: dict | None = None

    def flush_block() -> None:
        nonlocal cur_block
        if cur_block and "name" in cur_block:
            nm = cur_block.pop("name")
            cur_block["code_bytes"] = sym_sizes.get(nm, 0)
            kernels[nm] = cur_block
        cur_block = None

    for line in notes.splitlines():
        if line.startswith("amdhsa.kernels:"):
            in_kernels = True
            continue
        if not in_kernels:
            continue
        if line.startswith("amdhsa.version:") or line.startswith("..."):
            flush_block()
            in_kernels = False
            continue
        if line.startswith("  - "):
            flush_block()
            cur_block = {}
        if cur_block is None:
            continue
        m_name = re.search(r"\.name:\s+(\S+)", line)
        if m_name:
            cur_block["name"] = m_name.group(1)
            continue
        for key in (
            ".vgpr_count",
            ".sgpr_count",
            ".vgpr_spill_count",
            ".sgpr_spill_count",
            ".private_segment_fixed_size",
            ".group_segment_fixed_size",
            ".kernarg_segment_size",
            ".kernarg_segment_align",
            ".max_flat_workgroup_size",
            ".wavefront_size",
        ):
            m = re.search(rf"{re.escape(key)}:\s+(\d+)", line)
            if m:
                cur_block[key.lstrip(".")] = int(m.group(1))
    flush_block()

    # Check LDS-direct dword loads in disassembly
    lds_direct_hits = [
        line.strip()
        for line in disasm.splitlines()
        if re.search(r"\bbuffer_load_dword\b.*\blds\b", line)
    ]

    # Check code object version & machine
    cov = "unknown"
    m_cov = re.search(r"amdhsa\.version:\s*\[([^\]]+)\]", notes)
    if m_cov:
        cov = m_cov.group(1).strip()
    elf_class = next((l.split(":", 1)[1].strip() for l in header.splitlines() if "Class:" in l), "")
    elf_machine = next((l.split(":", 1)[1].strip() for l in header.splitlines() if "Machine:" in l), "")

    # Enforce VegaJet code-object gates
    violations: list[str] = []
    found = set(kernels.keys())
    if found != EXPECTED_KERNELS:
        violations.append(f"kernel set mismatch: found={sorted(found)} expected={sorted(EXPECTED_KERNELS)}")
    if lds_direct_hits:
        violations.append(f"LDS-direct dword loads forbidden: {lds_direct_hits[:3]}")

    for name, info in sorted(kernels.items()):
        limit = MAX_STREAM_VGPR if name in STREAM_KERNELS else MAX_TILED_VGPR
        vgpr = info.get("vgpr_count", 999)
        vspill = info.get("vgpr_spill_count", 999)
        sspill = info.get("sgpr_spill_count", 999)
        priv = info.get("private_segment_fixed_size", 999)
        cbytes = info.get("code_bytes", 999999)
        info["gate_class"] = "stream" if name in STREAM_KERNELS else "tiled"
        info["vgpr_limit"] = limit
        if vgpr > limit:
            violations.append(f"{name}: vgpr_count={vgpr} > {limit}")
        if vspill != 0:
            violations.append(f"{name}: vgpr_spill_count={vspill} != 0")
        if sspill != 0:
            violations.append(f"{name}: sgpr_spill_count={sspill} != 0")
        if priv != 0:
            violations.append(f"{name}: private_segment_fixed_size={priv} != 0")
        if cbytes <= 0 or cbytes >= MAX_CODE_BYTES:
            violations.append(f"{name}: code_bytes={cbytes} not in (0, {MAX_CODE_BYTES})")

    return {
        "elf_class": elf_class,
        "elf_machine": elf_machine,
        "amdhsa_version": cov,
        "lds_direct_hits": len(lds_direct_hits),
        "kernels": kernels,
        "violations": violations,
    }


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    rocm_base, clang, objdump = find_rocm_clang()
    hsaco_path = ARTIFACTS / "vj_qwen4_moe_gfx906.hsaco"
    so_path = ARTIFACTS / "libvj_qwen4_moe.so"

    bundle_path = ARTIFACTS / "vj_qwen4_moe_gfx906.bundle"
    bundler = rocm_base / "lib" / "llvm" / "bin" / "clang-offload-bundler"
    hip_cmd = [
        str(clang),
        "-x", "hip",
        "--cuda-device-only",
        "--offload-arch=gfx906",
        f"--rocm-path={rocm_base}",
        "-O3",
        "-std=c++17",
        f"-I{CSRC}",
        "-o", str(bundle_path),
        str(CSRC / "vj_qwen4_moe_kernels.hip"),
    ]
    print("Building HIP device bundle:", " ".join(hip_cmd))
    subprocess.run(hip_cmd, check=True)
    # Extract raw AMDGPU ELF HSACO from offload bundle if bundled
    magic = bundle_path.read_bytes()[:4]
    if magic == b"\x7fELF":
        bundle_path.replace(hsaco_path)
    else:
        unbundle_cmd = [
            str(bundler),
            "-type=o",
            "-targets=hipv4-amdgcn-amd-amdhsa--gfx906",
            f"-input={bundle_path}",
            f"-output={hsaco_path}",
            "-unbundle",
        ]
        print("Unbundling raw ELF HSACO:", " ".join(unbundle_cmd))
        subprocess.run(unbundle_cmd, check=True)
        bundle_path.unlink(missing_ok=True)

    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise SystemExit("HOLD: No host C++ compiler (g++/clang++) found")
    so_cmd = [
        cxx,
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        f"-I{CSRC}",
        "-o", str(so_path),
        str(CSRC / "vj_qwen4_moe_adapter.cpp"),
        "-ldl",
    ]
    print("Building adapter:", " ".join(so_cmd))
    subprocess.run(so_cmd, check=True)

    llvm_readelf = find_llvm_readelf(rocm_base)
    gate_report = parse_hsaco_gates(hsaco_path, objdump, llvm_readelf)
    hsaco_sha = hashlib.sha256(hsaco_path.read_bytes()).hexdigest()
    so_sha = hashlib.sha256(so_path.read_bytes()).hexdigest()

    manifest = {
        "schema_version": 1,
        "donor_commit": "2446c10989b61205bc43c609a11c6b3b9a5a22f5",
        "target_arch": "gfx906",
        "toolchain_root": str(rocm_base),
        "hsaco_file": hsaco_path.name,
        "hsaco_sha256": hsaco_sha,
        "hsaco_bytes": hsaco_path.stat().st_size,
        "adapter_file": so_path.name,
        "adapter_sha256": so_sha,
        "abi_version": 1,
        "kernarg_sizes": {
            "VjQuantQ8KA": 48,
            "VjGemvKqKA": 72,
            "VjSiluMulQuantQ8KA": 48,
            "VjWeightedSumKA": 40,
        },
        **gate_report,
    }
    manifest_path = ARTIFACTS / "hsaco_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"\nHSACO SHA256: {hsaco_sha}")
    for k, v in sorted(gate_report["kernels"].items()):
        print(
            f"  {k:28s} class={v['gate_class']:6s} vgpr={v.get('vgpr_count')}/{v['vgpr_limit']} "
            f"sgpr={v.get('sgpr_count')} priv={v.get('private_segment_fixed_size')} "
            f"vspill={v.get('vgpr_spill_count')} sspill={v.get('sgpr_spill_count')} "
            f"code={v.get('code_bytes')}B"
        )
    if gate_report["violations"]:
        print("\nGATE VIOLATIONS:", file=sys.stderr)
        for v in gate_report["violations"]:
            print("  -", v, file=sys.stderr)
        raise SystemExit(1)
    print("\nALL VEGAJET CODE-OBJECT GATES PASSED!")


if __name__ == "__main__":
    main()
