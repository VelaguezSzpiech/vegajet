#!/usr/bin/env python3
"""iron_rule_init.py — one-command onboarding for The Iron Rule.

Generates and seals the immutable math-engine specs needed to optimize ANY new
model or GPU with the Iron Rule:

    python3 iron_rule_init.py \
        --hw-profile $HOME/.config/vegajet/hw_profile.json \
        --pack-json  $MNT/ai-active/models/deepseek/v4.1-flash-1214-giga-fitq/pack.json \
        --model-id   ds41_giga_fitq_tp3 \
        --out-dir    /path/to/target_specs_dir

Outputs (all under ``--out-dir``):
    hw/<hw_id>.json       hardware spec (profile + live /sys/bus/pci snapshot)
    models/<model_id>.json model spec (extracted from pack.json, byte diff == 0)
    LOCKFILE.json         SHA-256 seal of every spec under hw/models/baselines

Reuse:
    * model extraction delegates to math_engine/tools/extract_model_spec.py
      (``extract_spec``), so the generated JSON is byte-identical to the
      canonical tool output for the same arguments.
    * sealing/verification delegates to math_engine/tools/seal_specs.py
      (``seal`` / ``verify``), so lockfile layout and hashes are identical.

Flags:
    --dry-run      Build and seal everything in a staging directory, emit the
                   full JSON plan with hashes, and leave --out-dir untouched.
    --verify-only  Do not generate anything; verify an existing --out-dir
                   against its LOCKFILE.json. Exit 3 on any mismatch.

Every invocation writes one clean JSON document to stdout (no ANSI, no stray
prints). Exit codes: 0 OK, 1 usage/input/generation error, 3 tamper/verify fail.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TOOL_NAME = "iron_rule_init"
TOOL_VERSION = "1.0.0"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_TAMPERED = 3

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TOOLS_DIR = Path("/srv/dev-bulk/vj-ds41-swarm/math_engine/tools")
DEFAULT_SYSFS_ROOT = Path("/sys/bus/pci/devices")

# Exact MI50 32GB VRAM ceiling used by the sealed reference hardware spec and
# the math-engine fallback schema (30.2 GiB usable out of 32 GiB live VRAM).
MI50_32GB_LIVE_VRAM_BYTES = 34342961152
MI50_32GB_VRAM_CEILING_BYTES = 32427003904

# Known ISA constants per arch (only emitted when the arch is identified, so a
# brand-new GPU never silently inherits gfx906 constants under its own name).
ARCH_ISA_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "gfx906": {
        "simd_per_cu": 4,
        "wavefront_size": 64,
        "vgpr_per_simd": 256,
        "sgpr_per_simd": 800,
        "lds_bytes_per_cu": 65536,
        "l1i_bytes_per_cu": 16384,
        "l2_bytes_per_gpu": 4194304,
        "memrealtime_hz": 25000000,
    },
}

ARCH_DISPLAY_NAMES: Dict[str, str] = {
    "gfx906": "AMD Instinct MI50 (Vega 20)",
}

GFX906_VGPR_OCCUPANCY_TABLE: List[Dict[str, int]] = [
    {"vgpr_min": 0, "vgpr_max": 40, "waves_per_simd": 6, "waves_per_cu": 24},
    {"vgpr_min": 41, "vgpr_max": 48, "waves_per_simd": 5, "waves_per_cu": 20},
    {"vgpr_min": 49, "vgpr_max": 64, "waves_per_simd": 4, "waves_per_cu": 16},
    {"vgpr_min": 65, "vgpr_max": 84, "waves_per_simd": 3, "waves_per_cu": 12},
    {"vgpr_min": 85, "vgpr_max": 128, "waves_per_simd": 2, "waves_per_cu": 8},
    {"vgpr_min": 129, "vgpr_max": 256, "waves_per_simd": 1, "waves_per_cu": 4},
]

GFX906_HBM_EFF_VS_WAVES: Dict[str, Any] = {
    "description": (
        "Empirical HBM2 bandwidth utilization factor as a function of resident "
        "waves/SIMD on MI50 gfx906 (fraction of measured single-GPU bw_hbm_gbs)."
    ),
    "points": [
        {"waves_per_simd": 1, "efficiency": 0.42},
        {"waves_per_simd": 2, "efficiency": 0.65},
        {"waves_per_simd": 3, "efficiency": 0.78},
        {"waves_per_simd": 4, "efficiency": 0.87},
        {"waves_per_simd": 5, "efficiency": 0.92},
        {"waves_per_simd": 6, "efficiency": 0.95},
    ],
}

# PCIe generations keyed by transfer rate (GT/s).
PCIE_GEN_BY_GTS: Dict[float, int] = {
    2.5: 1,
    5.0: 2,
    8.0: 3,
    16.0: 4,
    32.0: 5,
    64.0: 6,
}


class IronRuleInitError(RuntimeError):
    """Fatal input/generation error (exit code 1)."""


class IronRuleTamperedError(IronRuleInitError):
    """Existing sealed specs failed verification (exit code 3)."""


_STRICT_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_STEM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate_spec_id(value: Any, label: str) -> str:
    """Strictly validate a spec identifier used as a filename component."""
    if not isinstance(value, str) or not value:
        raise IronRuleInitError(f"{label} must be a non-empty string")
    if ".." in value or "/" in value or "\\" in value:
        raise IronRuleInitError(
            f"invalid {label} {value!r}: path traversal is forbidden"
        )
    if value.startswith("."):
        raise IronRuleInitError(
            f"invalid {label} {value!r}: leading '.' is forbidden"
        )
    if not _STRICT_ID_RE.fullmatch(value):
        raise IronRuleInitError(
            f"invalid {label} {value!r}: must match ^[A-Za-z0-9_-]+$"
        )
    return value


def _validate_file_stem(value: str, label: str) -> str:
    """Validate a JSON filename stem (allows interior dots, rejects traversal)."""
    if not isinstance(value, str) or not value:
        raise IronRuleInitError(f"{label} must be a non-empty string")
    if value.startswith(".") or ".." in value or "/" in value or "\\" in value:
        raise IronRuleInitError(
            f"invalid {label} {value!r}: path traversal or hidden name is forbidden"
        )
    if not _STEM_RE.fullmatch(value):
        raise IronRuleInitError(
            f"invalid {label} {value!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]*$"
        )
    return value


def _contained_output_path(base_dir: Path, rel: str, *, label: str) -> Path:
    """Resolve rel under base_dir and fail closed if it escapes base_dir."""
    base_res = base_dir.resolve()
    rel_path = Path(rel)
    if rel_path.is_absolute():
        raise IronRuleInitError(f"{label} path must be relative, got {rel!r}")
    parts = rel_path.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise IronRuleInitError(
            f"{label} path escapes output directory {base_res}: {rel!r}"
        )
    candidate = (base_res / rel_path).resolve(strict=False)
    try:
        candidate.relative_to(base_res)
    except ValueError as exc:
        raise IronRuleInitError(
            f"{label} path escapes output directory {base_res}: {rel!r}"
        ) from exc
    if candidate == base_res:
        raise IronRuleInitError(
            f"{label} path resolves to output directory itself: {rel!r}"
        )
    return candidate


# ---------------------------------------------------------------------------
# Tool reuse (extract_model_spec.py / seal_specs.py)
# ---------------------------------------------------------------------------

def _candidate_tools_dirs(tools_dir: Optional[Path]) -> List[Path]:
    candidates: List[Path] = []
    if tools_dir is not None:
        candidates.append(Path(tools_dir))
    env = os.environ.get("IRON_RULE_TOOLS_DIR")
    if env:
        candidates.append(Path(env))
    candidates.extend([
        SCRIPT_DIR / "tools",
        SCRIPT_DIR.parent / "math_engine" / "tools",
        DEFAULT_TOOLS_DIR,
    ])
    return candidates


def load_tool_module(filename: str, tools_dir: Optional[Path] = None):
    """Load a sibling math_engine tool module read-only via importlib."""
    module_name = f"_iron_rule_{Path(filename).stem}"
    for directory in _candidate_tools_dirs(tools_dir):
        path = directory / filename
        if not path.is_file():
            continue
        spec = importlib.util.spec_from_file_location(module_name, str(path))
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, path
    searched = ", ".join(str(d / filename) for d in _candidate_tools_dirs(tools_dir))
    raise IronRuleInitError(
        f"Required tool module '{filename}' not found (searched: {searched})"
    )


# ---------------------------------------------------------------------------
# Live sysfs probing (read-only regular files under /sys/bus/pci; no device nodes)
# ---------------------------------------------------------------------------

def normalize_bdf(bdf: str) -> str:
    value = str(bdf).strip()
    if value.count(":") == 1:
        value = f"0000:{value}"
    return value


def _read_sysfs_text(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _read_sysfs_int(path: Path) -> Optional[int]:
    raw = _read_sysfs_text(path)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        try:
            return int(float(raw))
        except ValueError:
            return None


def parse_gts(speed_text: Optional[str]) -> Optional[float]:
    """Parse '16.0 GT/s PCIe' -> 16.0."""
    if not speed_text:
        return None
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)", speed_text)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def pcie_gen_from_gts(gts: Optional[float]) -> Optional[int]:
    if gts is None:
        return None
    for rate in sorted(PCIE_GEN_BY_GTS, reverse=True):
        if abs(gts - rate) < 0.05:
            return PCIE_GEN_BY_GTS[rate]
    return None


def _read_hwmon_temp_c(device_dir: Path) -> Optional[int]:
    """Best-effort first hwmon temp*_input read (millidegrees -> degrees C)."""
    hwmon_root = device_dir / "hwmon"
    if not hwmon_root.is_dir():
        return None
    try:
        entries = sorted(hwmon_root.iterdir())
    except OSError:
        return None
    for entry in entries:
        if not entry.is_dir():
            continue
        try:
            candidates = sorted(entry.glob("temp*_input"))
        except OSError:
            continue
        for temp_input in candidates:
            millideg = _read_sysfs_int(temp_input)
            if millideg is not None:
                return int(round(millideg / 1000.0))
    return None


def probe_gpu_sysfs(sysfs_root: Path, bdf: str) -> Dict[str, Any]:
    """Read live PCIe link + VRAM attributes for one GPU from sysfs."""
    norm_bdf = normalize_bdf(bdf)
    device_dir = Path(sysfs_root) / norm_bdf
    result: Dict[str, Any] = {
        "bdf": norm_bdf,
        "sysfs_path": str(device_dir),
        "readable": False,
        "current_link_speed": None,
        "current_link_speed_gts": None,
        "current_link_width": None,
        "max_link_speed": None,
        "max_link_speed_gts": None,
        "max_link_width": None,
        "vram_total_bytes": None,
        "unique_id": None,
        "product_name": None,
        "temp_c": None,
    }
    if not device_dir.is_dir():
        return result

    cur_speed = _read_sysfs_text(device_dir / "current_link_speed")
    cur_width = _read_sysfs_int(device_dir / "current_link_width")
    max_speed = _read_sysfs_text(device_dir / "max_link_speed")
    max_width = _read_sysfs_int(device_dir / "max_link_width")
    vram_total = _read_sysfs_int(device_dir / "mem_info_vram_total")
    unique_id = _read_sysfs_text(device_dir / "unique_id")
    product_name = _read_sysfs_text(device_dir / "product_name")
    temp_c = _read_hwmon_temp_c(device_dir)

    result.update({
        "current_link_speed": cur_speed,
        "current_link_speed_gts": parse_gts(cur_speed),
        "current_link_width": cur_width,
        "max_link_speed": max_speed,
        "max_link_speed_gts": parse_gts(max_speed),
        "max_link_width": max_width,
        "vram_total_bytes": vram_total,
        "unique_id": unique_id,
        "product_name": product_name,
        "temp_c": temp_c,
    })
    result["readable"] = any(
        v is not None
        for v in (cur_speed, cur_width, vram_total, unique_id, product_name, temp_c)
    )
    return result


# ---------------------------------------------------------------------------
# Hardware spec generation
# ---------------------------------------------------------------------------

def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def _short_gpu_name(product_name: Optional[str], arch: str) -> str:
    if product_name:
        lowered = product_name.lower()
        if "mi50" in lowered:
            return "mi50"
        if "mi300" in lowered:
            return "mi300"
        if "mi250" in lowered:
            return "mi250"
        if "mi210" in lowered:
            return "mi210"
        cleaned = re.sub(
            r"\b(amd|radeon|instinct|pro|server|edition|gpu|graphics|\d+gb)\b",
            " ",
            lowered,
        )
        tokens = [t for t in _slugify(cleaned).split("_") if t]
        if tokens:
            return "_".join(tokens[:2])
    return _slugify(arch) if arch and arch != "unknown" else "gpu"


def derive_hw_id(
    profile: Dict[str, Any],
    sysfs_probes: List[Dict[str, Any]],
    arch: str,
    override: Optional[str] = None,
) -> str:
    if override:
        return _slugify(override) or str(override)
    if isinstance(profile.get("hw_id"), str) and profile["hw_id"]:
        return str(profile["hw_id"])
    gpu_count = len(profile.get("gpus", [])) or 1
    product_name = next(
        (p.get("product_name") for p in sysfs_probes if p.get("product_name")), None
    )
    short = _short_gpu_name(product_name, arch)
    if arch and arch != "unknown" and arch not in short:
        return f"{gpu_count}x_{short}_{arch}"
    return f"{gpu_count}x_{short}"


def derive_arch(
    profile: Dict[str, Any],
    sysfs_probes: List[Dict[str, Any]],
    override: Optional[str] = None,
) -> str:
    if override:
        return str(override)
    if isinstance(profile.get("arch"), str) and profile["arch"]:
        return str(profile["arch"])
    for probe in sysfs_probes:
        name = (probe.get("product_name") or "").lower()
        if "mi50" in name or "vega 20" in name:
            return "gfx906"
        if "mi100" in name:
            return "gfx908"
        if "mi210" in name or "mi250" in name or "mi300" in name:
            return "gfx90a" if "mi300" not in name else "gfx942"
    return "unknown"


def _resolve_vram_ceiling(
    profile: Dict[str, Any],
    live_vram_total: Optional[int],
    override_gib: Optional[float],
) -> Tuple[int, str]:
    """Return (per-GPU VRAM ceiling bytes, source label)."""
    if override_gib is not None:
        return int(round(float(override_gib) * (1024 ** 3))), "cli_vram_ceiling_gib"
    if isinstance(profile.get("vram_ceiling_bytes"), (int, float)):
        return int(profile["vram_ceiling_bytes"]), "hw_profile.vram_ceiling_bytes"
    if isinstance(profile.get("vram_ceiling_gib"), (int, float)):
        return (
            int(round(float(profile["vram_ceiling_gib"]) * (1024 ** 3))),
            "hw_profile.vram_ceiling_gib",
        )
    if live_vram_total:
        if (
            live_vram_total == MI50_32GB_LIVE_VRAM_BYTES
            or abs(live_vram_total / (1024 ** 3) - 32.0) <= 0.25
        ):
            return MI50_32GB_VRAM_CEILING_BYTES, "mi50_32gb_known_ceiling"
        usable_gib = round((live_vram_total / (1024 ** 3)) * 0.95, 2)
        return (
            int(round(usable_gib * (1024 ** 3))),
            "live_vram_minus_5pct_reserve",
        )
    return MI50_32GB_VRAM_CEILING_BYTES, "default_mi50_ceiling"


def build_hw_spec(
    *,
    hw_profile_path: Path,
    profile: Dict[str, Any],
    sysfs_probes: List[Dict[str, Any]],
    hw_id: str,
    arch: str,
    tp: int,
    snapshot_utc: str,
    vram_ceiling_gib: Optional[float],
    warnings: List[str],
) -> Dict[str, Any]:
    raw_gpus = profile.get("gpus")
    if not isinstance(raw_gpus, list) or not raw_gpus:
        raise IronRuleInitError(
            f"hw profile {hw_profile_path} has no non-empty 'gpus' list"
        )
    if len(sysfs_probes) != len(raw_gpus):
        raise IronRuleInitError("internal error: sysfs probe count != gpu count")

    live_vram_values = [
        p["vram_total_bytes"] for p in sysfs_probes if p.get("vram_total_bytes")
    ]
    live_vram_total = min(live_vram_values) if live_vram_values else None
    ceiling_bytes, ceiling_source = _resolve_vram_ceiling(
        profile, live_vram_total, vram_ceiling_gib
    )

    gpus: List[Dict[str, Any]] = []
    live_temps: List[int] = []
    all_temps_present = True
    cur_speeds: List[float] = []
    cur_widths: List[int] = []
    cur_speed_texts: List[str] = []

    for rank, (raw, probe) in enumerate(zip(raw_gpus, sysfs_probes)):
        if "bdf" not in raw:
            raise IronRuleInitError(f"hw profile gpu[{rank}] is missing 'bdf'")
        bdf = normalize_bdf(raw["bdf"])
        if not probe.get("readable"):
            warnings.append(
                f"sysfs unreadable for gpu[{rank}] {bdf}; using hw_profile values only"
            )

        unique_id = probe.get("unique_id") or raw.get("unique_id")
        if (
            probe.get("unique_id")
            and raw.get("unique_id")
            and probe["unique_id"] != raw["unique_id"]
        ):
            warnings.append(
                f"gpu[{rank}] unique_id mismatch: hw_profile={raw['unique_id']} "
                f"live_sysfs={probe['unique_id']}; using live sysfs value"
            )

        if probe.get("current_link_speed_gts") is not None:
            cur_speeds.append(float(probe["current_link_speed_gts"]))
        if probe.get("current_link_speed"):
            cur_speed_texts.append(str(probe["current_link_speed"]))
        if probe.get("current_link_width") is not None:
            cur_widths.append(int(probe["current_link_width"]))

        if probe.get("temp_c") is not None:
            live_temps.append(int(probe["temp_c"]))
        else:
            all_temps_present = False

        gpu_entry: Dict[str, Any] = {
            "rank": rank,
            "bdf": bdf,
            "unique_id": unique_id,
            "n_cu": int(raw.get("n_cu", 0)),
            "sclk_ghz": float(raw.get("sclk_ghz", 0.0)),
            "mclk_mhz": float(raw.get("mclk_mhz", 0.0)),
            "bw_hbm_gbs": float(raw.get("bw_hbm_gbs", 0.0)),
            "power_cap_w": float(raw.get("power_cap_w", 0.0)),
            "eta": float(raw.get("eta", 0.0)),
            "i_star": float(raw.get("i_star", 0.0)),
            "vram_ceiling_bytes": ceiling_bytes,
            "live_sysfs": {
                "readable": bool(probe.get("readable")),
                "current_link_speed": probe.get("current_link_speed"),
                "current_link_width": probe.get("current_link_width"),
                "max_link_speed": probe.get("max_link_speed"),
                "max_link_width": probe.get("max_link_width"),
                "vram_total_bytes": probe.get("vram_total_bytes"),
                "unique_id": probe.get("unique_id"),
                "product_name": probe.get("product_name"),
                "temp_c": probe.get("temp_c"),
            },
        }
        gpus.append(gpu_entry)

    gpu_count = len(gpus)
    bw_list = [float(g["bw_hbm_gbs"]) for g in gpus]
    etas = [float(g["eta"]) for g in gpus if g["eta"]]
    min_bw = min(bw_list)
    max_bw = max(bw_list)
    aggregate_bw = round(sum(bw_list), 3)
    eta_mean = (sum(etas) / len(etas)) if etas else 0.0
    hbm_eff_bw = round(min_bw * eta_mean, 3) if eta_mean else min_bw
    n_cu = gpus[0]["n_cu"]
    unique_cu = sorted({g["n_cu"] for g in gpus})
    if len(unique_cu) > 1:
        warnings.append(f"heterogeneous n_cu across gpus: {unique_cu}; using gpu[0]={n_cu}")

    min_speed_gts = min(cur_speeds) if len(cur_speeds) == gpu_count else None
    min_width = min(cur_widths) if len(cur_widths) == gpu_count else None
    pcie_gen = pcie_gen_from_gts(min_speed_gts)
    if cur_speed_texts and len(cur_speed_texts) != gpu_count:
        warnings.append(
            f"PCIe current_link_speed readable on only {len(cur_speed_texts)}/{gpu_count} gpus"
        )
    if min_speed_gts is not None and min_width is not None:
        interconnect = (
            f"PCIe Gen{pcie_gen} x{min_width} "
            f"({min_speed_gts} GT/s x{min_width} live sysfs)"
            if pcie_gen
            else f"PCIe ({min_speed_gts} GT/s x{min_width} live sysfs)"
        )
        nominal_unidir_gbs = round(min_speed_gts * min_width / 8.0, 3)
    else:
        interconnect = "PCIe link speed/width unreadable from sysfs (profile-only)"
        nominal_unidir_gbs = None
        warnings.append(
            "PCIe link speed/width not fully readable from live sysfs; "
            "interconnect left unqualified"
        )

    arch_name = (
        profile.get("arch_name")
        or ARCH_DISPLAY_NAMES.get(arch)
        or (gpus[0]["live_sysfs"].get("product_name") if gpus else None)
        or "unknown"
    )

    sources = [
        str(hw_profile_path),
        f"live sysfs snapshot {snapshot_utc} ({DEFAULT_SYSFS_ROOT}/<bdf>)",
        f"auto-generated by {TOOL_NAME}.py v{TOOL_VERSION}",
    ]

    topology: Dict[str, Any] = {
        "gpu_count": gpu_count,
        "tp": tp,
        "interconnect": interconnect,
        "allreduce_payload_mtype": str(profile.get("allreduce_payload_mtype", "COH-WC")),
        "allreduce_flags_mtype": str(profile.get("allreduce_flags_mtype", "UC")),
        "live_sysfs_snapshot_utc": snapshot_utc,
        "live_sysfs_vram_total_bytes_per_gpu": live_vram_total,
        "live_sysfs_pcie_gen": pcie_gen,
        "live_sysfs_link_speed_gts": min_speed_gts,
        "live_sysfs_link_width": min_width,
    }
    if all_temps_present and live_temps:
        topology["live_sysfs_idle_tmem_c"] = live_temps

    spec: Dict[str, Any] = {
        "schema_version": 1,
        "spec_type": "hardware",
        "spec_id": hw_id,
        "arch": arch,
        "arch_name": arch_name,
        "sources": sources,
        "host": {"ram_gb": profile.get("host_ram_gb")},
        "topology": topology,
        "gpus": gpus,
        "aggregate_hbm_bw_gbs": aggregate_bw,
        "min_gpu_hbm_bw_gbs": min_bw,
        "vram_ceiling_source": ceiling_source,
        # Engine-compatible flat aliases (read first by math_engine/engine/schema.py
        # so a new GPU does not silently fall back to MI50 defaults).
        "num_gpus": gpu_count,
        "num_cus": n_cu,
        "vram_cap_bytes": ceiling_bytes,
        "hbm_peak_gbs": max_bw,
        "hbm_eff_bw_gbs": hbm_eff_bw,
    }

    pcie_bar0: Dict[str, Any] = {
        "gen": pcie_gen,
        "link_width": min_width,
        "link_speed_gts": min_speed_gts,
        "nominal_unidirectional_gbs": nominal_unidir_gbs,
        "notes": (
            f"Live sysfs snapshot {snapshot_utc}; per-GPU values under gpus[].live_sysfs."
        ),
    }
    spec["pcie_bar0"] = pcie_bar0

    isa_defaults = ARCH_ISA_DEFAULTS.get(arch)
    if isa_defaults:
        isa = dict(isa_defaults)
        isa["n_cu_per_gpu"] = n_cu
        isa["vram_ceiling_bytes_per_gpu"] = ceiling_bytes
        isa["vram_ceiling_gib_per_gpu"] = round(ceiling_bytes / (1024 ** 3), 2)
        isa["max_total_vram_bytes_3gpu"] = ceiling_bytes * gpu_count
        spec["isa_constants"] = isa
        # Peak throughput derived from profile clock/CU counts for this arch
        # (wave64: 2 fp32 FMA FLOPs/lane/cycle, fp16 x2 packed, dp4a x4).
        sclk = gpus[0]["sclk_ghz"]
        spec["compute_peaks_per_gpu"] = {
            "fp32_tflops": round(n_cu * 64 * 2 * sclk / 1000.0, 3),
            "fp16_tflops": round(n_cu * 64 * 4 * sclk / 1000.0, 3),
            "dp4a_int8_tops": round(n_cu * 64 * 8 * sclk / 1000.0, 3),
            "notes": (
                f"Derived from hw_profile n_cu={n_cu}, sclk_ghz={sclk} for {arch}."
            ),
        }
        if arch == "gfx906":
            spec["vgpr_occupancy_table"] = GFX906_VGPR_OCCUPANCY_TABLE
            spec["hbm_efficiency_vs_waves_per_simd"] = GFX906_HBM_EFF_VS_WAVES
            spec["launch_overhead"] = {
                "aql_launch_us": 4.5,
                "empty_wg_launch_ns": 3.5,
                "empty_wg_calibration_note": (
                    "gfx906 reference calibration (Finding C): 6.8M empty workgroups "
                    "~24 ms (~3.53 ns/WG). Recalibrate for new hardware."
                ),
                "vram_kernarg_ring_bytes": 16777216,
            }
    else:
        warnings.append(
            f"arch '{arch}' has no built-in ISA defaults; emitted profile-derived "
            "fields only (provide profile.isa_constants / pass --arch for known parts)"
        )

    return spec


# ---------------------------------------------------------------------------
# Sealing / verification helpers (delegate to seal_specs.py)
# ---------------------------------------------------------------------------

def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _run_seal(seal_mod, specs_dir: Path, lockfile: Path) -> Tuple[int, str]:
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            seal_mod.seal(specs_dir, lockfile)
        return 0, buf.getvalue()
    except SystemExit as exc:  # seal() does not raise today; defensive
        code = exc.code if isinstance(exc.code, int) else EXIT_ERROR
        return code, buf.getvalue()


def _run_verify(seal_mod, specs_dir: Path, lockfile: Path) -> Tuple[int, str]:
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = int(seal_mod.verify(specs_dir, lockfile))
        return rc, buf.getvalue()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_ERROR
        return code, buf.getvalue()


def _lockfile_entries(lockfile: Path) -> Dict[str, Any]:
    raw = json.loads(lockfile.read_text(encoding="utf-8"))
    files = raw.get("files")
    return files if isinstance(files, dict) else {}


def _summary_files(
    lock_path: Path,
    generated_relpaths: List[str],
) -> Tuple[List[Dict[str, Any]], int]:
    entries = _lockfile_entries(lock_path)
    files: List[Dict[str, Any]] = []
    for rel in sorted(entries):
        meta = entries[rel]
        files.append({
            "path": rel,
            "generated": rel in generated_relpaths,
            "bytes": meta.get("bytes"),
            "sha256_canonical": meta.get("sha256_canonical"),
            "sha256_raw": meta.get("sha256_raw"),
        })
    return files, len(entries)


def _canonical_json_sha256(raw: bytes) -> str:
    data = json.loads(raw.decode("utf-8"))
    canonical = json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _local_lock_errors(
    seal_mod, out_dir_resolved: Path, lock_path: Path
) -> List[str]:
    """Explicit raw/canonical/bytes and complete-inventory lock verification."""
    errors: List[str] = []
    try:
        entries = _lockfile_entries(lock_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return [f"cannot read existing LOCKFILE.json: {exc}"]
    if not entries:
        errors.append("existing LOCKFILE.json has no files entries")

    on_disk: Dict[str, Path] = {}
    collect = getattr(seal_mod, "collect_spec_files", None)
    if callable(collect):
        try:
            for p in collect(out_dir_resolved):
                on_disk[p.relative_to(out_dir_resolved).as_posix()] = p
        except Exception as exc:
            errors.append(f"cannot inventory existing specs: {exc}")
    else:
        for p in sorted(out_dir_resolved.rglob("*.json")):
            if p.name == "LOCKFILE.json":
                continue
            try:
                on_disk[p.relative_to(out_dir_resolved).as_posix()] = p
            except ValueError:
                continue
    unsealed = sorted(set(on_disk) - set(entries))
    if unsealed:
        errors.append("UNSEALED: " + ", ".join(unsealed))

    for rel, meta in sorted(entries.items()):
        if not isinstance(meta, dict):
            errors.append(f"{rel}: invalid lock entry")
            continue
        rel_path = Path(rel)
        if rel_path.is_absolute() or any(part == ".." for part in rel_path.parts):
            errors.append(f"{rel}: unsafe lock entry path")
            continue
        try:
            path = _contained_output_path(
                out_dir_resolved, rel, label=f"existing spec {rel}"
            )
        except IronRuleInitError as exc:
            errors.append(str(exc))
            continue
        if not path.is_file():
            errors.append(f"MISSING: {rel}")
            continue
        try:
            raw = path.read_bytes()
        except OSError as exc:
            errors.append(f"{rel}: cannot read: {exc}")
            continue
        actual_bytes = len(raw)
        actual_raw = hashlib.sha256(raw).hexdigest()
        try:
            actual_canonical = _canonical_json_sha256(raw)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"{rel}: invalid JSON: {exc}")
            continue
        exp_bytes = meta.get("bytes")
        exp_raw = meta.get("sha256_raw")
        exp_canonical = meta.get("sha256_canonical")
        if not isinstance(exp_bytes, int) or isinstance(exp_bytes, bool):
            errors.append(f"{rel}: lock entry missing integer bytes")
        elif actual_bytes != exp_bytes:
            errors.append(
                f"{rel}: byte size mismatch (expected {exp_bytes}, got {actual_bytes})"
            )
        if not isinstance(exp_raw, str) or not re.fullmatch(r"[0-9a-f]{64}", exp_raw):
            errors.append(f"{rel}: lock entry missing valid sha256_raw")
        elif actual_raw != exp_raw:
            errors.append(f"{rel}: raw SHA-256 mismatch")
        if not isinstance(exp_canonical, str) or not re.fullmatch(r"[0-9a-f]{64}", exp_canonical):
            errors.append(f"{rel}: lock entry missing valid sha256_canonical")
        elif actual_canonical != exp_canonical:
            errors.append(f"{rel}: canonical SHA-256 mismatch")
    return errors


def _verify_existing_specs(
    seal_mod, out_dir_resolved: Path, lock_path: Path
) -> List[str]:
    """Verify a pre-existing LOCKFILE.json before any re-seal is allowed.

    This combines seal_specs.verify with an explicit raw/canonical/bytes and
    inventory check so a tampered spec can never be laundered into a new seal.
    """
    errors: List[str] = []
    rc, stdout_text = _run_verify(seal_mod, out_dir_resolved, lock_path)
    if rc != 0:
        detail = stdout_text.strip() or f"seal_specs.verify returned {rc}"
        errors.append(detail)
    errors.extend(_local_lock_errors(seal_mod, out_dir_resolved, lock_path))
    return errors


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def _emit(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def run_verify_only(
    *,
    out_dir: Path,
    lockfile: Optional[Path],
    tools_dir: Optional[Path],
) -> int:
    seal_mod, seal_path = load_tool_module("seal_specs.py", tools_dir)
    resolved_out = out_dir.resolve()
    lock_path = Path(lockfile) if lockfile else resolved_out / "LOCKFILE.json"

    rc, stdout_text = _run_verify(seal_mod, resolved_out, lock_path)
    lines = [ln for ln in stdout_text.splitlines() if ln.strip()]

    expected_files: List[Dict[str, Any]] = []
    if lock_path.is_file():
        try:
            entries = _lockfile_entries(lock_path)
        except (OSError, json.JSONDecodeError):
            entries = {}
        for rel in sorted(entries):
            meta = entries[rel]
            expected_files.append({
                "path": rel,
                "bytes": meta.get("bytes"),
                "sha256_canonical": meta.get("sha256_canonical"),
                "sha256_raw": meta.get("sha256_raw"),
            })

    local_errors: List[str] = []
    if lock_path.is_file():
        local_errors = _local_lock_errors(seal_mod, resolved_out, lock_path)
    else:
        local_errors = [f"lockfile missing: {lock_path}"]
    ok = rc == 0 and not local_errors
    errors: List[str] = []
    if rc != 0:
        errors.extend(lines[1:] or lines or ["verification failed"])
    errors.extend(local_errors)
    if not ok and not errors:
        errors = ["verification failed"]
    unsealed: List[str] = []
    if resolved_out.is_dir():
        sealed = set(_lockfile_entries(lock_path).keys()) if lock_path.is_file() else set()
        collect = getattr(seal_mod, "collect_spec_files", None)
        on_disk = []
        if callable(collect):
            try:
                on_disk = collect(resolved_out)
            except Exception:
                on_disk = []
        else:
            on_disk = [p for p in sorted(resolved_out.rglob("*.json"))
                       if p.name != "LOCKFILE.json"]
        for p in on_disk:
            rel = p.relative_to(resolved_out).as_posix()
            if rel not in sealed:
                unsealed.append(rel)

    payload: Dict[str, Any] = {
        "ok": ok,
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "mode": "verify-only",
        "dry_run": False,
        "wrote": False,
        "out_dir": str(resolved_out),
        "lockfile": {
            "path": str(lock_path),
            "present": lock_path.is_file(),
            "file_count": len(expected_files),
            "files": expected_files,
        },
        "tool_module": str(seal_path),
        "errors": errors,
        "unsealed_files": unsealed,
        "verify_stdout": lines,
    }
    _emit(payload)
    return EXIT_OK if ok else EXIT_TAMPERED


def run_generate(
    *,
    hw_profile: Path,
    pack_json: Path,
    model_id: str,
    out_dir: Path,
    hw_id: Optional[str],
    arch_override: Optional[str],
    tp: Optional[int],
    ctx: Optional[int],
    dry_run: bool,
    vram_ceiling_gib: Optional[float],
    snapshot_utc: Optional[str],
    baseline_json: Optional[Path],
    sysfs_root: Path,
    tools_dir: Optional[Path],
) -> int:
    model_id = _validate_spec_id(model_id, "--model-id")
    warnings: List[str] = []
    extract_mod, extract_path = load_tool_module("extract_model_spec.py", tools_dir)
    seal_mod, seal_path = load_tool_module("seal_specs.py", tools_dir)

    hw_profile = Path(hw_profile)
    pack_json = Path(pack_json)
    out_dir_resolved = Path(out_dir).resolve()

    if not hw_profile.is_file():
        raise IronRuleInitError(f"hw profile not found: {hw_profile}")
    if not pack_json.is_file():
        raise IronRuleInitError(f"pack.json not found: {pack_json}")
    if baseline_json is not None and not Path(baseline_json).is_file():
        raise IronRuleInitError(f"baseline json not found: {baseline_json}")

    # P1-3: never launder tampered pre-existing specs via re-seal. Verify any
    # existing lockfile (raw/canonical/bytes + complete inventory) before doing
    # any staging or writes, and fail closed with tamper exit code 3.
    prior_lock = out_dir_resolved / "LOCKFILE.json"
    if prior_lock.is_symlink():
        raise IronRuleTamperedError(
            f"refusing to re-seal: existing LOCKFILE.json is a symlink: {prior_lock}"
        )
    if prior_lock.is_file():
        prior_errors = _verify_existing_specs(
            seal_mod, out_dir_resolved, prior_lock
        )
        if prior_errors:
            summary = "; ".join(prior_errors[:5])
            if len(prior_errors) > 5:
                summary += f"; ... ({len(prior_errors) - 5} more)"
            raise IronRuleTamperedError(
                "refusing to re-seal: existing specs failed verification: "
                + summary
            )

    try:
        profile = json.loads(hw_profile.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IronRuleInitError(f"failed to parse hw profile {hw_profile}: {exc}") from exc
    if not isinstance(profile, dict):
        raise IronRuleInitError(f"hw profile {hw_profile} must be a JSON object")

    raw_gpus = profile.get("gpus")
    if not isinstance(raw_gpus, list) or not raw_gpus:
        raise IronRuleInitError(f"hw profile {hw_profile} has no non-empty 'gpus' list")

    pack_meta: Dict[str, Any] = {}
    try:
        pack_meta = json.loads(pack_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IronRuleInitError(f"failed to parse pack.json {pack_json}: {exc}") from exc

    gpu_count = len(raw_gpus)
    tp_value = int(tp) if tp is not None else gpu_count
    if tp_value <= 0:
        raise IronRuleInitError(f"--tp must be > 0 (got {tp_value})")
    if ctx is not None:
        ctx_value = int(ctx)
    else:
        try:
            ctx_value = int(pack_meta.get("model", {}).get("n_ctx_train"))
        except (TypeError, ValueError):
            ctx_value = 1048576
    if ctx_value <= 0:
        raise IronRuleInitError(f"--ctx must be > 0 (got {ctx_value})")

    # Live sysfs probe per GPU (never fatal if unreadable).
    sysfs_probes = [
        probe_gpu_sysfs(sysfs_root, str(g.get("bdf"))) for g in raw_gpus
    ]

    arch = derive_arch(profile, sysfs_probes, arch_override)
    resolved_hw_id = derive_hw_id(profile, sysfs_probes, arch, hw_id)
    if not resolved_hw_id:
        raise IronRuleInitError("could not derive a non-empty hw_id")
    resolved_hw_id = _validate_spec_id(resolved_hw_id, "hw_id")

    snapshot = snapshot_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    hw_spec = build_hw_spec(
        hw_profile_path=hw_profile.resolve(),
        profile=profile,
        sysfs_probes=sysfs_probes,
        hw_id=resolved_hw_id,
        arch=arch,
        tp=tp_value,
        snapshot_utc=snapshot,
        vram_ceiling_gib=vram_ceiling_gib,
        warnings=warnings,
    )

    # Model spec via extract_model_spec.extract_spec (identical to canonical tool).
    model_spec = extract_mod.extract_spec(pack_json, model_id, tp_value, ctx_value)
    byte_diff = int(model_spec["source_pack"]["byte_reconciliation_diff"])
    if byte_diff != 0:
        raise IronRuleInitError(
            f"pack.json pattern byte sum does not reconcile (diff={byte_diff}); "
            "refusing to seal a non-reconciled model spec"
        )

    generated_relpaths = [
        f"hw/{resolved_hw_id}.json",
        f"models/{model_id}.json",
    ]
    baseline_rel: Optional[str] = None
    if baseline_json is not None:
        baseline_stem = _validate_file_stem(
            Path(baseline_json).stem, "baseline filename stem"
        )
        baseline_rel = f"baselines/{baseline_stem}.json"

    # Stage: copy any existing specs dir content (minus stale LOCKFILE), overlay
    # generated files, seal with seal_specs.seal(), collect authoritative hashes.
    with tempfile.TemporaryDirectory(prefix="iron_rule_init_stage_") as td:
        stage = Path(td) / "specs"
        stage.mkdir(parents=True, exist_ok=True)
        if out_dir_resolved.is_dir():
            for sub in ("hw", "models", "baselines"):
                src_sub = out_dir_resolved / sub
                if src_sub.is_dir():
                    shutil.copytree(
                        src_sub,
                        stage / sub,
                        dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("*.tmp"),
                    )
        hw_stage_path = _contained_output_path(
            stage, generated_relpaths[0], label="staged hw spec"
        )
        model_stage_path = _contained_output_path(
            stage, generated_relpaths[1], label="staged model spec"
        )
        _write_json(hw_stage_path, hw_spec)
        _write_json(model_stage_path, model_spec)
        if baseline_json is not None and baseline_rel is not None:
            dst = _contained_output_path(
                stage, baseline_rel, label="staged baseline spec"
            )
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(baseline_json), dst)

        stage_lock = stage / "LOCKFILE.json"
        seal_rc, seal_stdout = _run_seal(seal_mod, stage, stage_lock)
        if seal_rc != 0 or not stage_lock.is_file():
            raise IronRuleInitError(
                f"seal_specs.seal failed in staging (rc={seal_rc}): {seal_stdout.strip()}"
            )
        staged_entries = _lockfile_entries(stage_lock)
        missing_generated = [
            rel for rel in generated_relpaths if rel not in staged_entries
        ]
        if missing_generated:
            raise IronRuleInitError(
                "generated spec(s) missing from sealed staging lockfile: "
                + ", ".join(missing_generated)
            )
        staged_files, staged_count = _summary_files(
            stage_lock, generated_relpaths
        )

        wrote = False
        if not dry_run:
            # Copy generated spec files into the real out_dir, then seal the real
            # directory so LOCKFILE.json records the true specs_dir path.
            out_dir_resolved.mkdir(parents=True, exist_ok=True)
            for rel in generated_relpaths:
                dst = _contained_output_path(
                    out_dir_resolved, rel, label=f"output {rel}"
                )
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp_dst = _contained_output_path(
                    out_dir_resolved, rel + ".tmp", label=f"output temp {rel}"
                )
                shutil.copyfile(stage / rel, tmp_dst)
                os.replace(tmp_dst, dst)
            if baseline_json is not None and baseline_rel is not None:
                dst = _contained_output_path(
                    out_dir_resolved, baseline_rel, label="output baseline"
                )
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(Path(baseline_json), dst)

            final_lock = _contained_output_path(
                out_dir_resolved, "LOCKFILE.json", label="output lockfile"
            )
            seal_rc, seal_stdout = _run_seal(seal_mod, out_dir_resolved, final_lock)
            if seal_rc != 0 or not final_lock.is_file():
                raise IronRuleInitError(
                    f"seal_specs.seal failed at {out_dir_resolved} "
                    f"(rc={seal_rc}): {seal_stdout.strip()}"
                )
            wrote = True
            files = staged_files
            file_count = staged_count
            lockfile_path = str(final_lock)
        else:
            files = staged_files
            file_count = staged_count
            lockfile_path = str(out_dir_resolved / "LOCKFILE.json")

    # Fail-closed post-seal verification (real writes only).
    post_verify: Optional[Dict[str, Any]] = None
    if not dry_run:
        verify_rc, verify_stdout = _run_verify(
            seal_mod, out_dir_resolved, out_dir_resolved / "LOCKFILE.json"
        )
        post_verify = {
            "ok": verify_rc == 0,
            "stdout": [ln for ln in verify_stdout.splitlines() if ln.strip()],
        }
        if verify_rc != 0:
            payload = {
                "ok": False,
                "tool": TOOL_NAME,
                "tool_version": TOOL_VERSION,
                "mode": "generate",
                "dry_run": False,
                "wrote": wrote,
                "out_dir": str(out_dir_resolved),
                "error": "post-seal verification failed",
                "post_verify": post_verify,
                "warnings": warnings,
            }
            _emit(payload)
            return EXIT_TAMPERED

    hw_file = next(
        (f for f in files if f["path"] == generated_relpaths[0]), None
    )
    model_file = next(
        (f for f in files if f["path"] == generated_relpaths[1]), None
    )
    if hw_file is None or model_file is None:
        raise IronRuleInitError(
            "sealed lockfile is missing generated spec entries: "
            f"hw={hw_file is not None}, model={model_file is not None}"
        )

    total_mib = model_spec["totals"]["total_bytes"] / (1024 ** 2)
    payload: Dict[str, Any] = {
        "ok": True,
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "mode": "generate",
        "dry_run": bool(dry_run),
        "wrote": bool(wrote),
        "out_dir": str(out_dir_resolved),
        "hw_id": resolved_hw_id,
        "model_id": model_id,
        "hw": {
            "spec_id": resolved_hw_id,
            "path": generated_relpaths[0],
            "arch": arch,
            "arch_name": hw_spec["arch_name"],
            "gpu_count": gpu_count,
            "tp": tp_value,
            "vram_ceiling_bytes_per_gpu": hw_spec["vram_cap_bytes"],
            "vram_ceiling_source": hw_spec["vram_ceiling_source"],
            "live_sysfs_readable_gpus": sum(
                1 for p in sysfs_probes if p.get("readable")
            ),
            "live_sysfs_pcie": {
                "gen": hw_spec["topology"].get("live_sysfs_pcie_gen"),
                "link_speed_gts": hw_spec["topology"].get("live_sysfs_link_speed_gts"),
                "link_width": hw_spec["topology"].get("live_sysfs_link_width"),
                "vram_total_bytes_per_gpu": hw_spec["topology"].get(
                    "live_sysfs_vram_total_bytes_per_gpu"
                ),
                "snapshot_utc": snapshot,
            },
            "sha256_canonical": hw_file["sha256_canonical"] if hw_file else None,
            "sha256_raw": hw_file["sha256_raw"] if hw_file else None,
            "bytes": hw_file["bytes"] if hw_file else None,
        },
        "model": {
            "spec_id": model_id,
            "path": generated_relpaths[1],
            "serving_config": model_spec["serving_config"],
            "byte_reconciliation_diff": byte_diff,
            "total_tensors": model_spec["totals"]["total_tensors"],
            "total_bytes": model_spec["totals"]["total_bytes"],
            "total_gib": model_spec["totals"]["total_gib"],
            "total_mib": round(total_mib, 3),
            "pack_sha256": model_spec["source_pack"]["sha256"],
            "sha256_canonical": model_file["sha256_canonical"] if model_file else None,
            "sha256_raw": model_file["sha256_raw"] if model_file else None,
            "bytes": model_file["bytes"] if model_file else None,
        },
        "lockfile": {
            "path": lockfile_path,
            "file_count": file_count,
            "files": files,
            "sealed": not dry_run,
            "dry_run_would_seal": bool(dry_run),
        },
        "snapshot_utc": snapshot,
        "tool_modules": {
            "extract_model_spec": str(extract_path),
            "seal_specs": str(seal_path),
        },
        "warnings": warnings,
        "next_steps": [
            f"python3 /srv/dev-bulk/vj-ds41-swarm/math_engine/vj-math list "
            f"# once {out_dir_resolved} is the active specs dir",
            f"vj-math inspect --hw {resolved_hw_id} --model {model_id} --workload all",
            f"vj-math prove --hw {resolved_hw_id} --model {model_id} --proposal proposal.json",
        ],
    }
    if post_verify is not None:
        payload["post_verify"] = post_verify
    _emit(payload)
    return EXIT_OK


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

class _JsonArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises a clean JSON-mappable error instead of
    printing usage text to stderr."""

    def error(self, message: str) -> None:  # type: ignore[override]
        raise IronRuleInitError(f"invalid arguments: {message}")


def build_parser() -> argparse.ArgumentParser:
    parser = _JsonArgumentParser(
        prog=TOOL_NAME,
        description=(
            "One-command Iron Rule onboarding: generate and seal hw/<hw_id>.json, "
            "models/<model_id>.json and LOCKFILE.json."
        ),
        add_help=True,
    )
    parser.add_argument("--hw-profile", type=Path, default=None,
                        help="VegaJet hw_profile.json path (required unless --verify-only)")
    parser.add_argument("--pack-json", type=Path, default=None,
                        help="VegaJet pack.json path (required unless --verify-only)")
    parser.add_argument("--model-id", default=None,
                        help="Model spec id (required unless --verify-only)")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Target specs directory to generate/seal or verify")
    parser.add_argument("--hw-id", default=None,
                        help="Override derived hardware spec id")
    parser.add_argument("--arch", default=None,
                        help="Override detected GPU arch (e.g. gfx906)")
    parser.add_argument("--tp", type=int, default=None,
                        help="Tensor-parallel degree (default: gpu count)")
    parser.add_argument("--ctx", type=int, default=None,
                        help="Context length for serving_config (default: pack n_ctx_train)")
    parser.add_argument("--vram-ceiling-gib", type=float, default=None,
                        help="Override per-GPU VRAM ceiling in GiB")
    parser.add_argument("--snapshot-utc", default=None,
                        help="Override sysfs snapshot UTC timestamp (reproducible seals)")
    parser.add_argument("--baseline-json", type=Path, default=None,
                        help="Optional baseline spec to copy into baselines/ before sealing")
    parser.add_argument("--sysfs-root", type=Path, default=DEFAULT_SYSFS_ROOT,
                        help=f"PCI sysfs root (default: {DEFAULT_SYSFS_ROOT})")
    parser.add_argument("--tools-dir", type=Path, default=None,
                        help="Directory containing extract_model_spec.py and seal_specs.py")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true",
                      help="Generate + seal in a staging dir; do not touch --out-dir")
    mode.add_argument("--verify-only", action="store_true",
                      help="Only verify --out-dir against its LOCKFILE.json")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    try:
        try:
            args = parser.parse_args(argv)
        except SystemExit as exc:
            # Only --help reaches here (code 0); usage errors raise
            # IronRuleInitError via _JsonArgumentParser.error().
            code = exc.code if isinstance(exc.code, int) else EXIT_ERROR
            return code if code == 0 else EXIT_ERROR
        if args.verify_only:
            return run_verify_only(
                out_dir=args.out_dir,
                lockfile=None,
                tools_dir=args.tools_dir,
            )

        missing = [
            name for name, value in (
                ("--hw-profile", args.hw_profile),
                ("--pack-json", args.pack_json),
                ("--model-id", args.model_id),
            )
            if value is None
        ]
        if missing:
            raise IronRuleInitError(
                "missing required argument(s): " + ", ".join(missing)
            )

        return run_generate(
            hw_profile=args.hw_profile,
            pack_json=args.pack_json,
            model_id=args.model_id,
            out_dir=args.out_dir,
            hw_id=args.hw_id,
            arch_override=args.arch,
            tp=args.tp,
            ctx=args.ctx,
            dry_run=bool(args.dry_run),
            vram_ceiling_gib=args.vram_ceiling_gib,
            snapshot_utc=args.snapshot_utc,
            baseline_json=args.baseline_json,
            sysfs_root=args.sysfs_root,
            tools_dir=args.tools_dir,
        )
    except IronRuleTamperedError as exc:
        _emit({
            "ok": False,
            "tool": TOOL_NAME,
            "tool_version": TOOL_VERSION,
            "error": str(exc),
            "exit_code": EXIT_TAMPERED,
        })
        return EXIT_TAMPERED
    except IronRuleInitError as exc:
        _emit({
            "ok": False,
            "tool": TOOL_NAME,
            "tool_version": TOOL_VERSION,
            "error": str(exc),
            "exit_code": EXIT_ERROR,
        })
        return EXIT_ERROR
    except Exception as exc:  # pragma: no cover - defensive fail-closed
        _emit({
            "ok": False,
            "tool": TOOL_NAME,
            "tool_version": TOOL_VERSION,
            "error": f"unexpected error: {type(exc).__name__}: {exc}",
            "exit_code": EXIT_ERROR,
        })
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
