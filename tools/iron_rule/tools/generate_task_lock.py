#!/usr/bin/env python3
"""Offline TASK_LOCK.json + worker prompt.txt generator for The Iron Rule.

Reads the locked w33 anchors and the lifted gfx906 hot catalog, selects one
bottleneck, computes its exact Amdahl floor / ceiling, derives a tight repo
file allowlist, and emits:

  * TASK_LOCK.json  - machine-readable scope + Amdahl + gate contract
  * prompt.txt      - ready-to-paste worker prompt for that bottleneck

Exit codes
  0  generated / listed OK
  1  usage or input error
  2  hard enforcement failure (Amdahl floor/ceiling or scope violation)

Pure Python stdlib, CPU only, deterministic output (no timestamps).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import posixpath
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "proposal_templates"

DEFAULT_MATH_ENGINE_ROOT = Path(
    os.environ.get("VJ_MATH_ENGINE_ROOT", str(Path(__file__).resolve().parents[1]))
)
DEFAULT_REPO_ROOT = Path(
    os.environ.get("VJ_REPO_ROOT", str(Path(__file__).resolve().parents[3]))
)

HW_ID = "3x_mi50_gfx906"
MODEL_ID = "ds41_giga_fitq_tp3"
ANCHORS_REL = "specs/baselines/w33_anchors.json"
CATALOG_REL = "specs/baselines/lifted_w33_hot_catalog.json"
HW_SPEC_REL = "specs/hw/3x_mi50_gfx906.json"
GATE_REL = "tools/iron_rule_compiler_gate.py"
IRON_RULE_REL = "iron-rule"

EXIT_OK = 0
EXIT_USAGE = 1
EXIT_ENFORCED = 2

# Conservative default when the anchors file has no per-kernel ms for a workload.
DEFAULT_TARGET_SHARE = 0.10
# Suggested seed delta is -10% of the target kernel baseline ms (never > floor).
DEFAULT_DELTA_FRACTION = 0.10
# Default acceptance-lift target for acceptance bottlenecks without --accepted.
DEFAULT_ACCEPT_LIFT = 1.25

FORBIDDEN_PATHS = [
    "math_engine/specs/**",
    "math_engine/specs/LOCKFILE.json",
    "math_engine/specs/hw/**",
    "math_engine/specs/models/**",
    "math_engine/specs/baselines/**",
    "/dev/kfd",
    "gpuq",
]

TEMPLATE_FILES = (
    "decode_m12_kernel.json",
    "raw_m1_kernel.json",
    "wide_prefill_kernel.json",
    "kd_acceptance_lift.json",
    "multi_slot_spec.json",
)


class GeneratorError(Exception):
    exit_code = EXIT_USAGE
    status = "USAGE_ERROR"


class EnforcementError(GeneratorError):
    exit_code = EXIT_ENFORCED
    status = "ENFORCEMENT_ERROR"


# ---------------------------------------------------------------------------
# Deterministic JSON / hashing helpers
# ---------------------------------------------------------------------------

def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise GeneratorError(f"required input file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GeneratorError(f"cannot parse JSON {path}: {exc}") from exc


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Input normalization
# ---------------------------------------------------------------------------

def _kernel_ms(row: Dict[str, Any]) -> float:
    for key in ("total_ms", "ms"):
        if row.get(key) is not None:
            return float(row[key])
    if row.get("us") is not None:
        return float(row["us"]) / 1000.0
    if row.get("us_per_call") is not None:
        calls = float(row.get("calls", 1) or 1)
        return float(row["us_per_call"]) * calls / 1000.0
    return 0.0


def normalize_workloads(anchors: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    raw_workloads = anchors.get("workloads")
    if not isinstance(raw_workloads, dict) or not raw_workloads:
        raise GeneratorError("anchors file has no 'workloads' object")
    result: Dict[str, Dict[str, Any]] = {}
    for name, wl in raw_workloads.items():
        if not isinstance(wl, dict):
            continue
        step_ms = float(wl.get("step_ms") or 0.0)
        if step_ms <= 0.0:
            raise GeneratorError(f"workload '{name}' has invalid step_ms")
        accepted = float(wl.get("accepted_tokens", wl.get("accepted", 1.0)) or 1.0)
        if accepted < 1.0:
            raise GeneratorError(f"workload '{name}' has accepted_tokens < 1.0")
        kernels: Dict[str, Dict[str, Any]] = {}
        raw_kernels = wl.get("kernels") or {}
        if isinstance(raw_kernels, dict):
            items = raw_kernels.items()
        elif isinstance(raw_kernels, list):
            items = [(str(k.get("name", f"kernel_{i}")), k) for i, k in enumerate(raw_kernels)]
        else:
            items = []
        for kname, krow in items:
            if not isinstance(krow, dict):
                continue
            ms = _kernel_ms(krow)
            if ms <= 0.0:
                continue
            kernels[str(kname)] = {
                "name": str(kname),
                "ms": round(ms, 6),
                "calls": int(krow.get("calls", 0) or 0),
                "us_per_call": krow.get("us_per_call"),
                "reported_pct": krow.get("pct"),
                "pct_of_step": round((ms / step_ms) * 100.0, 4),
            }
        result[name] = {
            "name": name,
            "step_ms": step_ms,
            "accepted_tokens": accepted,
            "tok_s": round((accepted * 1000.0) / step_ms, 4),
            "draft_ms": wl.get("draft_ms"),
            "host_ms": wl.get("host_ms"),
            "kernels": kernels,
            "source": f"w33_anchors.workloads.{name}",
        }
    return result


def _compact_kernel(cat_kernel: Dict[str, Any], cat_file: Dict[str, Any]) -> Dict[str, Any]:
    math_ir = cat_kernel.get("math_ir") or {}
    wg = math_ir.get("wg_scenario") or {}
    occ = math_ir.get("occupancy_headroom") or {}
    mix = cat_kernel.get("instruction_mix") or {}
    return {
        "name": cat_kernel.get("name"),
        "hsaco": cat_file.get("hsaco"),
        "hsaco_sha256": cat_file.get("sha256"),
        "vgpr": cat_kernel.get("vgpr_count"),
        "sgpr": cat_kernel.get("sgpr_count"),
        "lds_bytes": cat_kernel.get("lds_bytes"),
        "text_bytes": cat_kernel.get("text_bytes"),
        "kernarg_bytes": cat_kernel.get("kernarg_bytes"),
        "hidden_block_count_x_offset": cat_kernel.get("hidden_block_count_x_offset"),
        "threads_per_wg": wg.get("threads_per_wg"),
        "waves_per_simd": cat_kernel.get("waves_per_simd"),
        "waves_per_cu": cat_kernel.get("waves_per_cu"),
        "max_flat_workgroup_size": cat_kernel.get("max_flat_workgroup_size"),
        "limiting_profile": math_ir.get("limiting_profile"),
        "x4_per_wait": math_ir.get("x4_per_wait"),
        "l1i_utilization_pct": math_ir.get("l1i_utilization_pct"),
        "vmem_ops": math_ir.get("vmem_ops"),
        "valu_ops": math_ir.get("valu_ops"),
        "lds_ops": math_ir.get("lds_ops"),
        "occupancy_headroom": occ,
        "wg_scenario": wg,
        "instruction_mix": {
            "vmem_x4_loads": mix.get("vmem_x4_loads"),
            "s_waitcnt_vmcnt0": mix.get("s_waitcnt_vmcnt0"),
            "s_waitcnt_lgkmcnt0": mix.get("s_waitcnt_lgkmcnt0"),
            "s_barrier": mix.get("s_barrier"),
            "total_instructions": mix.get("total_instructions"),
        },
        "reconfiguration_proposal_ids": [
            p.get("id") for p in (cat_kernel.get("reconfiguration_proposals") or [])
        ],
    }


def index_catalog(catalog: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    files = catalog.get("files")
    if not isinstance(files, list) or not files:
        raise GeneratorError("catalog file has no 'files' list")
    kernel_index: Dict[str, Dict[str, Any]] = {}
    proposal_records: List[Dict[str, Any]] = []
    seen_kernels: set = set()
    for cat_file in files:
        if not isinstance(cat_file, dict):
            continue
        for cat_kernel in cat_file.get("kernels") or []:
            if not isinstance(cat_kernel, dict):
                continue
            name = str(cat_kernel.get("name") or "")
            if not name:
                continue
            if name in seen_kernels:
                raise GeneratorError(f"duplicate catalog kernel name: {name}")
            seen_kernels.add(name)
            compact = _compact_kernel(cat_kernel, cat_file)
            kernel_index[name] = compact
            for proposal in cat_kernel.get("reconfiguration_proposals") or []:
                if not isinstance(proposal, dict):
                    continue
                proposal_records.append({
                    "kernel": name,
                    "proposal": proposal,
                    "catalog_kernel": compact,
                })
    if not kernel_index:
        raise GeneratorError("catalog contains no kernels")
    return kernel_index, proposal_records


# ---------------------------------------------------------------------------
# Bottleneck discovery / selection
# ---------------------------------------------------------------------------

def discover_bottlenecks(
    anchors: Dict[str, Any],
    catalog: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    workloads = normalize_workloads(anchors)
    kernel_index, proposal_records = index_catalog(catalog)

    # anchor kernel -> list[(workload, kernel_row)]
    anchor_hits: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for wl_name, wl in workloads.items():
        for kname, krow in wl["kernels"].items():
            anchor_hits.setdefault(kname, []).append((wl_name, krow))

    # First catalog proposal per kernel (catalog file order, deterministic).
    first_prop_by_kernel: Dict[str, Dict[str, Any]] = {}
    for rec in proposal_records:
        first_prop_by_kernel.setdefault(rec["kernel"], rec["proposal"])

    entries: List[Dict[str, Any]] = []

    # 1. Acceptance-lift entries, one per workload.
    for wl_name, wl in workloads.items():
        entries.append({
            "id": f"acceptance/{wl_name}",
            "aliases": [
                f"acceptance:{wl_name}",
                f"workload:{wl_name}",
                f"workload/{wl_name}",
                f"accept:{wl_name}",
                wl_name,
            ],
            "kind": "acceptance_lift",
            "workload": wl_name,
            "kernel": None,
            "metric": "accepted_tokens",
            "label": f"{wl_name} acceptance lift (E[accepted] {wl['accepted_tokens']})",
            "target_baseline_ms": 0.0,
            "target_baseline_source": "0.0 (acceptance-only; no latency reduction budget)",
            "anchor_kernel": None,
            "catalog_kernel": None,
            "catalog_proposal": None,
            "acceptance_seed": {
                "metric": "accepted_tokens",
                "before": wl["accepted_tokens"],
                "op": ">=",
                "target_default": round(
                    max(wl["accepted_tokens"] + 0.1, wl["accepted_tokens"] * DEFAULT_ACCEPT_LIFT), 4
                ),
            },
        })

    # 2. Anchor kernel entries (locked w33 per-kernel breakdown, e.g. raw_m1).
    for wl_name, wl in workloads.items():
        for kname, krow in wl["kernels"].items():
            cat_kernel = kernel_index.get(kname)
            cat_prop = first_prop_by_kernel.get(kname)
            entries.append({
                "id": f"anchor/{wl_name}/{kname}",
                "aliases": [
                    f"{wl_name}:{kname}",
                    f"anchor:{wl_name}:{kname}",
                    f"anchor/{wl_name}/{kname}",
                ],
                "kind": "anchor_kernel",
                "workload": wl_name,
                "kernel": kname,
                "metric": (cat_prop or {}).get("lever", {}).get("metric"),
                "label": f"{wl_name} kernel {kname} ({krow['ms']} ms, {krow['pct_of_step']}% of step)",
                "target_baseline_ms": krow["ms"],
                "target_baseline_source": (
                    f"w33_anchors.workloads.{wl_name}.kernels.{kname}.total_ms"
                ),
                "anchor_kernel": krow,
                "catalog_kernel": cat_kernel,
                "catalog_proposal": cat_prop,
            })

    # 3. Catalog reconfiguration proposals (static levers from the hot catalog).
    for rec in proposal_records:
        proposal = rec["proposal"]
        ck = rec["catalog_kernel"]
        kname = rec["kernel"]
        lever = proposal.get("lever") or {}
        metric = str(lever.get("metric") or "unknown")
        if kname in anchor_hits:
            wl_name, krow = anchor_hits[kname][0]
            tbm: Optional[float] = krow["ms"]
            tbm_source: Optional[str] = (
                f"w33_anchors.workloads.{wl_name}.kernels.{kname}.total_ms"
            )
        else:
            wl_name = str(proposal.get("workload") or "repeat128")
            if wl_name not in workloads:
                wl_name = "repeat128"
            tbm = None
            tbm_source = None
        entries.append({
            "id": f"catalog/{kname}/{metric}",
            "aliases": [
                str(proposal.get("id") or ""),
                f"catalog:{kname}:{metric}",
                f"{kname}:{metric}",
                f"catalog/{kname}/{metric}",
            ],
            "kind": "catalog_reconfiguration",
            "workload": wl_name,
            "kernel": kname,
            "metric": metric,
            "label": f"{kname} {metric} {lever.get('before')} -> <= {lever.get('target')}",
            "target_baseline_ms": tbm,
            "target_baseline_source": tbm_source,
            "anchor_kernel": None,
            "catalog_kernel": ck,
            "catalog_proposal": proposal,
            "proposal_id": proposal.get("id"),
        })

    # De-duplicate alias lists and sort deterministically by id.
    for e in entries:
        seen = set()
        aliases = []
        for a in e.get("aliases") or []:
            if a and a not in seen:
                seen.add(a)
                aliases.append(a)
        e["aliases"] = aliases
    entries.sort(key=lambda e: e["id"])
    return entries, workloads, kernel_index


def _find_entry(selector: str, entries: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    sel = selector.strip()
    if not sel:
        return None
    for e in entries:
        if e["id"] == sel:
            return e
    for e in entries:
        if sel in e.get("aliases", []):
            return e
    # Case-insensitive id/alias fallback.
    low = sel.lower()
    for e in entries:
        if e["id"].lower() == low or any(a.lower() == low for a in e.get("aliases", [])):
            return e
    return None


def resolve_bottleneck(
    selector: Optional[str],
    entries: Sequence[Dict[str, Any]],
    workload_override: Optional[str],
) -> Dict[str, Any]:
    if selector:
        entry = _find_entry(selector, entries)
        if entry is None:
            # Bare kernel name: prefer anchored kernel entry, else first catalog proposal.
            kernel_matches = [e for e in entries if e.get("kernel") == selector]
            if kernel_matches:
                kernel_matches.sort(
                    key=lambda e: (
                        0 if e["kind"] == "anchor_kernel" else 1,
                        e["id"],
                    )
                )
                entry = kernel_matches[0]
        if entry is None:
            raise GeneratorError(
                f"unknown bottleneck selector '{selector}'. Run with --list to see choices."
            )
    elif workload_override:
        entry = _find_entry(f"acceptance/{workload_override}", entries)
        if entry is None:
            raise GeneratorError(f"unknown workload '{workload_override}'")
    else:
        raise GeneratorError("choose a bottleneck with --bottleneck ID (or run --list)")

    entry = json.loads(json.dumps(entry))  # deep copy
    if workload_override:
        if workload_override not in {e["workload"] for e in entries}:
            raise GeneratorError(f"unknown workload '{workload_override}'")
        if workload_override != entry["workload"]:
            # An anchor-derived target share no longer applies to a different workload.
            if str(entry.get("target_baseline_source") or "").startswith("w33_anchors"):
                entry["target_baseline_ms"] = None
                entry["target_baseline_source"] = None
            entry["workload"] = workload_override
    return entry


def suggest_template(entry: Dict[str, Any]) -> str:
    if entry.get("kind") == "acceptance_lift":
        return "kd_acceptance_lift.json"
    kernel = str(entry.get("kernel") or "").lower()
    wl = str(entry.get("workload") or "")
    if wl == "raw_m1" or "raw_m1" in kernel:
        return "raw_m1_kernel.json"
    if wl.startswith("prefill") or "prefill" in kernel:
        return "wide_prefill_kernel.json"
    if "m6" in kernel or "multi_slot" in kernel or "slot" in kernel:
        return "multi_slot_spec.json"
    if "m12" in kernel:
        return "decode_m12_kernel.json"
    if wl == "repeat128" or wl == "decode":
        return "decode_m12_kernel.json"
    if wl == "prose64":
        return "kd_acceptance_lift.json"
    if wl == "code64":
        return "multi_slot_spec.json"
    return "decode_m12_kernel.json"


def resolve_template(template_arg: Optional[str], entry: Dict[str, Any]) -> Tuple[str, Path]:
    if template_arg:
        candidate = Path(template_arg)
        if candidate.is_file():
            return candidate.name, candidate.resolve()
        in_dir = TEMPLATES_DIR / template_arg
        if in_dir.is_file():
            return in_dir.name, in_dir.resolve()
        raise GeneratorError(
            f"template '{template_arg}' not found; choices: {', '.join(TEMPLATE_FILES)}"
        )
    name = suggest_template(entry)
    path = (TEMPLATES_DIR / name).resolve()
    if not path.is_file():
        raise GeneratorError(f"suggested template missing: {path}")
    return name, path


# ---------------------------------------------------------------------------
# Amdahl / enforcement math
# ---------------------------------------------------------------------------

def compute_amdahl(
    entry: Dict[str, Any],
    workloads: Dict[str, Dict[str, Any]],
    target_baseline_override: Optional[float],
    delta_override: Optional[float],
    accepted_override: Optional[float],
    target_tok_override: Optional[float],
) -> Dict[str, Any]:
    wl_name = entry["workload"]
    if wl_name not in workloads:
        raise GeneratorError(f"unknown workload '{wl_name}'")
    wl = workloads[wl_name]
    base_step = float(wl["step_ms"])
    base_acc = float(wl["accepted_tokens"])
    base_tok = (base_acc * 1000.0) / base_step
    kind = entry["kind"]

    # --- target baseline ms (the reducible share) -------------------------
    if target_baseline_override is not None:
        tbm = float(target_baseline_override)
        tbm_source = "cli --target-baseline-ms"
    elif entry.get("target_baseline_ms") is not None:
        tbm = float(entry["target_baseline_ms"])
        tbm_source = str(entry.get("target_baseline_source") or "bottleneck.target_baseline_ms")
    elif kind == "acceptance_lift":
        tbm = 0.0
        tbm_source = "0.0 (acceptance-only; no latency reduction budget)"
    else:
        tbm = round(base_step * DEFAULT_TARGET_SHARE, 6)
        tbm_source = (
            f"placeholder {DEFAULT_TARGET_SHARE:.0%} of baseline step "
            "(anchors has no per-kernel ms for this workload; override with --target-baseline-ms)"
        )

    if kind == "acceptance_lift" and tbm == 0.0 and target_baseline_override is None:
        floor = base_step
    else:
        if not (0.0 < tbm < base_step):
            raise EnforcementError(
                f"invalid target_baseline_ms={tbm}: must satisfy 0 < target < baseline step "
                f"({base_step} ms) for workload {wl_name}"
            )
        floor = base_step - tbm
    if floor <= 0.0:
        raise EnforcementError(f"Amdahl floor is non-positive ({floor} ms)")

    # --- effective accepted tokens ----------------------------------------
    if accepted_override is not None:
        eff_acc = float(accepted_override)
        if eff_acc < 1.0:
            raise GeneratorError("--accepted must be >= 1.0")
        acc_source = "cli --accepted"
    elif kind == "acceptance_lift":
        eff_acc = round(max(base_acc + 0.1, base_acc * DEFAULT_ACCEPT_LIFT), 4)
        acc_source = (
            f"placeholder acceptance lift {base_acc} -> {eff_acc} "
            f"({DEFAULT_ACCEPT_LIFT:.0%}); override with --accepted"
        )
    else:
        eff_acc = base_acc
        acc_source = f"w33_anchors.workloads.{wl_name}.accepted_tokens"

    amdahl_max_tok = (eff_acc * 1000.0) / floor

    # --- latency delta -----------------------------------------------------
    if delta_override is not None:
        delta = float(delta_override)
        delta_source = "cli --delta-ms"
    elif kind == "acceptance_lift":
        delta = 0.0
        delta_source = "0.0 (acceptance-only proposal)"
    elif entry.get("target_baseline_ms") is not None or target_baseline_override is not None:
        delta = -round(max(0.0001, tbm * DEFAULT_DELTA_FRACTION), 6)
        delta_source = f"suggested = -{DEFAULT_DELTA_FRACTION:.0%} of target_baseline_ms"
    else:
        delta = -round(max(0.0001, tbm * DEFAULT_DELTA_FRACTION), 6)
        delta_source = f"suggested = -{DEFAULT_DELTA_FRACTION:.0%} of placeholder target_baseline_ms"

    # Hard Amdahl floor / no-regression enforcement.
    if delta > 1e-9:
        raise EnforcementError(
            f"net regression violation: delta_ms={delta} > 0 would make the step slower "
            f"(baseline {base_step} ms)"
        )
    if delta < (-tbm) - 1e-9:
        raise EnforcementError(
            f"Amdahl floor violation: delta_ms={delta} removes more than the "
            f"target_baseline_ms={tbm} ms share (minimum allowed is {-tbm} ms)"
        )
    proposed_step = base_step + delta
    if proposed_step <= 0.0 or proposed_step < floor - 1e-9:
        raise EnforcementError(
            f"Amdahl floor violation: proposed step {proposed_step:.6f} ms < floor "
            f"{floor:.6f} ms"
        )
    proposed_tok = (eff_acc * 1000.0) / proposed_step

    # --- claimed target throughput ----------------------------------------
    if target_tok_override is not None:
        target_tok = float(target_tok_override)
        target_source = "cli --target-tok-s"
        if target_tok <= 0.0:
            raise GeneratorError("--target-tok-s must be > 0")
        if target_tok > amdahl_max_tok + 1e-3:
            raise EnforcementError(
                f"Amdahl ceiling violation: claimed {target_tok:.3f} tok/s exceeds ceiling "
                f"{amdahl_max_tok:.3f} tok/s (floor {floor:.4f} ms)"
            )
        if target_tok > proposed_tok + 1e-3:
            raise EnforcementError(
                f"net speedup bound violation: claimed {target_tok:.3f} tok/s exceeds "
                f"modeled proposed {proposed_tok:.3f} tok/s"
            )
    else:
        # Floor to 3 decimals so prove's tolerance is never the only guard.
        target_tok = math.floor(min(proposed_tok, amdahl_max_tok) * 1000.0) / 1000.0
        target_source = "min(modeled proposed tok/s, Amdahl ceiling) floored to 3 decimals"
        if target_tok <= 0.0:
            raise EnforcementError("computed target_tok_s is non-positive")

    if target_tok < base_tok - 1e-6:
        raise EnforcementError(
            f"net regression violation: target {target_tok:.3f} tok/s < baseline {base_tok:.3f} tok/s"
        )

    checks = {
        "delta_within_amdahl_floor": bool(delta >= (-tbm) - 1e-9),
        "target_within_amdahl_ceiling": bool(target_tok <= amdahl_max_tok + 1e-3),
        "target_within_modeled_proposed": bool(target_tok <= proposed_tok + 1e-3),
        "net_speedup_non_negative": bool(target_tok + 1e-6 >= base_tok),
    }
    if not all(checks.values()):
        raise EnforcementError(f"internal Amdahl enforcement failed: {checks}")

    return {
        "baseline_step_ms": round(base_step, 6),
        "accepted_tokens_baseline": base_acc,
        "accepted_tokens_effective": eff_acc,
        "accepted_tokens_source": acc_source,
        "baseline_tok_s": round(base_tok, 4),
        "target_baseline_ms": round(tbm, 6),
        "target_baseline_source": tbm_source,
        "target_pct_of_step": round((tbm / base_step) * 100.0, 4),
        "amdahl_floor_ms": round(floor, 6),
        "amdahl_min_step_ms": round(floor, 6),
        "amdahl_ceiling_tok_s": round(amdahl_max_tok, 4),
        "amdahl_max_tok_s": round(amdahl_max_tok, 4),
        "delta_ms_min": round(-tbm, 6),
        "delta_ms_max": 0.0,
        "delta_ms_suggested": round(delta, 6),
        "delta_ms_source": delta_source,
        "proposed_step_ms": round(proposed_step, 6),
        "proposed_tok_s": round(proposed_tok, 4),
        "target_tok_s": round(target_tok, 4),
        "target_tok_s_source": target_source,
        "min_speedup_vs_baseline": round(target_tok / base_tok, 4),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Scope locking (allowed files)
# ---------------------------------------------------------------------------

def _strip_slot_suffix(kernel: str) -> str:
    return re.sub(r"_(m1|m4|m6|m12|w4a4|w4a8|q8)$", "", kernel)


def _kernel_stem_candidates(kernel: str) -> List[str]:
    cands: List[str] = []

    def add(value: str) -> None:
        if value and value not in cands:
            cands.append(value)

    add(kernel)
    add(_strip_slot_suffix(kernel))
    for base in list(cands):
        if base.startswith("vj_verify_"):
            add("vj_ds41_" + base[len("vj_verify_"):])
        if base.startswith("vj_ds41_"):
            add("vj_verify_" + base[len("vj_ds41_"):])
    return cands


def derive_allowed_files(entry: Dict[str, Any], repo_root: Path) -> Tuple[List[str], str]:
    kernel = entry.get("kernel")
    if kernel:
        kernel_dir = repo_root / "ops" / "kernels"
        existing: List[str] = []
        if kernel_dir.is_dir():
            try:
                names = sorted(p.name for p in kernel_dir.iterdir() if p.is_file())
            except OSError:
                names = []
            for cand in _kernel_stem_candidates(str(kernel)):
                stem = cand[:-4] if cand.endswith(".hip") else cand
                hip = f"{stem}.hip"
                if hip in names:
                    existing.append(f"ops/kernels/{hip}")
                    for ext in (".kernargs", ".hpp", ".abi"):
                        side = f"{stem}{ext}"
                        if side in names:
                            existing.append(f"ops/kernels/{side}")
                    break
        if existing:
            return existing, f"derived from kernel symbol '{kernel}' under ops/kernels/"
        # Deterministic fallback even when the repo is not mounted in this sandbox.
        return [
            f"ops/kernels/{kernel}.hip",
            f"ops/kernels/{kernel}.kernargs",
        ], f"fallback naming for kernel symbol '{kernel}'"

    # Acceptance-lift tasks touch draft acceptance policy, not kernel code.
    candidates = [
        "universal_draft/core/fusion_pass.cpp",
        "universal_draft/core/tiny_execution.cpp",
        "core/acceptmoe_budget.hpp",
    ]
    existing = [c for c in candidates if (repo_root / c).is_file()]
    if existing:
        return existing, "derived draft acceptance policy sources"
    return ["universal_draft/core/tiny_execution.cpp"], "fallback draft acceptance policy source"


def _path_is_within(path: str, base: str) -> bool:
    return path == base or path.startswith(base + "/")


def _matches_forbidden_path(norm_path: str, pattern: str) -> bool:
    """Programmatically match a normalized repo-relative path against FORBIDDEN_PATHS."""
    pat = pattern.strip().replace("\\", "/")
    if pat.endswith("/**"):
        base = pat[:-3].rstrip("/")
        return bool(base) and _path_is_within(norm_path, base)
    candidates = [pat]
    if pat.startswith("/"):
        candidates.append(pat.lstrip("/"))
    return any(base and _path_is_within(norm_path, base) for base in candidates)


def validate_allowed_files(files: Sequence[str], repo_root: Path) -> List[str]:
    if not files:
        raise EnforcementError("scope violation: allowed_files must not be empty")
    cleaned: List[str] = []
    seen = set()
    for raw in files:
        if not isinstance(raw, str) or not raw.strip():
            raise EnforcementError("scope violation: empty allowed file entry")
        if "\x00" in raw:
            raise EnforcementError("scope violation: NUL byte in allowed file")
        p = raw.strip().replace("\\", "/")
        if p.startswith("/"):
            raise EnforcementError(
                f"scope violation: allowed file must be repo-relative, got absolute '{raw}'"
            )
        norm = posixpath.normpath(p)
        if norm in ("", ".", "..") or norm.startswith("../") or norm.startswith("/"):
            raise EnforcementError(
                f"scope violation: allowed file escapes repo root: '{raw}'"
            )
        # Check the normalized form (collapses internal '.'/'..' and '//').
        for forbidden in FORBIDDEN_PATHS:
            if _matches_forbidden_path(norm, forbidden):
                raise EnforcementError(
                    f"scope violation: forbidden path in allowlist: '{raw}' "
                    f"(normalized '{norm}' matches '{forbidden}')"
                )
        if norm in seen:
            continue
        # If repo root exists and an allowed path is an actual directory, reject it.
        target = repo_root / norm
        if target.exists() and target.is_dir():
            raise EnforcementError(
                f"scope violation: allowed file entry is a directory, not a file: '{raw}'"
            )
        seen.add(norm)
        cleaned.append(norm)
    if not cleaned:
        raise EnforcementError("scope violation: allowed_files resolved to empty list")
    return cleaned


# ---------------------------------------------------------------------------
# TASK_LOCK + worker prompt construction
# ---------------------------------------------------------------------------

def build_task_lock(
    entry: Dict[str, Any],
    workloads: Dict[str, Dict[str, Any]],
    amdahl: Dict[str, Any],
    template_name: str,
    template_path: Path,
    math_root: Path,
    repo_root: Path,
    anchors_path: Path,
    catalog_path: Path,
    anchors_sha: str,
    catalog_sha: str,
) -> Dict[str, Any]:
    wl = workloads[entry["workload"]]
    allowed_files = entry["allowed_files"]
    kernel = entry.get("kernel")
    metric = entry.get("metric")
    proposal = entry.get("catalog_proposal")
    lever = (proposal or {}).get("lever")
    if lever is None and entry.get("acceptance_seed"):
        lever = entry["acceptance_seed"]

    gating_seed = {
        "bottleneck": entry["id"],
        "workload": entry["workload"],
        "kernel": kernel,
        "template": template_name,
        "target_baseline_ms": amdahl["target_baseline_ms"],
        "delta_ms": amdahl["delta_ms_suggested"],
        "accepted_tokens": amdahl["accepted_tokens_effective"],
        "allowed_files": sorted(allowed_files),
        "allowed_files_source": entry.get("allowed_files_source"),
    }
    task_id = "VJ-" + sha256_text(canonical_json(gating_seed))[:12].upper()

    # Keep the `iron-rule` command name (do not resolve the symlink to vj-math).
    iron_rule = str(math_root / IRON_RULE_REL)
    gate_script = str(math_root / GATE_REL)
    hw_spec = str((math_root / HW_SPEC_REL))
    prove_command = (
        f"{iron_rule} prove --hw {HW_ID} --model {MODEL_ID} "
        f"--proposal proposal.json --pretty"
    )
    kernel_arg = kernel if kernel else "<kernel_symbol>"
    compiler_gate_command = (
        f"python3 {gate_script} --hw {hw_spec} --proposal proposal.json "
        f"--hsaco <candidate.hsaco> --baseline-hsaco <baseline.hsaco> "
        f"--kernel {kernel_arg}"
    )
    verify_code_command = (
        f"{iron_rule} verify-code --proposal proposal.json "
        f"--actual-vgpr <vgpr> --actual-spills <spills> "
        f"--actual-dispatches <dispatches> --actual-grid <grid>"
    )

    task_lock = {
        "schema_version": "1.0",
        "kind": "vj_task_lock",
        "task_id": task_id,
        "generator": {
            "name": "generate_task_lock.py",
            "version": "1.0",
            "offline": True,
            "stdlib_only": True,
        },
        "inputs": {
            "math_engine_root": str(math_root),
            "repo_root": str(repo_root),
            "anchors": {"path": str(anchors_path), "sha256": anchors_sha},
            "hot_catalog": {"path": str(catalog_path), "sha256": catalog_sha},
            "hw_id": HW_ID,
            "model_id": MODEL_ID,
            "schema_command": f"{iron_rule} schema",
        },
        "bottleneck": {
            "id": entry["id"],
            "kind": entry["kind"],
            "label": entry.get("label"),
            "workload": entry["workload"],
            "kernel": kernel,
            "metric": metric,
            "anchor_kernel": entry.get("anchor_kernel"),
            "catalog_kernel": entry.get("catalog_kernel"),
            "catalog_proposal": proposal,
            "catalog_proposal_id": entry.get("proposal_id") or (proposal or {}).get("id"),
            "lever": lever,
            "workload_baseline": {
                "step_ms": wl["step_ms"],
                "accepted_tokens": wl["accepted_tokens"],
                "tok_s": wl["tok_s"],
                "kernels": wl["kernels"],
            },
            "proposal_template": template_name,
            "proposal_template_path": str(template_path),
            "proposal_template_sha256": sha256_file(template_path) if template_path.is_file() else None,
        },
        "amdahl": amdahl,
        "scope": {
            "repo_root": str(repo_root),
            "allowed_files": allowed_files,
            "allowed_files_source": entry.get("allowed_files_source"),
            "forbidden_paths": FORBIDDEN_PATHS,
            "allowed_artifacts": [
                "proposal.json",
                "proof.json",
                "compiler_gate.json",
                "verify_code.json",
            ],
            "rule": (
                "Modify ONLY paths listed in scope.allowed_files inside repo_root. "
                "Never touch math_engine/specs/**, /dev/kfd, or gpuq. If a needed file "
                "is not in allowed_files, STOP and request a re-scoped TASK_LOCK."
            ),
        },
        "gates": {
            "schema": {
                "command": f"{iron_rule} schema",
                "required_exit_code": 0,
            },
            "prove": {
                "command": prove_command,
                "required_exit_code": 0,
                "required_verdict": "PROVED",
                "save_stdout_to": "proof.json",
            },
            "compiler_gate": {
                "command": compiler_gate_command,
                "gate_script": gate_script,
                "required_exit_code": 0,
                "required_verdict": "VERIFIED_1TO1",
                "save_stdout_to": "compiler_gate.json",
                "note": (
                    "If proposal.json sets expected_dispatches or expected_grid, also pass "
                    "--actual-dispatches/--actual-grid; otherwise omit the proposal keys."
                ),
            },
            "verify_code": {
                "command": verify_code_command,
                "required_exit_code": 0,
                "required_verdict": "PROVED",
                "optional": True,
            },
        },
        "deliverables": {
            "proposal_json": "proposal.json",
            "proof_json": "proof.json",
            "compiler_gate_json": "compiler_gate.json",
            "proof_required_verdict": "PROVED",
            "compiler_gate_required_verdict": "VERIFIED_1TO1",
            "modified_files_must_be_subset_of": "scope.allowed_files",
        },
        "acceptance_criteria": [
            "proposal.json validates against `iron-rule schema`",
            "`iron-rule prove` exits 0 with status/verdict PROVED",
            "proposed delta_ms >= -target_baseline_ms (Amdahl floor) and <= 0",
            "claimed target_tok_s <= amdahl_ceiling_tok_s and <= modeled proposed tok/s",
            "iron_rule_compiler_gate.py exits 0 with verdict VERIFIED_1TO1 against the baseline HSACO",
            "zero register spills and private_segment_fixed_size == 0",
            "git diff only touches paths in scope.allowed_files",
        ],
    }
    return task_lock


def build_prompt(lock: Dict[str, Any]) -> str:
    b = lock["bottleneck"]
    a = lock["amdahl"]
    s = lock["scope"]
    g = lock["gates"]
    allowed = "\n".join(f"  - {path}" for path in s["allowed_files"])
    lever = b.get("lever")
    if isinstance(lever, dict) and lever:
        lever_line = (
            f"metric={lever.get('metric')} before={lever.get('before')} "
            f"op={lever.get('op', '<=')} target={lever.get('target')}"
        )
        extra = []
        for k in ("min_x4_loads", "target_x4_per_wait", "target_waves_per_simd"):
            if lever.get(k) is not None:
                extra.append(f"{k}={lever.get(k)}")
        if extra:
            lever_line += " (" + ", ".join(extra) + ")"
    else:
        lever_line = "not cataloged; choose a measurable configuration lever and prove it"
    proposal_line = (
        f"catalog proposal id={b.get('catalog_proposal_id')}"
        if b.get("catalog_proposal_id")
        else "no catalog reconfiguration proposal for this bottleneck"
    )
    lines = [
        f"# TASK LOCK {lock['task_id']} — The Iron Rule (VegaJet gfx906)",
        "",
        "You are a VegaJet optimization worker assigned to exactly ONE bottleneck.",
        "TASK_LOCK.json next to this prompt is authoritative. Do not widen scope.",
        "",
        "## Bottleneck",
        f"- id: {b['id']} ({b['kind']})",
        f"- label: {b.get('label')}",
        f"- workload: {b['workload']}",
        f"- kernel: {b.get('kernel')}",
        f"- lever: {lever_line}",
        f"- {proposal_line}",
        f"- baseline step: {a['baseline_step_ms']} ms, "
        f"E[accepted]={a['accepted_tokens_baseline']}, baseline={a['baseline_tok_s']} tok/s",
        f"- effective accepted tokens: {a['accepted_tokens_effective']} ({a['accepted_tokens_source']})",
        "",
        "## Scope lock (hard)",
        f"- repo root: {s['repo_root']}",
        "- allowed files to modify (ONLY these):",
        allowed,
        f"- allowed files source: {s.get('allowed_files_source')}",
        "- forbidden: every other repo path, plus " + ", ".join(s["forbidden_paths"]),
        "- never edit locked HW/model/baseline specs or the math engine.",
        "- if a change requires a file outside allowed_files, STOP and report BLOCKED_SCOPE.",
        "",
        "## Amdahl floor and ceiling (hard)",
        f"- target baseline share: {a['target_baseline_ms']} ms "
        f"({a['target_pct_of_step']}% of step; source: {a['target_baseline_source']})",
        f"- Amdahl floor (minimum possible step): {a['amdahl_floor_ms']} ms",
        f"- allowed latency delta: {a['delta_ms_min']} ms <= delta_ms <= {a['delta_ms_max']} ms "
        f"(suggested {a['delta_ms_suggested']} ms; {a['delta_ms_source']})",
        f"- Amdahl throughput ceiling: {a['amdahl_ceiling_tok_s']} tok/s",
        f"- modeled proposed step: {a['proposed_step_ms']} ms -> {a['proposed_tok_s']} tok/s",
        f"- seed claim target: {a['target_tok_s']} tok/s ({a['target_tok_s_source']})",
        "- a claim above the ceiling, or a delta below the floor, is DISPROVED and must be rejected.",
        "",
        "## Required workflow (all gates must pass)",
        f"1. Start from the validated template: {b['proposal_template_path']}",
        "   Copy it to proposal.json, update id/title/kernel fields to match this task,",
        "   and set delta_ms / target_tok_s within the Amdahl budget above.",
        f"2. Schema + proof gate (run against the locked math engine):",
        f"   {g['schema']['command']}",
        f"   {g['prove']['command']}",
        f"   Require exit code 0 and status/verdict PROVED; save stdout to {g['prove']['save_stdout_to']}.",
        "3. Implement the change ONLY inside scope.allowed_files, then build the candidate HSACO.",
        "4. 1:1 compiler gate against the candidate and baseline HSACO:",
        f"   {g['compiler_gate']['command']}",
        f"   Require exit code 0 and verdict VERIFIED_1TO1; save stdout to {g['compiler_gate']['save_stdout_to']}.",
        "   (If proposal.json contains expected_dispatches/expected_grid, pass matching",
        "    --actual-dispatches/--actual-grid to the gate.)",
        "5. Optional sanity check from the proof gate:",
        f"   {g['verify_code']['command']}",
        "",
        "## Deliverables",
        "- proposal.json (schema-valid, PROVED)",
        "- proof.json (iron-rule prove output, exit 0 / PROVED)",
        "- compiler_gate.json (iron_rule_compiler_gate.py output, exit 0 / VERIFIED_1TO1)",
        "- changed-file list showing every modified path is inside scope.allowed_files",
        "- one-paragraph measurement note (baseline vs candidate, accepted tokens, tok/s)",
        "",
        "## Stop conditions",
        "- iron-rule prove returns DISPROVED (exit 2) or TAMPERED_SPEC (exit 3)",
        "- iron_rule_compiler_gate.py reports COMPILER_DRIFT or USAGE_ERROR (exit != 0)",
        "- a required edit falls outside scope.allowed_files",
        "- claimed tok/s exceeds the Amdahl ceiling or delta_ms goes below the Amdahl floor",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _list_payload(entries: Sequence[Dict[str, Any]], workload_filter: Optional[str]) -> Dict[str, Any]:
    rows = []
    for e in entries:
        if workload_filter and e["workload"] != workload_filter:
            continue
        rows.append({
            "id": e["id"],
            "kind": e["kind"],
            "workload": e["workload"],
            "kernel": e.get("kernel"),
            "metric": e.get("metric"),
            "label": e.get("label"),
            "target_baseline_ms": e.get("target_baseline_ms"),
            "suggested_template": suggest_template(e),
            "aliases": e.get("aliases"),
        })
    rows.sort(key=lambda r: r["id"])
    return {"ok": True, "status": "OK", "bottlenecks": rows, "count": len(rows)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="generate_task_lock.py",
        description=(
            "Generate a scope-locked TASK_LOCK.json + worker prompt.txt from the locked "
            "w33 anchors and lifted gfx906 hot catalog."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 generate_task_lock.py --list\n"
            "  python3 generate_task_lock.py --bottleneck raw_m1:vj_ds41_fitq_raw_down_h128 --out-dir ./task_raw\n"
            "  python3 generate_task_lock.py --bottleneck catalog:vj_ds41_verify_wob_ar_v6_m12:s_waitcnt_vmcnt0 --out-dir ./task_m12\n"
            "  python3 generate_task_lock.py --bottleneck acceptance:prose64 --out-dir ./task_kd\n"
        ),
    )
    parser.add_argument("--bottleneck", "-b", help="Bottleneck id/alias/kernel/proposal id (see --list).")
    parser.add_argument("--workload", help="Workload override or acceptance-lift target.")
    parser.add_argument("--list", action="store_true", help="List available bottlenecks as JSON and exit.")
    parser.add_argument(
        "--math-engine-root",
        type=Path,
        default=DEFAULT_MATH_ENGINE_ROOT,
        help=f"Locked math engine root (default: {DEFAULT_MATH_ENGINE_ROOT}).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help=f"VegaJet repo root for allowed_files (default: {DEFAULT_REPO_ROOT}).",
    )
    parser.add_argument("--template", help="Template filename or path override.")
    parser.add_argument("--target-baseline-ms", type=float, help="Explicit reducible kernel share.")
    parser.add_argument("--delta-ms", type=float, help="Explicit proposed step latency delta (<= 0).")
    parser.add_argument("--accepted", type=float, help="Effective accepted tokens per step.")
    parser.add_argument("--target-tok-s", type=float, help="Explicit target throughput claim.")
    parser.add_argument(
        "--allowed-file",
        action="append",
        dest="allowed_files",
        help="Repo-relative allowed file (repeatable; overrides derived allowlist).",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("."), help="Output directory.")
    return parser


def run(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        math_root = args.math_engine_root.resolve()
        repo_root = args.repo_root.resolve()
        anchors_path = math_root / ANCHORS_REL
        catalog_path = math_root / CATALOG_REL
        anchors = load_json(anchors_path)
        catalog = load_json(catalog_path)
        anchors_sha = sha256_file(anchors_path)
        catalog_sha = sha256_file(catalog_path)
        entries, workloads, _kernel_index = discover_bottlenecks(anchors, catalog)

        if args.list:
            payload = _list_payload(entries, args.workload)
            sys.stdout.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
            return EXIT_OK

        entry = resolve_bottleneck(args.bottleneck, entries, args.workload)

        # Template resolution (validate before writing anything).
        template_name, template_path = resolve_template(args.template, entry)
        load_json(template_path)  # must be valid JSON

        # Allowed-file scope resolution + validation (hard scope lock).
        if args.allowed_files:
            raw_allowed = list(args.allowed_files)
            allowed_source = "cli --allowed-file"
        else:
            raw_allowed, allowed_source = derive_allowed_files(entry, repo_root)
        allowed_files = validate_allowed_files(raw_allowed, repo_root)
        entry["allowed_files"] = allowed_files
        entry["allowed_files_source"] = allowed_source

        amdahl = compute_amdahl(
            entry,
            workloads,
            args.target_baseline_ms,
            args.delta_ms,
            args.accepted,
            args.target_tok_s,
        )

        lock = build_task_lock(
            entry,
            workloads,
            amdahl,
            template_name,
            template_path,
            math_root,
            repo_root,
            anchors_path,
            catalog_path,
            anchors_sha,
            catalog_sha,
        )
        prompt_text = build_prompt(lock)

        out_dir = args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        lock_path = out_dir / "TASK_LOCK.json"
        prompt_path = out_dir / "prompt.txt"
        write_json(lock_path, lock)
        prompt_path.write_text(prompt_text, encoding="utf-8")

        summary = {
            "ok": True,
            "status": "OK",
            "task_id": lock["task_id"],
            "bottleneck": lock["bottleneck"]["id"],
            "workload": lock["bottleneck"]["workload"],
            "template": template_name,
            "task_lock": str(lock_path.resolve()),
            "prompt": str(prompt_path.resolve()),
            "allowed_files": allowed_files,
            "amdahl_floor_ms": lock["amdahl"]["amdahl_floor_ms"],
            "amdahl_ceiling_tok_s": lock["amdahl"]["amdahl_ceiling_tok_s"],
            "target_tok_s": lock["amdahl"]["target_tok_s"],
        }
        sys.stdout.write(json.dumps(summary, sort_keys=True, separators=(",", ":")) + "\n")
        return EXIT_OK
    except GeneratorError as exc:
        payload = {"ok": False, "status": exc.status, "error": str(exc)}
        sys.stdout.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
        return exc.exit_code
    except OSError as exc:
        payload = {"ok": False, "status": "USAGE_ERROR", "error": str(exc)}
        sys.stdout.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
        return EXIT_USAGE


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
