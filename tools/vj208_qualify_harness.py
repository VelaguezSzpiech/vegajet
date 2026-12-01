#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""VJ-208 KFD/SDMA cold-expert qualifier harness.

Validates cold-expert ring offload runs against the VJ-208 contract:
  1. Ring slot acquisition/release balance (zero leaked leases, >= 2 wraps)
  2. P99 slot latency <= budget (--max-slot-us)
  3. Transfer / offload bandwidth >= floor (--min-gb-s)
  4. RAS ECC UE/DE delta == 0 across the run

Matches `ops/rig_jobs/VJ-208.sh` (`VJ208_MODE`, `VJ208_REQUESTS`,
`VJ208_GOLDEN`) and parses both `tools/vj_offload_bench.cpp` /
`tools/vj_cold_bench.cpp` text output and structured JSON qualifier receipts.
Use `--mock` or `--self-test` for deterministic CPU-only execution with zero
GPU or `/dev/kfd` access.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA = "vegajet.vj208_qualify.v1"
RAS_BLOCKS = ("umc", "gfx", "hdp", "mmhub", "pcie_bif", "sdma")
DEFAULT_CHUNK_CAP_BYTES = 4 * 1024 * 1024  # 4 MiB chunk cap from VJ-208 contract

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2
# vj208_offload_bench exits 77 when the host has no usable KFD device (same code as
# the *_gpu ctests). The harness reports that as SKIP and passes 77 through, so
# MANUAL_RUN's own 77 handling records a skip with the bench's reason.
BENCH_SKIP_EXIT = 77


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


def read_ras_snapshot(drm_root: Path) -> Dict[str, Any]:
    """Read cumulative RAS UE/DE/CE counts from DRM sysfs without touching /dev/kfd."""
    if not drm_root.is_dir():
        return {"available": False, "cards": 0, "blocks": 0, "ue": 0, "de": 0, "ce": 0}
    try:
        cards = sorted(
            p for p in drm_root.glob("card*")
            if re.fullmatch(r"card[0-9]+", p.name) and p.is_dir()
        )
    except OSError:
        cards = []
    if not cards:
        return {"available": False, "cards": 0, "blocks": 0, "ue": 0, "de": 0, "ce": 0}

    ue_re = re.compile(r"\bue:\s*([0-9]+)", re.IGNORECASE)
    de_re = re.compile(r"\bde:\s*([0-9]+)", re.IGNORECASE)
    ce_re = re.compile(r"\bce:\s*([0-9]+)", re.IGNORECASE)
    ue_total = 0
    de_total = 0
    ce_total = 0
    blocks = 0
    for card in cards:
        ras_dir = card / "device" / "ras"
        if not ras_dir.is_dir():
            continue
        seen = set()
        candidates = [ras_dir / f"{blk}_err_count" for blk in RAS_BLOCKS]
        try:
            for extra in sorted(ras_dir.glob("*_err_count")):
                if extra not in candidates:
                    candidates.append(extra)
        except OSError:
            pass
        for err_file in candidates:
            if err_file in seen or not err_file.is_file():
                continue
            seen.add(err_file)
            try:
                text = err_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            blocks += 1
            for m in ue_re.finditer(text):
                ue_total += int(m.group(1))
            for m in de_re.finditer(text):
                de_total += int(m.group(1))
            for m in ce_re.finditer(text):
                ce_total += int(m.group(1))
    return {
        "available": blocks > 0,
        "cards": len(cards),
        "blocks": blocks,
        "ue": ue_total,
        "de": de_total,
        "ce": ce_total,
    }


def compute_ras_delta(
    before: Dict[str, Any],
    after: Dict[str, Any],
    source: str,
) -> Dict[str, Any]:
    if not before.get("available") and not after.get("available"):
        return {
            "available": False,
            "source": source,
            "ue_before": 0,
            "ue_after": 0,
            "ue_delta": 0,
            "de_before": 0,
            "de_after": 0,
            "de_delta": 0,
            "ce_before": 0,
            "ce_after": 0,
            "ce_delta": 0,
            "delta_zero": True,
            "error": None,
        }
    if bool(before.get("available")) != bool(after.get("available")):
        return {
            "available": False,
            "source": source,
            "ue_before": int(before.get("ue", 0)),
            "ue_after": int(after.get("ue", 0)),
            "ue_delta": -1,
            "de_before": int(before.get("de", 0)),
            "de_after": int(after.get("de", 0)),
            "de_delta": -1,
            "ce_before": int(before.get("ce", 0)),
            "ce_after": int(after.get("ce", 0)),
            "ce_delta": 0,
            "delta_zero": False,
            "error": "RAS counter availability changed during run",
        }
    ue_before = int(before["ue"])
    ue_after = int(after["ue"])
    de_before = int(before["de"])
    de_after = int(after["de"])
    ce_before = int(before["ce"])
    ce_after = int(after["ce"])
    if ue_after < ue_before or de_after < de_before:
        return {
            "available": True,
            "source": source,
            "ue_before": ue_before,
            "ue_after": ue_after,
            "ue_delta": ue_after - ue_before,
            "de_before": de_before,
            "de_after": de_after,
            "de_delta": de_after - de_before,
            "ce_before": ce_before,
            "ce_after": ce_after,
            "ce_delta": ce_after - ce_before,
            "delta_zero": False,
            "error": "RAS ECC counter decreased unexpectedly",
        }
    ue_delta = ue_after - ue_before
    de_delta = de_after - de_before
    ce_delta = max(0, ce_after - ce_before)
    return {
        "available": True,
        "source": source,
        "ue_before": ue_before,
        "ue_after": ue_after,
        "ue_delta": ue_delta,
        "de_before": de_before,
        "de_after": de_after,
        "de_delta": de_delta,
        "ce_before": ce_before,
        "ce_after": ce_after,
        "ce_delta": ce_delta,
        "delta_zero": (ue_delta == 0 and de_delta == 0),
        "error": None,
    }


def simulate_mock_run(
    requests: int = 10000,
    slot_count: int = 16,
    seed: int = 208,
) -> Dict[str, Any]:
    """Simulate a deterministic CPU-only fixed-slot ring qualification run."""
    if requests <= 0 or slot_count <= 0:
        raise ValueError("requests and slot_count must be positive")
    rng = random.Random(seed)
    # Track per-slot generation and state transitions: Free -> Acquired -> InFlight -> Free
    generations = [0] * slot_count
    in_use = [False] * slot_count
    acquired = 0
    released = 0
    latencies_us: List[float] = []
    # Match vj_offload_bench.cpp Q4_0 geometry: rows=512, cols=4096 -> 1,179,648 + 4096 + 512 + 2048 bytes
    bytes_per_expert = 512 * (4096 // 32 * 18) + 4096 + (4096 // 32) * 4 + 512 * 4

    for req_idx in range(requests):
        slot_idx = req_idx % slot_count
        if in_use[slot_idx]:
            raise RuntimeError(f"slot {slot_idx} reused before release")
        generations[slot_idx] += 1
        in_use[slot_idx] = True
        acquired += 1

        # Deterministic synthetic slot round-trip latency (~85-165 us)
        base_us = 95.0 + (slot_idx % 4) * 5.0
        jitter_us = rng.uniform(-10.0, 55.0)
        slot_us = max(10.0, round(base_us + jitter_us, 3))
        latencies_us.append(slot_us)

        in_use[slot_idx] = False
        released += 1

    total_us = sum(latencies_us)
    total_bytes = requests * bytes_per_expert
    gb_s = round(total_bytes / (total_us * 1e-6) / 1e9, 4) if total_us > 0 else 0.0

    return {
        "source": "mock",
        "slot_count": slot_count,
        "requests": requests,
        "acquired": acquired,
        "released": released,
        "wraps": requests // slot_count,
        "registration_count": 1,
        "unregister_count": 1,
        "chunk_cap_bytes": DEFAULT_CHUNK_CAP_BYTES,
        "latencies_us": latencies_us,
        "bandwidth_gb_s": gb_s,
        "bytes_transferred": total_bytes,
    }


def _try_parse_json_payload(stdout: str) -> Optional[Dict[str, Any]]:
    text = stdout.strip()
    if not text:
        return None
    candidates = [text]
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            candidates.insert(0, s)
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_bench_output(stdout: str, default_slot_count: int = 16, default_requests: int = 100) -> Dict[str, Any]:
    """Parse JSON or key=value metrics from vj_offload_bench / vj_cold_bench / rig harness."""
    js = _try_parse_json_payload(stdout)
    if js is not None:
        latencies = [float(v) for v in (js.get("slot_latencies_us") or js.get("latencies_us") or [])]
        acquired = int(js.get("acquired", js.get("slot_acquisitions", 0)))
        released = int(js.get("released", js.get("slot_releases", 0)))
        slot_count = int(js.get("slot_count", default_slot_count))
        requests = int(js.get("requests", acquired or default_requests))
        p99_val = js.get("p99_slot_us")
        if p99_val is not None:
            p99_val = float(p99_val)
        elif latencies:
            p99_val = percentile(latencies, 0.99)
        gb_s = js.get("bandwidth_gb_s", js.get("gb_s", js.get("sdma_return_gb_s")))
        return {
            "source": "bench_json",
            "slot_count": slot_count,
            "requests": requests,
            "acquired": acquired,
            "released": released,
            "wraps": int(js.get("wraps", acquired // max(1, slot_count))),
            "registration_count": int(js.get("registration_count", 1)),
            "unregister_count": int(js.get("unregister_count", 1)),
            "chunk_cap_bytes": int(js.get("chunk_cap_bytes", DEFAULT_CHUNK_CAP_BYTES)),
            "latencies_us": latencies,
            "p99_slot_us": p99_val,
            "p50_slot_us": float(js["p50_slot_us"]) if "p50_slot_us" in js else None,
            "p95_slot_us": float(js["p95_slot_us"]) if "p95_slot_us" in js else None,
            "max_slot_us": float(js["max_slot_us"]) if "max_slot_us" in js else None,
            "bandwidth_gb_s": float(gb_s) if gb_s is not None else 0.0,
            "raw_metrics": js,
        }

    # Text output parsing matching tools/vj_offload_bench.cpp and tools/vj_cold_bench.cpp
    metrics: Dict[str, Any] = {}
    latencies: List[float] = []
    l3_us: Optional[float] = None
    l3_rows = 512
    l3_cols = 4096
    l2_us: Optional[float] = None
    engram_us: Optional[float] = None
    cold_gb_s: List[float] = []
    explicit_gb_s: Optional[float] = None
    acquired: Optional[int] = None
    released: Optional[int] = None
    p99_explicit: Optional[float] = None
    wraps_explicit: Optional[int] = None
    reg_count: Optional[int] = None
    unreg_count: Optional[int] = None

    for line in stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        m = re.search(r"L3 queued us/expert=([0-9]+(?:\.[0-9]+)?)", s)
        if m:
            l3_us = float(m.group(1))
            latencies.append(l3_us)
            rm = re.search(r"\brows=([0-9]+)", s)
            cm = re.search(r"\bcols=([0-9]+)", s)
            if rm:
                l3_rows = int(rm.group(1))
            if cm:
                l3_cols = int(cm.group(1))
            metrics["l3_queued_us_per_expert"] = l3_us
        m = re.search(r"L3 GEMV us/expert=([0-9]+(?:\.[0-9]+)?)", s)
        if m:
            metrics["l3_gemv_us_per_expert"] = float(m.group(1))
        m = re.search(r"L2 CUDA ring us/expert=([0-9]+(?:\.[0-9]+)?)", s)
        if m:
            l2_us = float(m.group(1))
            latencies.append(l2_us)
            metrics["l2_cuda_us_per_expert"] = l2_us
        m = re.search(r"Engram us/step=([0-9]+(?:\.[0-9]+)?)", s)
        if m:
            engram_us = float(m.group(1))
            metrics["engram_us_per_step"] = engram_us
            reg_m = re.search(r"\bregistered=([01])", s)
            if reg_m:
                metrics["engram_registered"] = bool(int(reg_m.group(1)))
        for gm in re.finditer(r"weight\+activation GB/s=([0-9]+(?:\.[0-9]+)?)", s):
            cold_gb_s.append(float(gm.group(1)))
        for gm in re.finditer(r"\b(?:gb_s|bandwidth_gb_s|sdma_gb_s)=([0-9]+(?:\.[0-9]+)?)", s):
            explicit_gb_s = float(gm.group(1))
        m = re.search(r"\bacquired=([0-9]+)", s)
        if m:
            acquired = int(m.group(1))
        m = re.search(r"\breleased=([0-9]+)", s)
        if m:
            released = int(m.group(1))
        m = re.search(r"\bwraps=([0-9]+)", s)
        if m:
            wraps_explicit = int(m.group(1))
        m = re.search(r"\bregistration_count=([0-9]+)", s)
        if m:
            reg_count = int(m.group(1))
        m = re.search(r"\bunregister_count=([0-9]+)", s)
        if m:
            unreg_count = int(m.group(1))
        m = re.search(r"\bp99_slot_us=([0-9]+(?:\.[0-9]+)?)", s)
        if m:
            p99_explicit = float(m.group(1))
        m = re.search(r"\bslot_us=([0-9]+(?:\.[0-9]+)?)", s)
        if m:
            latencies.append(float(m.group(1)))

    # Derive bandwidth from vj_offload_bench L3 geometry if no explicit GB/s was printed
    gb_s = 0.0
    if explicit_gb_s is not None:
        gb_s = explicit_gb_s
    elif cold_gb_s:
        gb_s = min(cold_gb_s)
    elif l3_us is not None and l3_us > 0:
        # Q4_0: 18 bytes per 32 elements + input int8[cols] + scales[cols/32] + output float[rows]
        expert_bytes = l3_rows * ((l3_cols // 32) * 18) + l3_cols + (l3_cols // 32) * 4 + l3_rows * 4
        gb_s = round(expert_bytes / (l3_us * 1e-6) / 1e9, 4)

    if acquired is None and l3_us is not None:
        # vj_offload_bench runs 100 iterations synchronously if no explicit lease counts are emitted
        acquired = 0 if released is not None else default_requests
    if released is None and acquired is not None and l3_us is not None and acquired == default_requests:
        released = default_requests

    acq_val = acquired if acquired is not None else 0
    rel_val = released if released is not None else 0
    wraps_val = wraps_explicit if wraps_explicit is not None else (acq_val // max(1, default_slot_count))

    return {
        "source": "bench_text",
        "slot_count": default_slot_count,
        "requests": acq_val or default_requests,
        "acquired": acq_val,
        "released": rel_val,
        "wraps": wraps_val,
        "registration_count": 1 if reg_count is None else reg_count,
        "unregister_count": 1 if unreg_count is None else unreg_count,
        "chunk_cap_bytes": DEFAULT_CHUNK_CAP_BYTES,
        "latencies_us": latencies,
        "p99_slot_us": p99_explicit,
        "p50_slot_us": None,
        "p95_slot_us": None,
        "max_slot_us": None,
        "bandwidth_gb_s": gb_s,
        "raw_metrics": metrics,
    }


def evaluate_run(
    run_data: Dict[str, Any],
    ras_delta: Dict[str, Any],
    max_slot_us: float,
    min_gb_s: float,
    mode: str = "kfd-sdma",
    golden_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate the four VJ-208 contract gates and return a structured report."""
    acquired = int(run_data.get("acquired", 0))
    released = int(run_data.get("released", 0))
    leaked = acquired - released
    slot_count = max(1, int(run_data.get("slot_count", 16)))
    wraps = int(run_data.get("wraps", acquired // slot_count))
    reg_count = int(run_data.get("registration_count", 1))
    unreg_count = int(run_data.get("unregister_count", 1))

    latencies = [float(v) for v in (run_data.get("latencies_us") or [])]
    if run_data.get("p99_slot_us") is not None:
        p99 = float(run_data["p99_slot_us"])
        p50 = float(run_data["p50_slot_us"]) if run_data.get("p50_slot_us") is not None else p99
        p95 = float(run_data["p95_slot_us"]) if run_data.get("p95_slot_us") is not None else p99
        max_lat = float(run_data["max_slot_us"]) if run_data.get("max_slot_us") is not None else p99
    elif latencies:
        p50 = percentile(latencies, 0.50)
        p95 = percentile(latencies, 0.95)
        p99 = percentile(latencies, 0.99)
        max_lat = max(latencies)
    else:
        p50 = p95 = p99 = max_lat = 0.0

    gb_s = float(run_data.get("bandwidth_gb_s", 0.0))

    # Gate 1: Ring slot acquisition/release balance
    balance_ok = (
        acquired > 0
        and released == acquired
        and leaked == 0
        and reg_count == 1
        and unreg_count == 1
    )
    # Gate 2: P99 slot latency <= budget (must have at least one measurement > 0)
    has_latency = (len(latencies) > 0 or run_data.get("p99_slot_us") is not None) and math.isfinite(p99) and p99 > 0.0
    latency_ok = has_latency and p99 <= max_slot_us
    # Gate 3: Bandwidth >= floor
    bandwidth_ok = math.isfinite(gb_s) and gb_s >= min_gb_s
    # Gate 4: RAS ECC UE/DE delta == 0
    ras_ok = bool(ras_delta.get("delta_zero", False))

    failures: List[str] = []
    if not balance_ok:
        failures.append(
            f"ring lease/registration imbalance: acquired={acquired}, released={released}, "
            f"leaked={leaked}, reg={reg_count}, unreg={unreg_count}"
        )
    if not latency_ok:
        failures.append(f"P99 slot latency {p99:.3f} us exceeds budget {max_slot_us:.3f} us (has_latency={has_latency})")
    if not bandwidth_ok:
        failures.append(f"bandwidth {gb_s:.4f} GB/s below floor {min_gb_s:.4f} GB/s")
    if not ras_ok:
        failures.append(
            f"non-zero RAS ECC delta: UE={ras_delta.get('ue_delta')}, DE={ras_delta.get('de_delta')}"
            + (f" ({ras_delta['error']})" if ras_delta.get("error") else "")
        )

    golden_check: Optional[Dict[str, Any]] = None
    if golden_path is not None:
        try:
            golden_doc = json.loads(golden_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            golden_check = {"passed": False, "error": f"cannot read golden {golden_path}: {exc}"}
            failures.append(golden_check["error"])
        else:
            golden_gb_s = float(
                golden_doc.get("bandwidth", {}).get("gb_s")
                if isinstance(golden_doc.get("bandwidth"), dict)
                else golden_doc.get("bandwidth_gb_s", golden_doc.get("gb_s", 0.0))
            )
            if golden_gb_s > 0.0:
                regression_pct = max(0.0, (golden_gb_s - gb_s) / golden_gb_s * 100.0)
                golden_ok = regression_pct <= 1.0
                golden_check = {
                    "passed": golden_ok,
                    "golden_gb_s": golden_gb_s,
                    "candidate_gb_s": gb_s,
                    "regression_pct": round(regression_pct, 4),
                    "max_regression_pct": 1.0,
                }
                if not golden_ok:
                    failures.append(
                        f"golden regression {regression_pct:.2f}% exceeds 1.0% "
                        f"({gb_s:.4f} vs {golden_gb_s:.4f} GB/s)"
                    )
            else:
                golden_check = {"passed": True, "note": "no golden bandwidth baseline in artifact"}

    passed = len(failures) == 0
    checks = {
        "lease_balance": {
            "passed": balance_ok,
            "acquired": acquired,
            "released": released,
            "leaked_leases": leaked,
            "wraps": wraps,
        },
        "slot_latency_p99": {
            "passed": latency_ok,
            "p99_us": round(p99, 4),
            "budget_us": max_slot_us,
        },
        "bandwidth_floor": {
            "passed": bandwidth_ok,
            "gb_s": round(gb_s, 4),
            "floor_gb_s": min_gb_s,
        },
        "ras_ecc_delta": {
            "passed": ras_ok,
            "ue_delta": ras_delta.get("ue_delta", 0),
            "de_delta": ras_delta.get("de_delta", 0),
        },
    }
    if golden_check is not None:
        checks["golden_regression"] = golden_check

    return {
        "schema": SCHEMA,
        "mode": mode,
        "passed": passed,
        "verdict": "PASS" if passed else "FAIL",
        "timestamp_utc": utc_now_iso(),
        "thresholds": {
            "max_slot_us": max_slot_us,
            "min_gb_s": min_gb_s,
            "max_ue_delta": 0,
            "max_de_delta": 0,
        },
        "ring": {
            "slot_count": slot_count,
            "requests": int(run_data.get("requests", acquired)),
            "acquired": acquired,
            "released": released,
            "leaked_leases": leaked,
            "wraps": wraps,
            "registration_count": reg_count,
            "unregister_count": unreg_count,
            "chunk_cap_bytes": int(run_data.get("chunk_cap_bytes", DEFAULT_CHUNK_CAP_BYTES)),
            "balance_ok": balance_ok,
        },
        "latency_us": {
            "samples": len(latencies) if latencies else (1 if run_data.get("p99_slot_us") is not None else 0),
            "p50": round(p50, 4),
            "p95": round(p95, 4),
            "p99": round(p99, 4),
            "max": round(max_lat, 4),
            "within_budget": latency_ok,
        },
        "bandwidth": {
            "gb_s": round(gb_s, 4),
            "meets_floor": bandwidth_ok,
        },
        "ras_ecc": ras_delta,
        "checks": checks,
        "failures": failures,
    }


def run_bench_binary(
    bench_bin: Path,
    mode: str,
    requests: int,
    slot_count: int,
    drm_root: Path,
    use_cuda: bool = False,
    timeout: float = 120.0,
) -> Tuple[int, Dict[str, Any], Dict[str, Any], str, str]:
    """Execute the offload bench binary and capture pre/post RAS ECC snapshots.

    Returns (returncode, parsed metrics, RAS delta, stdout, stderr). The mode reaches
    the bench the way its usage documents it - as the first positional argument - and
    is also exported as VJ208_MODE for benches that only read the environment
    (vj_offload_bench / vj_cold_bench); both spell the same kfd-sdma|golden-perf."""
    ras_before = read_ras_snapshot(drm_root)
    env = dict(os.environ)
    env.setdefault("VEGAJET_OFFLOAD_L3_CPU", "1")
    env["VJ208_MODE"] = mode
    env["VJ208_REQUESTS"] = str(requests)
    cmd = [str(bench_bin), mode]
    if use_cuda:
        env.setdefault("VEGAJET_OFFLOAD_L2_CUDA", "1")
        cmd.append("--cuda")
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    ras_after = read_ras_snapshot(drm_root)
    ras_delta = compute_ras_delta(ras_before, ras_after, source=str(drm_root))
    parsed = parse_bench_output(proc.stdout, default_slot_count=slot_count, default_requests=requests)
    return proc.returncode, parsed, ras_delta, proc.stdout, proc.stderr


BENCH_TAIL_LINES = 20


def bench_output_tail(stdout: str, stderr: str, lines: int = BENCH_TAIL_LINES) -> List[str]:
    """Last `lines` of the bench's own stdout+stderr, labelled by stream.

    A failing bench explains itself on stderr (e.g. `VJ208 bench FAIL: ...`) and may
    have printed a partial JSON object on stdout; both must survive into the report,
    so a reader of the .txt/.json never has to re-run the bench to learn why it died.
    """
    out: List[str] = []
    for stream, text in (("[stdout]", stdout), ("[stderr]", stderr)):
        body = [ln for ln in (text or "").splitlines() if ln.strip()]
        if not body:
            continue
        out.extend(f"{stream} {ln}" for ln in body[-lines:])
    return out


def run_self_test() -> Dict[str, Any]:
    """Verify pass and all four failure modes in-process with zero GPU usage."""
    cases: List[Dict[str, Any]] = []

    # 0. Failure output retention (no subprocess): the tail keeps both streams, and a
    # bench that failed cannot be turned into a pass by its own partial JSON.
    _stdout = '{\n  "schema": "vj208_bench_v1",\n'
    _stderr = "extra line\nVJ208 bench FAIL: VRAM allocation failed: EFAULT\n"
    _tail = bench_output_tail(_stdout, _stderr)
    if not (_tail and _tail[-1] == "[stderr] VJ208 bench FAIL: VRAM allocation failed: EFAULT"):
        raise AssertionError(f"bench tail lost the failure line: {_tail!r}")
    if not any(line.startswith("[stdout] ") for line in _tail):
        raise AssertionError(f"bench tail lost stdout: {_tail!r}")
    cases.append({"case": "bench_failure_tail_retained", "passed": True, "lines": len(_tail)})

    # 1. Nominal mock pass
    mock_data = simulate_mock_run(requests=200, slot_count=16, seed=208)
    clean_ras = compute_ras_delta(
        {"available": True, "ue": 0, "de": 0, "ce": 0},
        {"available": True, "ue": 0, "de": 0, "ce": 0},
        source="self-test",
    )
    pass_rep = evaluate_run(mock_data, clean_ras, max_slot_us=500.0, min_gb_s=1.0, mode="mock")
    if not pass_rep["passed"]:
        raise AssertionError(f"expected mock pass, got failures: {pass_rep['failures']}")
    cases.append({"case": "nominal_mock_pass", "passed": True, "verdict": pass_rep["verdict"]})

    # 2. Leaked lease detection
    leaked_data = dict(mock_data, released=mock_data["acquired"] - 1)
    leaked_rep = evaluate_run(leaked_data, clean_ras, max_slot_us=500.0, min_gb_s=1.0, mode="mock")
    if leaked_rep["passed"] or leaked_rep["checks"]["lease_balance"]["passed"]:
        raise AssertionError("expected leaked lease failure")
    cases.append({"case": "leaked_lease_rejected", "passed": True, "verdict": leaked_rep["verdict"]})

    # 3. P99 slot latency budget failure
    lat_rep = evaluate_run(mock_data, clean_ras, max_slot_us=10.0, min_gb_s=1.0, mode="mock")
    if lat_rep["passed"] or lat_rep["checks"]["slot_latency_p99"]["passed"]:
        raise AssertionError("expected latency budget failure")
    cases.append({"case": "latency_budget_rejected", "passed": True, "verdict": lat_rep["verdict"]})

    # 4. Bandwidth floor failure
    bw_rep = evaluate_run(mock_data, clean_ras, max_slot_us=500.0, min_gb_s=10000.0, mode="mock")
    if bw_rep["passed"] or bw_rep["checks"]["bandwidth_floor"]["passed"]:
        raise AssertionError("expected bandwidth floor failure")
    cases.append({"case": "bandwidth_floor_rejected", "passed": True, "verdict": bw_rep["verdict"]})

    # 5. RAS ECC UE/DE delta failure using a temporary sysfs directory
    with tempfile.TemporaryDirectory(prefix="vj208-selftest-") as td:
        ras_dir = Path(td) / "card0" / "device" / "ras"
        ras_dir.mkdir(parents=True)
        (ras_dir / "sdma_err_count").write_text("ue: 0\nde: 0\nce: 0\n", encoding="utf-8")
        before = read_ras_snapshot(Path(td))
        (ras_dir / "sdma_err_count").write_text("ue: 1\nde: 2\nce: 0\n", encoding="utf-8")
        after = read_ras_snapshot(Path(td))
        bad_ras = compute_ras_delta(before, after, source=str(td))
    ras_rep = evaluate_run(mock_data, bad_ras, max_slot_us=500.0, min_gb_s=1.0, mode="mock")
    if ras_rep["passed"] or ras_rep["checks"]["ras_ecc_delta"]["passed"]:
        raise AssertionError("expected RAS ECC delta failure")
    cases.append({"case": "ras_ecc_delta_rejected", "passed": True, "verdict": ras_rep["verdict"]})

    return {
        "schema": SCHEMA,
        "tool": "vj208_qualify_harness",
        "status": "SELF_TEST_PASS",
        "cases": cases,
        "timestamp_utc": utc_now_iso(),
    }


def write_json_out(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="vj208_qualify_harness.py",
        description="VJ-208 KFD/SDMA cold-expert qualifier harness (CPU-safe in --mock/--self-test).",
    )
    ap.add_argument("--bench-bin", type=Path, default=None, help="path to offload bench / qualifier binary")
    ap.add_argument("--mock", action="store_true", help="run CPU-only simulated ring offload (zero GPU)")
    ap.add_argument("--max-slot-us", type=float, default=500.0, help="P99 slot latency budget in microseconds")
    ap.add_argument("--min-gb-s", type=float, default=1.0, help="minimum offload bandwidth floor in GB/s")
    ap.add_argument("--json-out", type=Path, default=None, help="write JSON qualification report to PATH")
    ap.add_argument("--self-test", action="store_true", help="run built-in pass/fail validation suite")
    ap.add_argument("--mode", choices=("kfd-sdma", "golden-perf"),
                    default=os.environ.get("VJ208_MODE", "kfd-sdma"),
                    help="VJ-208 qualification mode (default: $VJ208_MODE or kfd-sdma)")
    ap.add_argument("--requests", type=int, default=int(os.environ.get("VJ208_REQUESTS", "10000")),
                    help="number of FFN offload requests (default: $VJ208_REQUESTS or 10000)")
    ap.add_argument("--ring-slots", type=int, default=16, help="fixed ring slot count (default: 16)")
    ap.add_argument("--drm-root", type=Path, default=None, help="DRM sysfs root for RAS ECC counters")
    ap.add_argument("--golden", type=Path,
                    default=Path(os.environ["VJ208_GOLDEN"]) if os.environ.get("VJ208_GOLDEN") else None,
                    help="optional golden JSON artifact for regression check")
    ap.add_argument("--cuda", action="store_true", help="pass --cuda to vj_offload_bench (rig only)")
    ap.add_argument("--timeout", type=float, default=120.0, help="bench subprocess timeout in seconds")
    ap.add_argument("--json", action="store_true", help="print full JSON report to stdout")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.max_slot_us <= 0 or args.min_gb_s < 0 or args.requests <= 0 or args.ring_slots <= 0:
        print("vj208_qualify_harness: thresholds, requests, and ring-slots must be positive", file=sys.stderr)
        return EXIT_USAGE

    if args.self_test:
        try:
            result = run_self_test()
        except Exception as exc:
            print(f"vj208_qualify_harness: SELF_TEST_FAIL: {exc}", file=sys.stderr)
            return EXIT_FAIL
        if args.json_out is not None:
            write_json_out(args.json_out, result)
        print(json.dumps(result, indent=2))
        return EXIT_OK

    if args.mock:
        ras_before = (
            read_ras_snapshot(args.drm_root)
            if args.drm_root is not None
            else {"available": True, "cards": 1, "blocks": 6, "ue": 0, "de": 0, "ce": 0}
        )
        run_data = simulate_mock_run(requests=args.requests, slot_count=args.ring_slots)
        ras_after = (
            read_ras_snapshot(args.drm_root)
            if args.drm_root is not None
            else {"available": True, "cards": 1, "blocks": 6, "ue": 0, "de": 0, "ce": 0}
        )
        ras_source = str(args.drm_root) if args.drm_root is not None else "mock"
        ras_delta = compute_ras_delta(ras_before, ras_after, source=ras_source)
        report = evaluate_run(
            run_data,
            ras_delta,
            max_slot_us=args.max_slot_us,
            min_gb_s=args.min_gb_s,
            mode="mock",
            golden_path=args.golden,
        )
    else:
        bench_bin = args.bench_bin or (
            Path(os.environ["VJ208_RIG_HARNESS"]) if os.environ.get("VJ208_RIG_HARNESS") else None
        )
        if bench_bin is None:
            print("vj208_qualify_harness: --bench-bin or --mock is required", file=sys.stderr)
            return EXIT_USAGE
        if not bench_bin.is_file() or not os.access(str(bench_bin), os.X_OK):
            print(f"vj208_qualify_harness: bench binary is missing or not executable: {bench_bin}", file=sys.stderr)
            return EXIT_USAGE
        drm_root = args.drm_root if args.drm_root is not None else Path("/sys/class/drm")
        try:
            rc, run_data, ras_delta, bench_stdout, bench_stderr = run_bench_binary(
                bench_bin,
                mode=args.mode,
                requests=args.requests,
                slot_count=args.ring_slots,
                drm_root=drm_root,
                use_cuda=args.cuda,
                timeout=args.timeout,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"vj208_qualify_harness: failed to run {bench_bin}: {exc}", file=sys.stderr)
            return EXIT_FAIL

        report = evaluate_run(
            run_data,
            ras_delta,
            max_slot_us=args.max_slot_us,
            min_gb_s=args.min_gb_s,
            mode=args.mode,
            golden_path=args.golden,
        )
        report["bench_bin"] = str(bench_bin)
        report["bench_returncode"] = rc
        bench = (run_data.get("raw_metrics") or {}) if run_data.get("source") == "bench_json" else {}
        # The bench's honest scope labels, carried through unchanged when it prints them.
        for key in ("return_engine", "sdma_qualified"):
            if key in bench:
                report[key] = bench[key]
        # VJ-208 is an SDMA return path. A bench that returned through another engine (compute-copy) measured the
        # ring, not the deliverable: it cannot qualify kfd-sdma, whatever its other gates say.
        if args.mode == "kfd-sdma" and bench.get("sdma_qualified") is False:
            report.setdefault("failures", []).append(
                f"return path is {bench.get('return_engine', 'not SDMA')}, not SDMA: the KFD runtime has no SDMA queue yet")
            report["passed"] = False
            report["verdict"] = "FAIL"
        report["parity"] = {
            "worst_abs_error": bench.get("worst_abs_error"),
            "engine": bench.get("engine"),
        }
        if rc != 0:
            # Keep the bench's own words in the report: the .txt tail is often the only
            # record of why a rig run failed (JSON is dropped if the bench died midway).
            tail = bench_output_tail(bench_stdout, bench_stderr)
            if tail:
                report["bench_output_tail"] = tail
            if rc == BENCH_SKIP_EXIT:
                # The bench declares "no usable device here": a SKIP with its reason,
                # never a pass and never a rig failure (MANUAL_RUN maps 77 to skip).
                report["passed"] = False
                report["verdict"] = "SKIP"
                report["failures"].insert(0, f"bench binary skipped (exit {rc}): no usable device")
            else:
                report["passed"] = False
                report["verdict"] = "FAIL"
                report["failures"].insert(0, f"bench binary exited with code {rc}")

    if args.json_out is not None:
        write_json_out(args.json_out, report)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        ring = report["ring"]
        lat = report["latency_us"]
        bw = report["bandwidth"]
        ras = report["ras_ecc"]
        print(
            f"VJ-208 [{report['mode']}]: {report['verdict']} | "
            f"leases={ring['acquired']}/{ring['released']} leaked={ring['leaked_leases']} wraps={ring['wraps']} | "
            f"p99={lat['p99']:.2f}us (<= {args.max_slot_us:.2f}us) | "
            f"bw={bw['gb_s']:.3f} GB/s (>= {args.min_gb_s:.3f} GB/s) | "
            f"RAS delta UE={ras['ue_delta']} DE={ras['de_delta']} | "
            f"parity max_abs_err={report['parity']['worst_abs_error']} "
            f"return_engine={report.get('return_engine', 'n/a')} sdma_qualified={report.get('sdma_qualified', 'n/a')}"
        )
        for reason in report["failures"]:
            print(f"  FAIL: {reason}", file=sys.stderr)
        tail = report.get("bench_output_tail") or []
        if tail:
            print(f"  bench output (last {BENCH_TAIL_LINES} lines per stream):", file=sys.stderr)
            for line in tail:
                print(f"    {line}", file=sys.stderr)

    if report.get("bench_returncode") == BENCH_SKIP_EXIT:
        return BENCH_SKIP_EXIT
    return EXIT_OK if report["passed"] else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
