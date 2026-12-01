#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Progressive Resumable A->D Full-Stack Ultra-Test Orchestrator for VegaJet.

Orchestrates verification across release stages A (v0.1.3) through D (v1.0-rc):
  - Stage A (v0.1.3): CPU fast gate, oracle freeze, privacy audit, J0 build/hsaco
    gate, J1 doctor & golden/perf, VJ-107 AQL soak.
  - Stage B (v0.2.0): VJ-200 planner, VJ-201 vjpack/upload, VJ-204/VJ-205 IR
    replay/families, VJ-208 cold offload, VJ-212 hsaco audit, VJ-213 qualify,
    VJ-216 Windows client (auto-skipped on Linux rig), VJ-217 package, VJ-220
    quickstart, VJ-221 API recipes.
  - Stage C (v0.3.0): VJ-302/VJ-303 spec hooks, VJ-304 sub4, VJ-305 weight-major
    MoE, VJ-306 hot promoter, VJ-309 Vulkan backend (auto-skips blocked:hw and
    blocked:win tickets via tools/state_ledger.py).
  - Stage D (v1.0-rc): VJ-400 streaming DDR loader, VJ-403 libvegajet-kfd C ABI
    (auto-skips VJ-401/VJ-402 if blocked:hw / single-node).

Capabilities:
  - Stage range filtering via --from-stage and --to-stage.
  - Atomic JSON checkpoint persistence after every passed step (--checkpoint)
    and exact resume from the failing step (--resume).
  - Concurrent execution of independent 1-card Fast Tier steps across
    --parallel-cards (e.g. 0,1,2) via ThreadPoolExecutor, while serializing
    Heavy Tier and multi-card steps.
  - CPU-only --dry-run, --mock-rig (with optional --fail-step), and --self-test.
  - Consolidated ultra_triage_report.json and ultra_triage_report.md with
    elapsed timings and actionable fix-lane hints.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import datetime as dt
import json
import os
from pathlib import Path
import queue
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import campaign_preflight  # noqa: E402
import load_once_harness  # noqa: E402
import rig_run  # noqa: E402
import state_ledger  # noqa: E402

CHECKPOINT_SCHEMA = "vegajet.ultra_e2e_checkpoint.v1"
REPORT_SCHEMA = "vegajet.ultra_e2e_report.v1"

STAGE_ORDER: Tuple[str, ...] = ("A", "B", "C", "D")
STAGE_RELEASES: Dict[str, str] = {
    "A": "v0.1.3",
    "B": "v0.2.0",
    "C": "v0.3.0",
    "D": "v1.0-rc",
}


@dataclass(frozen=True)
class StepSpec:
    """Definition of a single verification step within a release stage."""

    id: str
    stage: str
    ticket: str
    tickets: Tuple[str, ...]
    tier: str  # "fast" | "heavy"
    cards_needed: int  # 0 (CPU-only), 1 (single card), 2+ (multi-card)
    description: str
    cmd: Tuple[str, ...]
    fix_lane: str
    fix_hint: str
    depends_on: Tuple[str, ...] = ()
    cpu_only: bool = False
    timeout_sec: int = 1800
    tp: int = 1
    labels: Tuple[str, ...] = field(default_factory=tuple)


def _build_stage_steps() -> Tuple[StepSpec, ...]:
    """Return the canonical ordered A->D full-stack verification step catalog."""
    bdir = "build/gpu-gfx906"
    return (
        # ---------------- Stage A (v0.1.3) ----------------
        StepSpec(
            id="A-cpu-fast-gate",
            stage="A",
            ticket="VJ-104",
            tickets=("VJ-104",),
            tier="fast",
            cards_needed=0,
            cpu_only=True,
            description="CPU fast gate (incremental CPU build + ctest subset)",
            cmd=("bash", "tools/vj_fast_gate.sh"),
            fix_lane="lane/core/status-cpu-gaps",
            fix_hint="Run `bash tools/vj_fast_gate.sh` locally and inspect failing CPU unit/ctest targets.",
        ),
        StepSpec(
            id="A-oracle-freeze",
            stage="A",
            ticket="VJ-110",
            tickets=("VJ-110",),
            tier="fast",
            cards_needed=0,
            cpu_only=True,
            description="Verify frozen legacy oracle checksum (tools/oracle_freeze.sha256)",
            cmd=("python3", "tools/check_oracle_freeze.py"),
            fix_lane="lane/oracle/oracle-staging",
            fix_hint="Check `git diff models/ornith/ornith_gpu.cpp` and restore frozen oracle or obtain owner freeze sign-off.",
        ),
        StepSpec(
            id="A-privacy-audit",
            stage="A",
            ticket="VJ-102",
            tickets=("VJ-102",),
            tier="fast",
            cards_needed=0,
            cpu_only=True,
            description="Release privacy / leak audit across working tree and branch commits",
            cmd=("bash", "tools/privacy_audit.sh"),
            fix_lane="lane/infra/ultra-e2e",
            fix_hint="Run `bash tools/privacy_audit.sh` and remove flagged private paths, BDFs, or forbidden headers.",
        ),
        StepSpec(
            id="A-J0-build-hsaco",
            stage="A",
            ticket="VJ-105",
            tickets=("VJ-105",),
            tier="fast",
            cards_needed=0,
            cpu_only=True,
            depends_on=("A-oracle-freeze", "A-privacy-audit"),
            description="J0 GPU configure/build (gfx906) and HSACO 0 B spill/scratch gate",
            cmd=(
                "bash",
                "-c",
                "cmake --preset gpu-gfx906 && cmake --build --preset gpu-gfx906",
            ),
            fix_lane="lane/kernels/vj212-readfirstlane",
            fix_hint="Inspect J0 configure/build logs and verify HSACO register spill/scratch is 0 B.",
        ),
        StepSpec(
            id="A-J1-doctor-golden",
            stage="A",
            ticket="VJ-105",
            tickets=("VJ-105",),
            tier="heavy",
            cards_needed=2,
            tp=2,
            cpu_only=False,
            depends_on=("A-J0-build-hsaco",),
            timeout_sec=3600,
            description="J1 doctor, hw_profile, perf, parity tokens, and golden capture",
            cmd=(
                "python3",
                "tools/golden_capture.py",
                "--vegajet",
                f"{bdir}/vegajet",
                "--tp",
                "2",
                "--priority",
                "0",
            ),
            fix_lane="lane/oracle/oracle-staging",
            fix_hint="Verify even-split card mask (e.g. 0,2) and run `vegajet doctor` + `tools/golden_capture.py`.",
        ),
        StepSpec(
            id="A-VJ-107-aql-soak",
            stage="A",
            ticket="VJ-107",
            tickets=("VJ-107",),
            tier="fast",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            depends_on=("A-J0-build-hsaco",),
            timeout_sec=1800,
            description="VJ-107 10,000-dispatch AQL publication/completion ring soak",
            cmd=(f"{bdir}/vj107_aql_soak", f"{bdir}/hsaco/vj_kfd_base.hsaco"),
            fix_lane="lane/phase-c/gpu-kernels",
            fix_hint="Inspect AQL ring flush/signal completion and RAS ECC counters in ops/rig_jobs/VJ-107.sh.",
        ),
        # ---------------- Stage B (v0.2.0) ----------------
        StepSpec(
            id="B-VJ-200-planner",
            stage="B",
            ticket="VJ-200",
            tickets=("VJ-200",),
            tier="fast",
            cards_needed=0,
            cpu_only=True,
            description="VJ-200 heterogeneous VRAM/latency planner and fixture suite",
            cmd=("ctest", "--test-dir", "build-cpu", "-R", "planner", "--output-on-failure"),
            fix_lane="lane/core/status-cpu-gaps",
            fix_hint="Run planner tests (`ctest -R planner`) and check planner/catalog.cpp vs planner/planner.cpp.",
        ),
        StepSpec(
            id="B-VJ-201-vjpack-upload",
            stage="B",
            ticket="VJ-201",
            tickets=("VJ-201",),
            tier="heavy",
            cards_needed=2,
            tp=2,
            cpu_only=False,
            depends_on=("B-VJ-200-planner",),
            timeout_sec=3600,
            description="VJ-201 AutoPack vjpack prediction, CPU materialization verify, and upload path",
            cmd=("bash", "ops/rig_jobs/VJ-201.sh"),
            fix_lane="lane/runtime/vj201-gpu-upload",
            fix_hint="Check vj_pack_verify output and GPU plane upload/serving adapter in ops/rig_jobs/VJ-201.sh.",
        ),
        StepSpec(
            id="B-VJ-204-205-ir-replay",
            stage="B",
            ticket="VJ-204",
            tickets=("VJ-204", "VJ-205"),
            tier="heavy",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            timeout_sec=3600,
            description="VJ-204/VJ-205 schema-2 IR GPU bind, layer replay, and model family parity",
            cmd=(f"{bdir}/test_ir_gpu_bind", f"{bdir}/hsaco/vj_universal_vm.hsaco", f"{bdir}/hsaco/vj_kfd_base.hsaco"),
            fix_lane="lane/phase-b/final-polish",
            fix_hint="Run `test_ir_gpu_bind`, `vj_ir_replay`, and `VJ-205` RoPE/adapter checks.",
        ),
        StepSpec(
            id="B-VJ-208-cold-offload",
            stage="B",
            ticket="VJ-208",
            tickets=("VJ-208",),
            tier="heavy",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            timeout_sec=1800,
            description="VJ-208 cold-expert ring offload and host/DMA bandwidth benchmark",
            cmd=("bash", "ops/rig_jobs/VJ-208.sh"),
            fix_lane="lane/infra/structural-speedups",
            fix_hint="Run `test_cpu_ring_backend`, `test_cold_unpack`, and `vj_cold_bench` to isolate offload regressions.",
        ),
        StepSpec(
            id="B-VJ-212-hsaco-audit",
            stage="B",
            ticket="VJ-212",
            tickets=("VJ-212",),
            tier="fast",
            cards_needed=0,
            cpu_only=True,
            description="VJ-212 offline HSACO ISA/metadata zero-spill audit",
            cmd=("python3", "tools/hsaco_audit.py", f"{bdir}/hsaco/vj_kfd_base.hsaco"),
            fix_lane="lane/kernels/vj212-readfirstlane",
            fix_hint="Check LLVM_OBJDUMP/LLVM_READOBJ paths and audit HSACO private/scratch segment sizes.",
        ),
        StepSpec(
            id="B-VJ-213-qualify",
            stage="B",
            ticket="VJ-213",
            tickets=("VJ-213",),
            tier="fast",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            timeout_sec=5400,
            description="VJ-213 single-card community qualification (parity + soak + RAS ECC)",
            cmd=("bash", "ops/rig_jobs/VJ-213.sh"),
            fix_lane="lane/phase-b/final-polish",
            fix_hint="Inspect qualify.json and run `python3 tools/qualify_aggregate.py` for failing GPU substeps.",
        ),
        StepSpec(
            id="B-VJ-216-win-client",
            stage="B",
            ticket="VJ-216",
            tickets=("VJ-216",),
            tier="fast",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            description="VJ-216 Windows client verification against real node",
            cmd=("echo", "VJ-216 Windows client requires Windows host"),
            fix_lane="lane/phase-b/final-polish",
            fix_hint="Run Windows build artifact against LAN node and record exe SHA-256.",
        ),
        StepSpec(
            id="B-VJ-217-package",
            stage="B",
            ticket="VJ-217",
            tickets=("VJ-217",),
            tier="fast",
            cards_needed=0,
            cpu_only=True,
            description="VJ-217 HSACO manifest SHA256SUMS + CPack TGZ/DEB package verification",
            cmd=("python3", "tools/hsaco_manifest.py", "--root", f"{bdir}/hsaco", "--verify"),
            fix_lane="lane/phase-b/final-polish",
            fix_hint="Verify `tools/hsaco_manifest.py` and `ctest -R test_packaging_` outputs.",
        ),
        StepSpec(
            id="B-VJ-220-quickstart",
            stage="B",
            ticket="VJ-220",
            tickets=("VJ-220",),
            tier="heavy",
            cards_needed=2,
            tp=2,
            cpu_only=False,
            timeout_sec=3600,
            description="VJ-220 quickstart doctor, TP=2 bench, and TTFT verification",
            cmd=("bash", "ops/rig_jobs/VJ-220.sh"),
            fix_lane="lane/phase-b/final-polish",
            fix_hint="Verify `vegajet doctor` and `vegajet bench --tp 2 --report` on even-split cards.",
        ),
        StepSpec(
            id="B-VJ-221-api-recipes",
            stage="B",
            ticket="VJ-221",
            tickets=("VJ-221",),
            tier="fast",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            timeout_sec=1800,
            description="VJ-221 OpenAI/Anthropic API recipe smoke and load-once amortization",
            cmd=("bash", "ops/rig_jobs/VJ-221.sh"),
            fix_lane="lane/runtime/wire-features",
            fix_hint="Run `python3 tools/load_once_harness.py --self-test` and inspect `/health` + `/v1/chat/completions`.",
        ),
        # ---------------- Stage C (v0.3.0) ----------------
        StepSpec(
            id="C-VJ-301-xgmi",
            stage="C",
            ticket="VJ-301",
            tickets=("VJ-301",),
            tier="heavy",
            cards_needed=2,
            tp=2,
            cpu_only=False,
            description="VJ-301 XGMI peer map/copy verification (requires XGMI bridge hardware)",
            cmd=("bash", "ops/rig_jobs/VJ-301.sh"),
            fix_lane="lane/phase-c/gpu-kernels",
            fix_hint="Requires physical XGMI bridge hardware; auto-skipped on PCIe-only rig.",
        ),
        StepSpec(
            id="C-VJ-302-303-spec-hooks",
            stage="C",
            ticket="VJ-302",
            tickets=("VJ-302", "VJ-303"),
            tier="fast",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            timeout_sec=1800,
            description="VJ-302/VJ-303 SuffixDecoding & SlimSpec speculative draft/verify hooks",
            cmd=("bash", "ops/rig_jobs/VJ-302.sh"),
            fix_lane="lane/runtime/wire-features",
            fix_hint="Verify `--spec suffix` and `--spec slimspec` lossless parity tests (`VJ-302.sh` / `VJ-303.sh`).",
        ),
        StepSpec(
            id="C-VJ-304-sub4",
            stage="C",
            ticket="VJ-304",
            tickets=("VJ-304",),
            tier="fast",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            timeout_sec=1800,
            description="VJ-304 sub-4-bit quantization quality & HSACO dot8 checks",
            cmd=("ctest", "--test-dir", "build-cpu", "-R", "sub4", "--output-on-failure"),
            fix_lane="lane/phase-c/gpu-kernels",
            fix_hint="Run `vj_sub4_quality`, `test_sub4_pack`, and check `vj_sub4_dot8.hsaco`.",
        ),
        StepSpec(
            id="C-VJ-305-monomoe",
            stage="C",
            ticket="VJ-305",
            tickets=("VJ-305",),
            tier="fast",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            timeout_sec=3600,
            description="VJ-305 weight-major MonoMoE host plan and persistent kernel A/B",
            cmd=("bash", "ops/rig_jobs/VJ-305.sh"),
            fix_lane="lane/phase-c/gpu-kernels",
            fix_hint="Check MonoMoE host plan CPU tests and persistent megakernel A/B in `ops/rig_jobs/VJ-305.sh`.",
        ),
        StepSpec(
            id="C-VJ-306-hot-promoter",
            stage="C",
            ticket="VJ-306",
            tickets=("VJ-306",),
            tier="fast",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            timeout_sec=1800,
            description="VJ-306 AutoCut hot-expert promoter trace & ledger verification",
            cmd=("bash", "ops/rig_jobs/VJ-306.sh"),
            fix_lane="lane/infra/structural-speedups",
            fix_hint="Run `ctest -R promoter` and inspect `tools/vj_promoter_trace.cpp` / `ops/rig_jobs/VJ-306.sh`.",
        ),
        StepSpec(
            id="C-VJ-307-mi100",
            stage="C",
            ticket="VJ-307",
            tickets=("VJ-307",),
            tier="fast",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            description="VJ-307 MI100 (gfx908) MFMA prefill qualification",
            cmd=("bash", "ops/rig_jobs/VJ-307.sh"),
            fix_lane="lane/phase-c/gpu-kernels",
            fix_hint="Requires physical MI100 (gfx908) hardware; auto-skipped on gfx906 rig.",
        ),
        StepSpec(
            id="C-VJ-309-vulkan",
            stage="C",
            ticket="VJ-309",
            tickets=("VJ-309",),
            tier="fast",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            timeout_sec=1800,
            description="VJ-309 Vulkan backend kernel oracles and dense decoder parity",
            cmd=("bash", "ops/rig_jobs/VJ-309.sh"),
            fix_lane="lane/phase-c/gpu-kernels",
            fix_hint="Check `test_vk_ops` / `test_vk_dense` against lavapipe/RADV and `VJ_VK_DEVICE` selection.",
        ),
        StepSpec(
            id="C-VJ-310-win-radeon7",
            stage="C",
            ticket="VJ-310",
            tickets=("VJ-310",),
            tier="fast",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            description="VJ-310 Windows Radeon VII verification",
            cmd=("bash", "ops/rig_jobs/VJ-310.sh"),
            fix_lane="lane/phase-c/gpu-kernels",
            fix_hint="Requires Radeon VII on Windows host; auto-skipped on Linux gfx906 rig.",
        ),
        StepSpec(
            id="C-VJ-311-2box-pp",
            stage="C",
            ticket="VJ-311",
            tickets=("VJ-311",),
            tier="heavy",
            cards_needed=2,
            tp=2,
            cpu_only=False,
            description="VJ-311 2-box 10GbE pipeline-parallel IR stage verification",
            cmd=("ctest", "--test-dir", "build-cpu", "-R", "test_pp_stage", "--output-on-failure"),
            fix_lane="lane/infra/structural-speedups",
            fix_hint="Requires 2-box 10GbE rig for hardware run; CPU loopback verified via `test_pp_stage`.",
        ),
        StepSpec(
            id="C-VJ-312-gfx900",
            stage="C",
            ticket="VJ-312",
            tickets=("VJ-312",),
            tier="fast",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            description="VJ-312 gfx900 (MI25) fallback kernel verification",
            cmd=("bash", "ops/rig_jobs/VJ-312.sh"),
            fix_lane="lane/phase-c/gpu-kernels",
            fix_hint="Requires physical gfx900 hardware; auto-skipped on gfx906 rig.",
        ),
        # ---------------- Stage D (v1.0-rc) ----------------
        StepSpec(
            id="D-VJ-400-streaming-ddr",
            stage="D",
            ticket="VJ-400",
            tickets=("VJ-400",),
            tier="heavy",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            timeout_sec=1800,
            description="VJ-400 streaming DDR loader, capacity planner, and upload-lease tests",
            cmd=("bash", "ops/rig_jobs/VJ-400.sh", f"{bdir}/vj_loader_bench"),
            fix_lane="lane/runtime/vj201-gpu-upload",
            fix_hint="Run `test_vj400_loader`, `test_vj400_upload`, `test_vj400_ddr`, and `vj_loader_bench`.",
        ),
        StepSpec(
            id="D-VJ-401-roce-ar",
            stage="D",
            ticket="VJ-401",
            tickets=("VJ-401",),
            tier="heavy",
            cards_needed=2,
            tp=2,
            cpu_only=False,
            description="VJ-401 2-host RoCEv2 4 KiB allreduce (< 6 us) qualification",
            cmd=("bash", "ops/rig_jobs/VJ-401.sh"),
            fix_lane="lane/infra/structural-speedups",
            fix_hint="Requires 2-host RoCEv2 NICs; auto-skipped on single-node rig (`test_transport_roce` covers CPU).",
        ),
        StepSpec(
            id="D-VJ-402-disagg-kv",
            stage="D",
            ticket="VJ-402",
            tickets=("VJ-402",),
            tier="heavy",
            cards_needed=2,
            tp=2,
            cpu_only=False,
            description="VJ-402 2-node disaggregated prefill/decode KV handoff",
            cmd=("bash", "ops/rig_jobs/VJ-402.sh"),
            fix_lane="lane/runtime/wire-features",
            fix_hint="Requires 2-node rig; auto-skipped on single-node rig (`test_kv_ship` covers CPU).",
        ),
        StepSpec(
            id="D-VJ-403-kfd-cabi",
            stage="D",
            ticket="VJ-403",
            tickets=("VJ-403",),
            tier="fast",
            cards_needed=1,
            tp=1,
            cpu_only=False,
            timeout_sec=900,
            description="VJ-403 libvegajet-kfd C ABI symbol gate + standalone device consumer",
            cmd=("bash", "ops/rig_jobs/VJ-403.sh"),
            fix_lane="lane/infra/gpuq-card-subset",
            fix_hint="Run `bash tools/abi_check.sh` and `ctest -R test_kfd_abi_` to verify C ABI symbols.",
        ),
    )


STAGE_STEPS: Tuple[StepSpec, ...] = _build_stage_steps()
STEP_BY_ID: Dict[str, StepSpec] = {s.id: s for s in STAGE_STEPS}


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_fail_steps(raw_values: Optional[Sequence[str]]) -> Set[str]:
    result: Set[str] = set()
    for item in raw_values or ():
        for tok in str(item).replace(",", " ").split():
            cleaned = tok.strip()
            if cleaned:
                result.add(cleaned)
    return result


def select_stages(from_stage: str, to_stage: str) -> List[str]:
    f_norm = from_stage.strip().upper()
    t_norm = to_stage.strip().upper()
    if f_norm not in STAGE_ORDER:
        raise ValueError(f"invalid --from-stage: {from_stage!r} (expected one of {', '.join(STAGE_ORDER)})")
    if t_norm not in STAGE_ORDER:
        raise ValueError(f"invalid --to-stage: {to_stage!r} (expected one of {', '.join(STAGE_ORDER)})")
    f_idx = STAGE_ORDER.index(f_norm)
    t_idx = STAGE_ORDER.index(t_norm)
    if f_idx > t_idx:
        raise ValueError(f"--from-stage ({f_norm}) cannot come after --to-stage ({t_norm})")
    return list(STAGE_ORDER[f_idx : t_idx + 1])


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    """Atomically persist JSON using temp-file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def load_checkpoint(path: Optional[Path]) -> Dict[str, Any]:
    """Load an existing checkpoint or initialize an empty checkpoint structure."""
    if path is not None and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"invalid checkpoint format in {path}")
        data.setdefault("schema", CHECKPOINT_SCHEMA)
        data.setdefault("passed_steps", [])
        data.setdefault("failed_steps", [])
        data.setdefault("step_records", {})
        return data
    return {
        "schema": CHECKPOINT_SCHEMA,
        "created_utc": utc_now_iso(),
        "updated_utc": utc_now_iso(),
        "git_sha": rig_run.get_git_sha(REPO_ROOT),
        "passed_steps": [],
        "failed_steps": [],
        "last_failed_step": None,
        "step_records": {},
    }


def _check_step_ledger(
    step: StepSpec,
    ledger: Dict[str, Any],
    *,
    exclude_unwired: bool,
) -> Optional[Tuple[str, str]]:
    """Return (matched_tags_csv, reason) if step is excluded by state_ledger, else None."""
    _, excluded = state_ledger.filter_runnable(
        list(step.tickets), ledger, exclude_unwired=exclude_unwired
    )
    if not excluded:
        return None
    ledger_tickets = ledger.get("tickets", {})
    reasons: List[str] = []
    tags_seen: List[str] = []
    for ticket_id, matched_tags in excluded.items():
        tags_seen.extend(matched_tags)
        entry = ledger_tickets.get(ticket_id, {})
        reason = entry.get("reason", "") if isinstance(entry, dict) else ""
        tag_str = ",".join(matched_tags)
        reasons.append(f"{ticket_id} [{tag_str}]: {reason}" if reason else f"{ticket_id} [{tag_str}]")
    unique_tags = ",".join(sorted(set(tags_seen)))
    return unique_tags, "; ".join(reasons)


def _choose_multi_cards(available_cards: List[int], cards_needed: int) -> List[int]:
    """Select cards for multi-card Heavy Tier steps (preferring even-split 0,2 for TP=2)."""
    if cards_needed <= 0:
        return []
    if cards_needed == 2 and 0 in available_cards and 2 in available_cards:
        return [0, 2]
    if len(available_cards) >= cards_needed:
        return list(available_cards[:cards_needed])
    return list(available_cards)


def _format_resume_cmd(
    from_stage: str,
    to_stage: str,
    checkpoint_path: Optional[Path],
    parallel_cards: Sequence[int],
    out_dir: Path,
    mock_rig: bool,
) -> str:
    parts = [
        "python3",
        "tools/ultra_e2e_a_to_d.py",
        "--from-stage",
        from_stage,
        "--to-stage",
        to_stage,
        "--parallel-cards",
        ",".join(str(c) for c in parallel_cards),
        "--out-dir",
        str(out_dir),
    ]
    if checkpoint_path is not None:
        parts.extend(["--checkpoint", str(checkpoint_path)])
    parts.append("--resume")
    if mock_rig:
        parts.append("--mock-rig")
    return " ".join(shlex.quote(p) for p in parts)


def _run_preflight_summary(
    steps: Sequence[StepSpec],
    ledger: Dict[str, Any],
    *,
    exclude_unwired: bool,
    relaxed: bool = True,
) -> Dict[str, Any]:
    """Run campaign_preflight.validate_campaign on runnable steps."""
    pf_steps: List[Dict[str, Any]] = []
    for step in steps:
        if _check_step_ledger(step, ledger, exclude_unwired=exclude_unwired) is not None:
            continue
        cmd_str = " ".join(shlex.quote(tok) for tok in step.cmd)
        pf_steps.append({"id": step.id, "cmd": cmd_str})
    if not pf_steps:
        return {"ok": True, "step_count": 0, "error_count": 0, "warning_count": 0, "findings": []}
    return campaign_preflight.validate_campaign(
        pf_steps,
        repo_root=REPO_ROOT,
        relaxed=relaxed,
    )


def _execute_step(
    step: StepSpec,
    *,
    mode: str,
    assigned_cards: List[int],
    out_dir: Path,
    checkpoint_path: Optional[Path],
    from_stage: str,
    to_stage: str,
    parallel_cards: Sequence[int],
    fail_targets: Set[str],
    mock_step_delay_s: float,
    hw_profile: Optional[Path],
) -> Dict[str, Any]:
    """Execute or simulate a single step and return its structured triage record."""
    started_utc = utc_now_iso()
    t0 = time.monotonic()
    thread_name = threading.current_thread().name
    step_out_dir = out_dir / "steps" / step.id
    step_out_dir.mkdir(parents=True, exist_ok=True)
    resume_cmd = _format_resume_cmd(
        from_stage, to_stage, checkpoint_path, parallel_cards, out_dir, mock_rig=(mode == "mock-rig")
    )

    injected_fail = step.id in fail_targets or step.ticket in fail_targets
    exit_code = 0
    error_msg: Optional[str] = None
    extra_meta: Dict[str, Any] = {}

    if mode == "mock-rig":
        if mock_step_delay_s > 0.0:
            time.sleep(mock_step_delay_s)
        if step.id == "B-VJ-221-api-recipes" and not injected_fail:
            # Exercise the CPU-only load_once_harness HTTP mock pipeline in-process.
            mock_rep = load_once_harness.run_campaign(
                load_once_harness.builtin_self_test_cases()[:1],
                backend="mock",
            )
            extra_meta["load_once_ok"] = bool(mock_rep["summary"]["ok"])
            if not extra_meta["load_once_ok"]:
                exit_code = 1
                error_msg = "mock load_once_harness campaign check failed"
        if injected_fail:
            exit_code = 1
            error_msg = f"injected failure for {step.id} (--fail-step)"

        mock_meta = {
            "step_id": step.id,
            "ticket": step.ticket,
            "mode": "mock-rig",
            "assigned_cards": assigned_cards,
            "tp": step.tp,
            "exit_code": exit_code,
            "timestamp_utc": utc_now_iso(),
            **extra_meta,
        }
        (step_out_dir / "run_meta.json").write_text(
            json.dumps(mock_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    else:
        # Live execution path: CPU steps run directly; GPU steps route through rig_run.py.
        if injected_fail:
            exit_code = 1
            error_msg = f"injected failure for {step.id} (--fail-step)"
        elif step.cpu_only:
            proc = subprocess.run(
                list(step.cmd),
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=step.timeout_sec,
                check=False,
            )
            exit_code = proc.returncode
            (step_out_dir / "output.log").write_text(proc.stdout or "", encoding="utf-8")
            if exit_code != 0:
                error_msg = f"command exited with code {exit_code}"
        else:
            rig_argv: List[str] = [
                "--cards",
                ",".join(str(c) for c in assigned_cards),
                "--tp",
                str(step.tp),
                "--max-sec",
                str(step.timeout_sec),
                "--out-dir",
                str(step_out_dir),
            ]
            if hw_profile is not None:
                rig_argv.extend(["--hw-profile", str(hw_profile)])
            rig_argv.append("--")
            rig_argv.extend(step.cmd)
            try:
                exit_code, rig_meta = rig_run.execute_run(rig_argv)
                extra_meta["rig_run"] = rig_meta
            except ValueError as exc:
                exit_code = 2
                error_msg = str(exc)
            if exit_code != 0 and error_msg is None:
                error_msg = f"rig_run exited with code {exit_code}"

    elapsed_s = round(time.monotonic() - t0, 4)
    finished_utc = utc_now_iso()
    status = "passed" if exit_code == 0 else "failed"

    return {
        "id": step.id,
        "stage": step.stage,
        "release_tag": STAGE_RELEASES[step.stage],
        "ticket": step.ticket,
        "tickets": list(step.tickets),
        "tier": step.tier,
        "cards_needed": step.cards_needed,
        "assigned_cards": list(assigned_cards),
        "thread_name": thread_name,
        "status": status,
        "skip_kind": None,
        "skip_reason": None,
        "exit_code": exit_code,
        "elapsed_s": elapsed_s,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "fix_lane": step.fix_lane,
        "fix_hint": step.fix_hint,
        "resume_cmd": resume_cmd,
        "error": error_msg,
        **extra_meta,
    }


def _make_skip_record(
    step: StepSpec,
    *,
    skip_kind: str,
    skip_reason: str,
    resume_cmd: str,
) -> Dict[str, Any]:
    now = utc_now_iso()
    return {
        "id": step.id,
        "stage": step.stage,
        "release_tag": STAGE_RELEASES[step.stage],
        "ticket": step.ticket,
        "tickets": list(step.tickets),
        "tier": step.tier,
        "cards_needed": step.cards_needed,
        "assigned_cards": [],
        "thread_name": "main",
        "status": "skipped",
        "skip_kind": skip_kind,
        "skip_reason": skip_reason,
        "exit_code": 0,
        "elapsed_s": 0.0,
        "started_utc": now,
        "finished_utc": now,
        "fix_lane": step.fix_lane,
        "fix_hint": step.fix_hint,
        "resume_cmd": resume_cmd,
        "error": None,
    }


def _partition_stage_waves(stage_steps: Sequence[StepSpec]) -> List[Tuple[str, List[StepSpec]]]:
    """Partition runnable steps in a stage into ordered execution waves.

    Consecutive independent Fast Tier steps (cards_needed <= 1) whose
    dependencies are all in earlier waves are grouped into a "parallel" wave.
    Heavy Tier or multi-card steps run in "serial" waves.
    """
    waves: List[Tuple[str, List[StepSpec]]] = []
    current_parallel: List[StepSpec] = []
    current_parallel_ids: Set[str] = set()

    def flush_parallel() -> None:
        nonlocal current_parallel, current_parallel_ids
        if current_parallel:
            waves.append(("parallel", current_parallel))
            current_parallel = []
            current_parallel_ids = set()

    for step in stage_steps:
        is_serial = step.tier == "heavy" or step.cards_needed > 1
        if is_serial:
            flush_parallel()
            waves.append(("serial", [step]))
            continue
        # If this fast step depends on another step queued in the same parallel batch,
        # flush the batch first so the dependency completes before this step starts.
        if any(dep in current_parallel_ids for dep in step.depends_on):
            flush_parallel()
        current_parallel.append(step)
        current_parallel_ids.add(step.id)

    flush_parallel()
    return waves


def render_triage_markdown(report: Dict[str, Any]) -> str:
    """Render a concise, actionable Markdown triage report."""
    summary = report["summary"]
    status_label = "DRY-RUN" if report["mode"] == "dry-run" else ("PASS" if summary["ok"] else "FAIL")
    lines = [
        f"# VegaJet Ultra E2E Orchestrator Report ({status_label})",
        "",
        f"- **Mode:** `{report['mode']}`",
        f"- **Stages:** `{report['from_stage']}` -> `{report['to_stage']}`",
        f"- **Parallel Cards:** `{','.join(str(c) for c in report['parallel_cards'])}`",
        f"- **Resumed:** `{report['resumed']}`",
        f"- **Checkpoint:** `{report['checkpoint_path'] or 'none'}`",
        f"- **Git SHA:** `{report['git_sha']}`",
        f"- **Total Elapsed:** `{summary['total_elapsed_s']:.4f}s`",
        f"- **Counts:** total={summary['total_steps']}, passed={summary['passed_count']}, "
        f"skipped={summary['skipped_count']} (hw/win={summary['blocked_hw_win_skipped_count']}, "
        f"checkpoint={summary['checkpoint_skipped_count']}), failed={summary['failed_count']}, "
        f"dry_run={summary['dry_run_count']}",
        "",
        "## Stage Summary",
        "",
        "| Stage | Release | Total | Passed | Skipped | Failed | Dry-Run | Elapsed (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for st in STAGE_ORDER:
        if st not in summary["stages"]:
            continue
        s = summary["stages"][st]
        lines.append(
            f"| {st} | {s['release_tag']} | {s['total']} | {s['passed']} | "
            f"{s['skipped']} | {s['failed']} | {s['dry_run']} | {s['elapsed_s']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Step Results",
            "",
            "| Step ID | Stage | Ticket | Tier | Cards | Status | Elapsed (s) | Detail |",
            "| --- | --- | --- | --- | --- | --- | ---: | --- |",
        ]
    )
    for step in report["steps"]:
        cards_str = ",".join(str(c) for c in step["assigned_cards"]) if step["assigned_cards"] else "-"
        detail = step["error"] or step["skip_reason"] or ""
        detail = detail.replace("|", "\\|")
        lines.append(
            f"| `{step['id']}` | {step['stage']} | `{step['ticket']}` | {step['tier']} | "
            f"{cards_str} | **{step['status']}** | {step['elapsed_s']:.4f} | {detail} |"
        )

    failures = report.get("failures", [])
    if failures:
        lines.extend(["", "## Failure Triage & Fix-Lane Hints", ""])
        for f in failures:
            lines.extend(
                [
                    f"### `{f['step_id']}` (Stage {f['stage']}, `{f['ticket']}`)",
                    f"- **Error:** {f['error']}",
                    f"- **Fix Lane:** `{f['fix_lane']}`",
                    f"- **Hint:** {f['fix_hint']}",
                    f"- **Resume Command:** `{f['resume_cmd']}`",
                    "",
                ]
            )
    else:
        lines.extend(["", "## Failure Triage & Fix-Lane Hints", "", "- None (no failed steps).", ""])

    return "\n".join(lines) + "\n"


def run_orchestrator(
    *,
    from_stage: str = "A",
    to_stage: str = "D",
    checkpoint_path: Optional[Path] = None,
    resume: bool = False,
    parallel_cards: Optional[Sequence[int]] = None,
    dry_run: bool = False,
    mock_rig: bool = False,
    fail_steps: Optional[Sequence[str]] = None,
    continue_on_error: bool = False,
    out_dir: Optional[Path] = None,
    ledger_path: Optional[Path] = None,
    exclude_unwired: bool = False,
    preflight_strict: bool = False,
    hw_profile: Optional[Path] = None,
    mock_step_delay_s: float = 0.005,
) -> Tuple[int, Dict[str, Any]]:
    """Run or simulate the progressive A->D ultra-test orchestrator."""
    t_total_start = time.monotonic()
    selected_stages = select_stages(from_stage, to_stage)
    cards = list(parallel_cards) if parallel_cards else [0]
    if any(c < 0 for c in cards) or len(set(cards)) != len(cards):
        raise ValueError(f"invalid --parallel-cards specification: {cards!r}")

    resolved_out_dir = (out_dir or Path("build/ultra-e2e")).resolve()
    resolved_out_dir.mkdir(parents=True, exist_ok=True)
    effective_ckpt = checkpoint_path
    if effective_ckpt is None:
        effective_ckpt = resolved_out_dir / "ultra_checkpoint.json"

    mode = "dry-run" if dry_run else ("mock-rig" if mock_rig else "live")
    ledger = state_ledger.load_ledger(ledger_path)
    checkpoint = load_checkpoint(effective_ckpt) if resume else load_checkpoint(None)
    passed_set: Set[str] = set(checkpoint.get("passed_steps", [])) if resume else set()
    fail_targets = parse_fail_steps(fail_steps)

    selected_steps = [s for s in STAGE_STEPS if s.stage in selected_stages]
    preflight_report = _run_preflight_summary(
        selected_steps,
        ledger,
        exclude_unwired=exclude_unwired,
        relaxed=not preflight_strict,
    )
    if preflight_strict and not dry_run and not mock_rig and not preflight_report.get("ok", True):
        raise RuntimeError(
            f"strict campaign preflight failed with {preflight_report.get('error_count', 0)} error(s)"
        )

    step_results_by_id: Dict[str, Dict[str, Any]] = {}
    ckpt_lock = threading.Lock()
    abort_pipeline = False

    def persist_step_to_checkpoint(record: Dict[str, Any]) -> None:
        if dry_run:
            return
        with ckpt_lock:
            checkpoint["updated_utc"] = utc_now_iso()
            checkpoint["from_stage"] = selected_stages[0]
            checkpoint["to_stage"] = selected_stages[-1]
            checkpoint.setdefault("step_records", {})[record["id"]] = {
                "status": record["status"],
                "stage": record["stage"],
                "ticket": record["ticket"],
                "elapsed_s": record["elapsed_s"],
                "assigned_cards": record["assigned_cards"],
            }
            if record["status"] == "passed":
                if record["id"] not in checkpoint["passed_steps"]:
                    checkpoint["passed_steps"].append(record["id"])
                if record["id"] in checkpoint.get("failed_steps", []):
                    checkpoint["failed_steps"].remove(record["id"])
                if checkpoint.get("last_failed_step") == record["id"]:
                    checkpoint["last_failed_step"] = None
            elif record["status"] == "failed":
                if record["id"] not in checkpoint.setdefault("failed_steps", []):
                    checkpoint["failed_steps"].append(record["id"])
                checkpoint["last_failed_step"] = record["id"]
            atomic_write_json(effective_ckpt, checkpoint)

    for stage in selected_stages:
        if abort_pipeline:
            break
        stage_specs = [s for s in selected_steps if s.stage == stage]
        runnable_in_stage: List[StepSpec] = []

        for step in stage_specs:
            resume_cmd = _format_resume_cmd(
                selected_stages[0],
                selected_stages[-1],
                effective_ckpt,
                cards,
                resolved_out_dir,
                mock_rig=(mode == "mock-rig"),
            )
            blocked = _check_step_ledger(step, ledger, exclude_unwired=exclude_unwired)
            if blocked is not None:
                tags_csv, reason = blocked
                rec = _make_skip_record(
                    step,
                    skip_kind="blocked_ledger",
                    skip_reason=f"ledger skip ({tags_csv}): {reason}",
                    resume_cmd=resume_cmd,
                )
                step_results_by_id[step.id] = rec
                continue
            if resume and step.id in passed_set:
                rec = _make_skip_record(
                    step,
                    skip_kind="checkpoint_passed",
                    skip_reason="already passed in checkpoint (--resume)",
                    resume_cmd=resume_cmd,
                )
                step_results_by_id[step.id] = rec
                continue
            runnable_in_stage.append(step)

        if dry_run:
            card_idx = 0
            for step in runnable_in_stage:
                if step.cards_needed == 0:
                    planned_cards: List[int] = []
                elif step.cards_needed == 1:
                    planned_cards = [cards[card_idx % len(cards)]]
                    card_idx += 1
                else:
                    planned_cards = _choose_multi_cards(cards, step.cards_needed)
                now = utc_now_iso()
                step_results_by_id[step.id] = {
                    "id": step.id,
                    "stage": step.stage,
                    "release_tag": STAGE_RELEASES[step.stage],
                    "ticket": step.ticket,
                    "tickets": list(step.tickets),
                    "tier": step.tier,
                    "cards_needed": step.cards_needed,
                    "assigned_cards": planned_cards,
                    "thread_name": "dry-run",
                    "status": "dry-run",
                    "skip_kind": None,
                    "skip_reason": None,
                    "exit_code": 0,
                    "elapsed_s": 0.0,
                    "started_utc": now,
                    "finished_utc": now,
                    "fix_lane": step.fix_lane,
                    "fix_hint": step.fix_hint,
                    "resume_cmd": _format_resume_cmd(
                        selected_stages[0],
                        selected_stages[-1],
                        effective_ckpt,
                        cards,
                        resolved_out_dir,
                        mock_rig=False,
                    ),
                    "error": None,
                }
            continue

        waves = _partition_stage_waves(runnable_in_stage)
        for wave_kind, wave_steps in waves:
            if abort_pipeline:
                break
            # Skip steps whose intra-stage dependencies failed.
            executable_wave: List[StepSpec] = []
            for step in wave_steps:
                failed_dep = next(
                    (
                        dep
                        for dep in step.depends_on
                        if dep in step_results_by_id and step_results_by_id[dep]["status"] == "failed"
                    ),
                    None,
                )
                if failed_dep is not None:
                    step_results_by_id[step.id] = _make_skip_record(
                        step,
                        skip_kind="dependency_failed",
                        skip_reason=f"skipped because dependency {failed_dep} failed",
                        resume_cmd=_format_resume_cmd(
                            selected_stages[0],
                            selected_stages[-1],
                            effective_ckpt,
                            cards,
                            resolved_out_dir,
                            mock_rig=(mode == "mock-rig"),
                        ),
                    )
                else:
                    executable_wave.append(step)

            if not executable_wave:
                continue

            if wave_kind == "serial" or len(executable_wave) == 1:
                for step in executable_wave:
                    assigned = _choose_multi_cards(cards, step.cards_needed)
                    rec = _execute_step(
                        step,
                        mode=mode,
                        assigned_cards=assigned,
                        out_dir=resolved_out_dir,
                        checkpoint_path=effective_ckpt,
                        from_stage=selected_stages[0],
                        to_stage=selected_stages[-1],
                        parallel_cards=cards,
                        fail_targets=fail_targets,
                        mock_step_delay_s=mock_step_delay_s,
                        hw_profile=hw_profile,
                    )
                    step_results_by_id[step.id] = rec
                    persist_step_to_checkpoint(rec)
                    if rec["status"] == "failed" and not continue_on_error:
                        abort_pipeline = True
                        break
            else:
                card_pool: queue.Queue[int] = queue.Queue()
                for cid in cards:
                    card_pool.put(cid)

                def _run_fast_worker(st: StepSpec) -> Dict[str, Any]:
                    acquired_card: Optional[int] = None
                    if st.cards_needed == 1:
                        acquired_card = card_pool.get()
                    try:
                        assigned = [acquired_card] if acquired_card is not None else []
                        rec = _execute_step(
                            st,
                            mode=mode,
                            assigned_cards=assigned,
                            out_dir=resolved_out_dir,
                            checkpoint_path=effective_ckpt,
                            from_stage=selected_stages[0],
                            to_stage=selected_stages[-1],
                            parallel_cards=cards,
                            fail_targets=fail_targets,
                            mock_step_delay_s=mock_step_delay_s,
                            hw_profile=hw_profile,
                        )
                        persist_step_to_checkpoint(rec)
                        return rec
                    finally:
                        if acquired_card is not None:
                            card_pool.put(acquired_card)

                max_workers = max(1, min(len(executable_wave), max(len(cards), 1)))
                with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ultra-card") as pool:
                    future_map: Dict[Future[Dict[str, Any]], StepSpec] = {}
                    for st in executable_wave:
                        future_map[pool.submit(_run_fast_worker, st)] = st
                    for fut in as_completed(future_map):
                        rec = fut.result()
                        step_results_by_id[rec["id"]] = rec
                        if rec["status"] == "failed" and not continue_on_error:
                            abort_pipeline = True

    ordered_results: List[Dict[str, Any]] = [
        step_results_by_id[s.id] for s in selected_steps if s.id in step_results_by_id
    ]

    stage_summary: Dict[str, Dict[str, Any]] = {}
    for st in selected_stages:
        st_rows = [r for r in ordered_results if r["stage"] == st]
        stage_summary[st] = {
            "release_tag": STAGE_RELEASES[st],
            "total": len(st_rows),
            "passed": sum(1 for r in st_rows if r["status"] == "passed"),
            "skipped": sum(1 for r in st_rows if r["status"] == "skipped"),
            "failed": sum(1 for r in st_rows if r["status"] == "failed"),
            "dry_run": sum(1 for r in st_rows if r["status"] == "dry-run"),
            "elapsed_s": round(sum(r["elapsed_s"] for r in st_rows), 4),
        }

    failures = [
        {
            "step_id": r["id"],
            "stage": r["stage"],
            "ticket": r["ticket"],
            "error": r["error"],
            "fix_lane": r["fix_lane"],
            "fix_hint": r["fix_hint"],
            "resume_cmd": r["resume_cmd"],
        }
        for r in ordered_results
        if r["status"] == "failed"
    ]

    total_elapsed_s = round(time.monotonic() - t_total_start, 4)
    passed_count = sum(1 for r in ordered_results if r["status"] == "passed")
    skipped_count = sum(1 for r in ordered_results if r["status"] == "skipped")
    failed_count = sum(1 for r in ordered_results if r["status"] == "failed")
    dry_run_count = sum(1 for r in ordered_results if r["status"] == "dry-run")
    blocked_hw_win_count = sum(
        1 for r in ordered_results if r["status"] == "skipped" and r["skip_kind"] == "blocked_ledger"
    )
    checkpoint_skipped_count = sum(
        1 for r in ordered_results if r["status"] == "skipped" and r["skip_kind"] == "checkpoint_passed"
    )

    report: Dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "created_utc": utc_now_iso(),
        "mode": mode,
        "git_sha": rig_run.get_git_sha(REPO_ROOT),
        "from_stage": selected_stages[0],
        "to_stage": selected_stages[-1],
        "parallel_cards": cards,
        "resumed": bool(resume),
        "checkpoint_path": str(effective_ckpt) if effective_ckpt is not None else None,
        "out_dir": str(resolved_out_dir),
        "summary": {
            "ok": failed_count == 0,
            "total_steps": len(ordered_results),
            "passed_count": passed_count,
            "skipped_count": skipped_count,
            "blocked_hw_win_skipped_count": blocked_hw_win_count,
            "checkpoint_skipped_count": checkpoint_skipped_count,
            "failed_count": failed_count,
            "dry_run_count": dry_run_count,
            "total_elapsed_s": total_elapsed_s,
            "stages": stage_summary,
        },
        "preflight": {
            "ok": bool(preflight_report.get("ok", True)),
            "step_count": preflight_report.get("step_count", 0),
            "error_count": preflight_report.get("error_count", 0),
            "warning_count": preflight_report.get("warning_count", 0),
        },
        "failures": failures,
        "steps": ordered_results,
    }

    report_json_path = resolved_out_dir / "ultra_triage_report.json"
    report_md_path = resolved_out_dir / "ultra_triage_report.md"
    atomic_write_json(report_json_path, report)
    report_md_path.write_text(render_triage_markdown(report), encoding="utf-8")

    return (0 if failed_count == 0 else 1), report


def run_self_test() -> int:
    """Built-in CPU-only self-test verifying dry-run, ledger skips, parallel mock, fail->resume."""
    with tempfile.TemporaryDirectory(prefix="ultra_e2e_selftest_") as td:
        root = Path(td)

        # 1. Dry-run A->D plan generation + hardware-blocked ticket auto-skipping
        rc_dry, rep_dry = run_orchestrator(
            from_stage="A",
            to_stage="D",
            parallel_cards=[0, 1, 2],
            dry_run=True,
            out_dir=root / "dry",
        )
        assert rc_dry == 0, f"dry-run failed: {rc_dry}"
        assert rep_dry["summary"]["blocked_hw_win_skipped_count"] >= 7, (
            f"expected >=7 blocked hw/win skips, got {rep_dry['summary']}"
        )
        assert (root / "dry" / "ultra_triage_report.json").is_file()
        assert (root / "dry" / "ultra_triage_report.md").is_file()

        # 2. Failure injection -> checkpoint saved -> resume passes
        ckpt = root / "ckpt.json"
        rc_fail, rep_fail = run_orchestrator(
            from_stage="A",
            to_stage="D",
            checkpoint_path=ckpt,
            parallel_cards=[0, 1, 2],
            mock_rig=True,
            fail_steps=["B-VJ-208-cold-offload"],
            out_dir=root / "run1",
            mock_step_delay_s=0.002,
        )
        assert rc_fail == 1, f"expected rc=1 on injected failure, got {rc_fail}"
        assert ckpt.is_file(), "checkpoint must be persisted after failure"
        assert rep_fail["failures"][0]["step_id"] == "B-VJ-208-cold-offload"
        ckpt_data = json.loads(ckpt.read_text(encoding="utf-8"))
        assert "A-cpu-fast-gate" in ckpt_data["passed_steps"]
        assert "B-VJ-208-cold-offload" not in ckpt_data["passed_steps"]

        rc_res, rep_res = run_orchestrator(
            from_stage="A",
            to_stage="D",
            checkpoint_path=ckpt,
            resume=True,
            parallel_cards=[0, 1, 2],
            mock_rig=True,
            out_dir=root / "run2",
            mock_step_delay_s=0.002,
        )
        assert rc_res == 0, f"resume run failed: {rc_res}"
        assert rep_res["summary"]["checkpoint_skipped_count"] == len(ckpt_data["passed_steps"])
        res_by_id = {s["id"]: s for s in rep_res["steps"]}
        assert res_by_id["B-VJ-208-cold-offload"]["status"] == "passed"
        assert res_by_id["A-cpu-fast-gate"]["skip_kind"] == "checkpoint_passed"

    print("ultra_e2e_a_to_d self-test: PASS")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ultra_e2e_a_to_d.py",
        description="Progressive Resumable A->D Full-Stack Ultra-Test Orchestrator.",
    )
    parser.add_argument(
        "--from-stage",
        default="A",
        choices=STAGE_ORDER,
        help="Starting release stage (A, B, C, or D; default: A).",
    )
    parser.add_argument(
        "--to-stage",
        default="D",
        choices=STAGE_ORDER,
        help="Ending release stage (A, B, C, or D; default: D).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint JSON path (defaults to <out-dir>/ultra_checkpoint.json).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from --checkpoint, skipping already-passed steps.",
    )
    parser.add_argument(
        "--parallel-cards",
        default="0",
        help="Comma-separated GPU card indices for parallel Fast Tier execution (e.g. 0,1,2).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate the filtered A->D execution plan and triage report without running commands.",
    )
    parser.add_argument(
        "--mock-rig",
        action="store_true",
        help="Run full CPU-only simulated execution (zero GPU/KFD usage).",
    )
    parser.add_argument(
        "--fail-step",
        action="append",
        default=[],
        help="Inject failure on a specific step ID or ticket (repeatable; for fix->resume testing).",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue executing subsequent stages/steps even after a failure.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("build/ultra-e2e"),
        help="Output directory for ultra_triage_report.{json,md} and step logs.",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help="Optional path to custom state_ledger.json (defaults to state_ledger.py built-in).",
    )
    parser.add_argument(
        "--exclude-unwired",
        action="store_true",
        help="Also skip tickets tagged 'unwired' in state_ledger.py.",
    )
    parser.add_argument(
        "--strict-preflight",
        action="store_true",
        help="Fail closed before live execution if campaign_preflight reports errors.",
    )
    parser.add_argument(
        "--hw-profile",
        type=Path,
        default=None,
        help="Optional hardware profile JSON propagated to rig_run.py on live runs.",
    )
    parser.add_argument(
        "--mock-step-delay",
        type=float,
        default=0.005,
        help="Simulated per-step delay in seconds during --mock-rig (default: 0.005).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print ultra_triage_report.json to stdout.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in CPU-only self-test and exit.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    try:
        cards = rig_run.parse_cards(args.parallel_cards)
        if not cards:
            cards = [0]
        rc, report = run_orchestrator(
            from_stage=args.from_stage,
            to_stage=args.to_stage,
            checkpoint_path=args.checkpoint,
            resume=args.resume,
            parallel_cards=cards,
            dry_run=args.dry_run,
            mock_rig=args.mock_rig,
            fail_steps=args.fail_step,
            continue_on_error=args.continue_on_error,
            out_dir=args.out_dir,
            ledger_path=args.ledger,
            exclude_unwired=args.exclude_unwired,
            preflight_strict=args.strict_preflight,
            hw_profile=args.hw_profile,
            mock_step_delay_s=args.mock_step_delay,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"ultra_e2e_a_to_d: ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        s = report["summary"]
        print(
            f"ultra_e2e_a_to_d: {report['mode']} "
            f"[{report['from_stage']}->{report['to_stage']}] "
            f"{'PASS' if s['ok'] else 'FAIL'} "
            f"(passed={s['passed_count']}, skipped={s['skipped_count']}, "
            f"failed={s['failed_count']}, dry_run={s['dry_run_count']}, "
            f"elapsed={s['total_elapsed_s']:.3f}s, out={report['out_dir']})"
        )
    return rc


if __name__ == "__main__":
    sys.exit(main())
