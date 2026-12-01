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
import contextlib
from dataclasses import dataclass, field
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import queue
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import campaign_preflight  # noqa: E402
import load_once_harness  # noqa: E402
import rig_run  # noqa: E402
import state_ledger  # noqa: E402

CHECKPOINT_SCHEMA = "vegajet.ultra_e2e_checkpoint.v1"
DAG_CHECKPOINT_SCHEMA = "vegajet.ultra_e2e_dag_checkpoint.v1"
REPORT_SCHEMA = "vegajet.ultra_e2e_report.v1"
SCORECARD_SCHEMA = "vegajet.ultra_e2e_scorecard.v1"
PROFILE_CHOICES: Tuple[str, ...] = ("standard", "30min-dag")
MAX_FULL_MODEL_LOADS_30MIN_DAG = 2
_RESUME_FLAG_SENTINEL = "__RESUME_FLAG__"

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


# ==============================================================================
# 30-Minute Overlapped 4-Track A->D DAG Scheduler (--profile 30min-dag)
# ==============================================================================


@dataclass(frozen=True)
class DagNode:
    """Resource-tagged DAG node for the overlapped 4-track A->D schedule."""

    id: str
    phase: str  # Primary release phase: "A" | "B" | "C" | "D"
    resources: Tuple[str, ...]  # Subset of resource pool, e.g. ("card0", "card2")
    deps: Tuple[str, ...]  # Upstream node IDs
    perf_sensitive: bool
    est_s: int
    cmd: Tuple[str, ...]
    phases: Tuple[str, ...] = ()
    full_model_loads: int = 0
    wave: int = 0
    description: str = ""
    timeout_sec: int = 1800

    def covered_phases(self) -> Tuple[str, ...]:
        return self.phases if self.phases else (self.phase,)

    def is_cpu_only(self) -> bool:
        return set(self.resources) == {"cpu"}

    def card_indices(self) -> List[int]:
        indices: List[int] = []
        for res in self.resources:
            if res.startswith("card") and res[4:].isdigit():
                indices.append(int(res[4:]))
        return indices


def build_resource_pool(cards: Sequence[int]) -> Set[str]:
    """Return the resource pool {'cpu', 'card<i0>', ...} for the configured cards."""
    if not cards:
        raise ValueError("cards must contain at least one GPU card index")
    if any(c < 0 for c in cards) or len(set(cards)) != len(cards):
        raise ValueError(f"invalid --cards specification: {list(cards)!r}")
    return {"cpu"} | {f"card{c}" for c in cards}


def build_30min_dag_nodes(cards: Sequence[int] = (0, 1, 2)) -> Tuple[DagNode, ...]:
    """Build the canonical 4-track overlapped 27-min A->D DAG schedule."""
    card_list = list(cards)
    if len(card_list) < 3:
        raise ValueError(
            f"30min-dag profile requires at least 3 GPU cards (got {card_list!r}); "
            "pass --cards 0,1,2"
        )
    if any(c < 0 for c in card_list) or len(set(card_list)) != len(card_list):
        raise ValueError(f"invalid --cards specification: {card_list!r}")

    c0, c1, c2 = f"card{card_list[0]}", f"card{card_list[1]}", f"card{card_list[2]}"
    bdir = "build/gpu-gfx906"
    return (
        # Wave 0 (CPU): preflight + build gate (2 min)
        DagNode(
            id="preflight_build",
            phase="A",
            phases=("A",),
            resources=("cpu",),
            deps=(),
            perf_sensitive=False,
            est_s=120,
            wave=0,
            description="Wave 0 CPU preflight (oracle freeze, privacy audit, incremental gfx906 build)",
            cmd=(
                "bash",
                "-c",
                "python3 tools/check_oracle_freeze.py && bash tools/privacy_audit.sh "
                "&& cmake --preset gpu-gfx906 && cmake --build --preset gpu-gfx906",
            ),
        ),
        # Wave 1 (3x parallel 1-card micro-model + background CPU ctest, 4 min)
        DagNode(
            id="micro_a_smoke",
            phase="A",
            phases=("A",),
            resources=(c0,),
            deps=("preflight_build",),
            perf_sensitive=False,
            est_s=180,
            wave=1,
            description="Wave 1 Stage A 1-card micro-model smoke & AQL soak on track 0",
            cmd=(f"{bdir}/vj107_aql_soak", f"{bdir}/hsaco/vj_kfd_base.hsaco"),
        ),
        DagNode(
            id="micro_b_ir_vk",
            phase="B",
            phases=("B",),
            resources=(c1,),
            deps=("preflight_build",),
            perf_sensitive=False,
            est_s=240,
            wave=1,
            description="Wave 1 Stage B/C 1-card IR GPU bind & Vulkan oracle checks on track 1",
            cmd=(
                "bash",
                "-c",
                f"{bdir}/test_ir_gpu_bind {bdir}/hsaco/vj_universal_vm.hsaco "
                f"{bdir}/hsaco/vj_kfd_base.hsaco && bash ops/rig_jobs/VJ-309.sh",
            ),
        ),
        DagNode(
            id="micro_c_spec_moe",
            phase="C",
            phases=("C",),
            resources=(c2,),
            deps=("preflight_build",),
            perf_sensitive=False,
            est_s=240,
            wave=1,
            description="Wave 1 Stage C 1-card speculative decode, MonoMoE & promoter checks on track 2",
            cmd=(
                "bash",
                "-c",
                "bash ops/rig_jobs/VJ-302.sh && bash ops/rig_jobs/VJ-305.sh "
                "&& bash ops/rig_jobs/VJ-306.sh",
            ),
        ),
        DagNode(
            id="cpu_ctest_bg",
            phase="A",
            phases=("A",),
            resources=("cpu",),
            deps=("preflight_build",),
            perf_sensitive=False,
            est_s=240,
            wave=1,
            description="Wave 1 background CPU fast gate & unit ctest suite",
            cmd=("bash", "tools/vj_fast_gate.sh"),
        ),
        # Wave 2 (10-min thermal soak on card1 overlapped with 11-min TP=2 load-once on card0+card2 + CPU san)
        DagNode(
            id="vj213_soak_card1",
            phase="B",
            phases=("B",),
            resources=(c1,),
            deps=("micro_b_ir_vk",),
            perf_sensitive=False,
            est_s=600,
            wave=2,
            description="Wave 2 10-min VJ-213 single-card thermal/RAS qualification soak on track 1",
            cmd=("bash", "ops/rig_jobs/VJ-213.sh"),
            timeout_sec=1800,
        ),
        DagNode(
            id="tp2_load_once_ab",
            phase="B",
            phases=("A", "B"),
            resources=(c0, c2),
            deps=("micro_a_smoke", "micro_c_spec_moe"),
            perf_sensitive=True,
            full_model_loads=1,
            est_s=660,
            wave=2,
            description="Wave 2 11-min TP=2 load-once Stage A/B golden, perf & API session (48L load #1)",
            cmd=("python3", "tools/load_once_harness.py", "--tp", "2", "--profile", "stage-ab"),
            timeout_sec=2400,
        ),
        DagNode(
            id="cpu_san_bg",
            phase="C",
            phases=("C",),
            resources=("cpu",),
            deps=("cpu_ctest_bg",),
            perf_sensitive=False,
            est_s=480,
            wave=2,
            description="Wave 2 background CPU sanitizer & full ctest sweep (paused during perf windows)",
            cmd=("ctest", "--test-dir", "build-cpu", "--output-on-failure"),
            timeout_sec=2400,
        ),
        # Wave 3 (all 3 cards, single 48L load #2, 9 min)
        DagNode(
            id="tp3_load_once_cd",
            phase="D",
            phases=("C", "D"),
            resources=(c0, c1, c2),
            deps=("vj213_soak_card1", "tp2_load_once_ab"),
            perf_sensitive=True,
            full_model_loads=1,
            est_s=540,
            wave=3,
            description="Wave 3 9-min TP=3 load-once Stage C/D full-stack session (48L load #2)",
            cmd=("python3", "tools/load_once_harness.py", "--tp", "3", "--profile", "stage-cd"),
            timeout_sec=2400,
        ),
        # Wave 4 (CPU): unified proof bundle & scorecard (1 min)
        DagNode(
            id="bundle_scorecard",
            phase="D",
            phases=("D",),
            resources=("cpu",),
            deps=("tp3_load_once_cd", "cpu_san_bg"),
            perf_sensitive=False,
            est_s=60,
            wave=4,
            description="Wave 4 CPU proof-bundle scorecard.json and SHA256SUMS assembly",
            cmd=("python3", "tools/ultra_e2e_a_to_d.py", "--profile", "30min-dag", "--dry-run"),
            timeout_sec=300,
        ),
    )


def validate_dag(
    nodes: Sequence[DagNode],
    resource_pool: Set[str],
    *,
    max_full_model_loads: int = MAX_FULL_MODEL_LOADS_30MIN_DAG,
) -> Dict[str, Any]:
    """Validate DAG structure, resource tags, acyclicity, and hard 2-load 48L ceiling."""
    if not nodes:
        raise ValueError("DAG must contain at least one node")

    by_id: Dict[str, DagNode] = {}
    for node in nodes:
        if not node.id or node.id in by_id:
            raise ValueError(f"duplicate or empty DAG node id: {node.id!r}")
        if node.phase not in STAGE_ORDER:
            raise ValueError(f"node {node.id!r} has invalid phase {node.phase!r}")
        for ph in node.covered_phases():
            if ph not in STAGE_ORDER:
                raise ValueError(f"node {node.id!r} has invalid covered phase {ph!r}")
        if not node.resources:
            raise ValueError(f"node {node.id!r} must declare at least one resource")
        unknown_res = set(node.resources) - resource_pool
        if unknown_res:
            raise ValueError(
                f"node {node.id!r} requests resources {sorted(unknown_res)} "
                f"not in pool {sorted(resource_pool)}"
            )
        if node.est_s < 0:
            raise ValueError(f"node {node.id!r} has negative est_s={node.est_s}")
        if node.full_model_loads < 0:
            raise ValueError(f"node {node.id!r} has negative full_model_loads={node.full_model_loads}")
        by_id[node.id] = node

    # Verify all dependencies exist
    in_degree: Dict[str, int] = {n.id: 0 for n in nodes}
    dependents: Dict[str, List[str]] = {n.id: [] for n in nodes}
    for node in nodes:
        for dep in node.deps:
            if dep not in by_id:
                raise ValueError(f"node {node.id!r} depends on unknown node {dep!r}")
            if dep == node.id:
                raise ValueError(f"node {node.id!r} cannot depend on itself")
            in_degree[node.id] += 1
            dependents[dep].append(node.id)

    # Topological sort (Kahn's algorithm) + critical path calculation
    ready: List[str] = [n.id for n in nodes if in_degree[n.id] == 0]
    topo_order: List[str] = []
    earliest_finish: Dict[str, int] = {}
    topo_depth: Dict[str, int] = {}

    while ready:
        nid = ready.pop(0)
        topo_order.append(nid)
        node = by_id[nid]
        dep_finish = max((earliest_finish[d] for d in node.deps), default=0)
        dep_depth = max((topo_depth[d] + 1 for d in node.deps), default=0)
        earliest_finish[nid] = dep_finish + node.est_s
        topo_depth[nid] = dep_depth
        for child in dependents[nid]:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                ready.append(child)

    if len(topo_order) != len(nodes):
        raise ValueError("DAG contains a dependency cycle")

    # Hard 2-load ceiling check for full 48-layer model loads
    total_full_loads = sum(n.full_model_loads for n in nodes)
    if total_full_loads > max_full_model_loads:
        raise ValueError(
            f"48-layer full model load ceiling exceeded: {total_full_loads} > {max_full_model_loads}"
        )

    critical_path_est_s = max(earliest_finish.values(), default=0)
    return {
        "ok": True,
        "node_count": len(nodes),
        "topo_order": topo_order,
        "topo_depth": topo_depth,
        "critical_path_est_s": critical_path_est_s,
        "full_model_loads": total_full_loads,
        "max_full_model_loads": max_full_model_loads,
        "resource_pool": sorted(resource_pool),
    }


class BackgroundCpuPauseController:
    """Send SIGSTOP to active background CPU-only worker PIDs during perf-sensitive windows.

    Guarantees SIGCONT is delivered on exit, exception, or interrupt via try/finally.
    """

    def __init__(
        self,
        *,
        signal_fn: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._signal_fn: Callable[[int, int], None] = signal_fn or os.kill
        self._cpu_workers: Dict[str, int] = {}  # node_id -> pid
        self._paused_pids: Dict[int, str] = {}  # pid -> node_id
        self._active_perf_windows: int = 0
        self._events: List[Dict[str, Any]] = []

    def _send_signal(self, pid: int, sig: int, *, node_id: str, trigger: str) -> bool:
        try:
            self._signal_fn(pid, sig)
            sig_name = "SIGSTOP" if sig == signal.SIGSTOP else ("SIGCONT" if sig == signal.SIGCONT else str(sig))
            self._events.append(
                {
                    "timestamp_utc": utc_now_iso(),
                    "action": sig_name,
                    "signal": int(sig),
                    "pid": pid,
                    "node_id": node_id,
                    "trigger_node_id": trigger,
                }
            )
            return True
        except (ProcessLookupError, OSError):
            return False

    def register_cpu_worker(self, node_id: str, pid: int) -> None:
        """Register an active background CPU-only worker PID."""
        with self._lock:
            self._cpu_workers[node_id] = pid
            if self._active_perf_windows > 0 and pid not in self._paused_pids:
                if self._send_signal(pid, signal.SIGSTOP, node_id=node_id, trigger="active_perf_window"):
                    self._paused_pids[pid] = node_id

    def unregister_cpu_worker(self, node_id: str) -> None:
        """Unregister a finished background CPU-only worker PID."""
        with self._lock:
            pid = self._cpu_workers.pop(node_id, None)
            if pid is not None:
                self._paused_pids.pop(pid, None)

    @contextlib.contextmanager
    def perf_window(self, trigger_node_id: str) -> Iterator[None]:
        """Pause all active background CPU workers for the duration of a perf-sensitive node."""
        with self._lock:
            self._active_perf_windows += 1
            if self._active_perf_windows == 1:
                for worker_id, pid in list(self._cpu_workers.items()):
                    if pid not in self._paused_pids:
                        if self._send_signal(pid, signal.SIGSTOP, node_id=worker_id, trigger=trigger_node_id):
                            self._paused_pids[pid] = worker_id
        try:
            yield
        finally:
            with self._lock:
                self._active_perf_windows = max(0, self._active_perf_windows - 1)
                if self._active_perf_windows == 0:
                    for pid, worker_id in list(self._paused_pids.items()):
                        self._send_signal(pid, signal.SIGCONT, node_id=worker_id, trigger=trigger_node_id)
                    self._paused_pids.clear()

    def resume_all(self, reason: str = "cleanup") -> None:
        """Unconditionally send SIGCONT to any paused background CPU workers."""
        with self._lock:
            self._active_perf_windows = 0
            for pid, worker_id in list(self._paused_pids.items()):
                self._send_signal(pid, signal.SIGCONT, node_id=worker_id, trigger=reason)
            self._paused_pids.clear()

    @property
    def paused_pids(self) -> Set[int]:
        with self._lock:
            return set(self._paused_pids.keys())

    @property
    def events(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._events)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def generate_proof_bundle(
    out_dir: Path,
    scorecard: Dict[str, Any],
    triage_markdown: str,
) -> Dict[str, Any]:
    """Write <out_dir>/proof-bundle/scorecard.json, triage_summary.md, and sorted SHA256SUMS."""
    bundle_dir = out_dir / "proof-bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    scorecard_path = bundle_dir / "scorecard.json"
    summary_md_path = bundle_dir / "triage_summary.md"
    atomic_write_json(scorecard_path, scorecard)
    _atomic_write_text(summary_md_path, triage_markdown)

    artifact_files = sorted(
        p for p in bundle_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS"
    )
    artifact_hashes: Dict[str, str] = {}
    sum_lines: List[str] = []
    for fpath in artifact_files:
        rel = fpath.relative_to(bundle_dir).as_posix()
        digest = _sha256_file(fpath)
        artifact_hashes[rel] = digest
        sum_lines.append(f"{digest}  {rel}")

    sha256sums_path = bundle_dir / "SHA256SUMS"
    _atomic_write_text(sha256sums_path, "\n".join(sum_lines) + ("\n" if sum_lines else ""))
    return {
        "bundle_dir": str(bundle_dir),
        "scorecard_path": str(scorecard_path),
        "summary_md_path": str(summary_md_path),
        "sha256sums_path": str(sha256sums_path),
        "artifact_hashes": artifact_hashes,
    }


def verify_proof_bundle(bundle_dir: Path) -> Tuple[bool, List[str]]:
    """Verify <bundle_dir>/scorecard.json and SHA256SUMS integrity."""
    errors: List[str] = []
    scorecard_path = bundle_dir / "scorecard.json"
    sums_path = bundle_dir / "SHA256SUMS"

    if not scorecard_path.is_file():
        errors.append(f"missing {scorecard_path}")
    else:
        try:
            sc = json.loads(scorecard_path.read_text(encoding="utf-8"))
            if sc.get("schema") != SCORECARD_SCHEMA:
                errors.append(f"unexpected scorecard schema: {sc.get('schema')!r}")
        except Exception as exc:
            errors.append(f"invalid scorecard.json: {exc}")

    if not sums_path.is_file():
        errors.append(f"missing {sums_path}")
        return False, errors

    recorded: Dict[str, str] = {}
    rel_order: List[str] = []
    for lineno, raw in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            errors.append(f"SHA256SUMS line {lineno} malformed: {raw!r}")
            continue
        digest, rel = parts
        if len(digest) != 64:
            errors.append(f"SHA256SUMS line {lineno} invalid digest length: {digest!r}")
            continue
        recorded[rel] = digest
        rel_order.append(rel)

    if rel_order != sorted(rel_order):
        errors.append("SHA256SUMS entries are not sorted")

    actual_files = sorted(
        p.relative_to(bundle_dir).as_posix()
        for p in bundle_dir.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    )
    if sorted(recorded.keys()) != actual_files:
        errors.append(
            f"SHA256SUMS file list mismatch: recorded={sorted(recorded.keys())} actual={actual_files}"
        )

    for rel, expected_digest in recorded.items():
        fpath = bundle_dir / rel
        if not fpath.is_file():
            errors.append(f"listed artifact missing: {rel}")
            continue
        actual_digest = _sha256_file(fpath)
        if actual_digest != expected_digest:
            errors.append(f"SHA-256 mismatch for {rel}: expected {expected_digest}, got {actual_digest}")

    return (len(errors) == 0), errors


def _resolve_dag_checkpoint_path(
    *,
    out_dir: Path,
    checkpoint_path: Optional[Path],
    state_dir: Optional[Path],
) -> Path:
    if state_dir is not None:
        if state_dir.suffix == ".json" or state_dir.is_file():
            return state_dir.resolve()
        state_dir.mkdir(parents=True, exist_ok=True)
        return (state_dir / "dag_checkpoint.json").resolve()
    if checkpoint_path is not None:
        return checkpoint_path.resolve()
    return (out_dir / "dag_checkpoint.json").resolve()


def load_dag_checkpoint(path: Optional[Path]) -> Dict[str, Any]:
    """Load an existing DAG checkpoint or initialize a new one."""
    if path is not None and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"invalid DAG checkpoint format in {path}")
        data.setdefault("schema", DAG_CHECKPOINT_SCHEMA)
        data.setdefault("passed_nodes", [])
        data.setdefault("failed_nodes", [])
        data.setdefault("node_records", {})
        return data
    return {
        "schema": DAG_CHECKPOINT_SCHEMA,
        "created_utc": utc_now_iso(),
        "updated_utc": utc_now_iso(),
        "git_sha": rig_run.get_git_sha(REPO_ROOT),
        "passed_nodes": [],
        "failed_nodes": [],
        "last_failed_node": None,
        "node_records": {},
    }


def render_dag_triage_markdown(report: Dict[str, Any], scorecard: Dict[str, Any]) -> str:
    """Render a concise Markdown summary for the 30min-dag profile."""
    summary = report["summary"]
    status_label = "DRY-RUN" if report["mode"] == "dry-run" else ("PASS" if summary["ok"] else "FAIL")
    lines = [
        f"# VegaJet Ultra E2E 30min-DAG Report ({status_label})",
        "",
        f"- **Profile:** `{report['profile']}`",
        f"- **Mode:** `{report['mode']}`",
        f"- **Resource Pool:** `{','.join(report['resource_pool'])}`",
        f"- **48L Full Model Loads:** `{scorecard['full_model_loads']} / {scorecard['max_full_model_loads']}`",
        f"- **Critical Path Estimate:** `{scorecard['critical_path_est_s']}s` ({scorecard['critical_path_est_s'] / 60.0:.1f} min)",
        f"- **Wall-Clock Elapsed:** `{scorecard['wall_clock_s']:.4f}s`",
        f"- **Resumed:** `{report['resumed']}`",
        f"- **Checkpoint:** `{report['checkpoint_path'] or 'none'}`",
        f"- **Git SHA:** `{report['git_sha']}`",
        "",
        "## Phase A->D Scorecard",
        "",
        "| Phase | Release | Status | Passed | Failed | Skipped | Dry-Run | Elapsed (s) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ph in STAGE_ORDER:
        p = scorecard["phases"][ph]
        lines.append(
            f"| {ph} | {p['release_tag']} | **{p['status']}** | {p['passed']} | "
            f"{p['failed']} | {p['skipped']} | {p['dry_run']} | {p['elapsed_s']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## DAG Node Execution",
            "",
            "| Node ID | Wave | Phase | Resources | Perf | Est (s) | Status | Elapsed (s) | Detail |",
            "| --- | ---: | --- | --- | --- | ---: | --- | ---: | --- |",
        ]
    )
    for rec in scorecard["nodes"]:
        res_str = ",".join(rec["resources"])
        detail = (rec.get("error") or rec.get("skip_reason") or "").replace("|", "\\|")
        lines.append(
            f"| `{rec['id']}` | {rec['wave']} | {','.join(rec['phases'])} | `{res_str}` | "
            f"{'yes' if rec['perf_sensitive'] else 'no'} | {rec['est_s']} | "
            f"**{rec['status']}** | {rec['elapsed_s']:.4f} | {detail} |"
        )

    lines.extend(
        [
            "",
            "## Resource Utilization",
            "",
            "| Resource | Busy (s) | Utilization (%) | Nodes |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for res_name, util in sorted(scorecard["resource_utilization"].items()):
        lines.append(
            f"| `{res_name}` | {util['busy_s']:.4f} | {util['utilization_pct']:.1f}% | "
            f"{', '.join(util['nodes']) if util['nodes'] else '-'} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def run_dag_orchestrator(
    *,
    cards: Optional[Sequence[int]] = None,
    nodes: Optional[Sequence[DagNode]] = None,
    resource_pool: Optional[Set[str]] = None,
    out_dir: Optional[Path] = None,
    checkpoint_path: Optional[Path] = None,
    state_dir: Optional[Path] = None,
    resume: bool = False,
    dry_run: bool = False,
    mock_rig: bool = False,
    fail_nodes: Optional[Sequence[str]] = None,
    continue_on_error: bool = False,
    mock_step_delay_s: float = 0.005,
    max_full_model_loads: int = MAX_FULL_MODEL_LOADS_30MIN_DAG,
    pause_controller: Optional[BackgroundCpuPauseController] = None,
    node_runner: Optional[Callable[[DagNode, Path, BackgroundCpuPauseController], Dict[str, Any]]] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Run or simulate the resource-tagged 4-track overlapped 30min-dag A->D scheduler."""
    t_sched_start = time.monotonic()
    card_list = list(cards) if cards is not None else [0, 1, 2]
    pool = set(resource_pool) if resource_pool is not None else build_resource_pool(card_list)
    dag_nodes = tuple(nodes) if nodes is not None else build_30min_dag_nodes(card_list)
    validation = validate_dag(dag_nodes, pool, max_full_model_loads=max_full_model_loads)

    resolved_out_dir = (out_dir or Path("build/ultra-e2e")).resolve()
    resolved_out_dir.mkdir(parents=True, exist_ok=True)
    effective_ckpt = _resolve_dag_checkpoint_path(
        out_dir=resolved_out_dir,
        checkpoint_path=checkpoint_path,
        state_dir=state_dir,
    )

    mode = "dry-run" if dry_run else ("mock-rig" if mock_rig else "live")
    checkpoint = load_dag_checkpoint(effective_ckpt) if resume else load_dag_checkpoint(None)
    passed_set: Set[str] = set(checkpoint.get("passed_nodes", [])) if resume else set()
    fail_targets = parse_fail_steps(fail_nodes)
    controller = pause_controller if pause_controller is not None else BackgroundCpuPauseController()

    node_by_id: Dict[str, DagNode] = {n.id: n for n in dag_nodes}
    completed: Dict[str, Dict[str, Any]] = {}
    ckpt_lock = threading.Lock()

    def persist_node_checkpoint(record: Dict[str, Any]) -> None:
        if dry_run:
            return
        with ckpt_lock:
            checkpoint["updated_utc"] = utc_now_iso()
            checkpoint["profile"] = "30min-dag"
            checkpoint.setdefault("node_records", {})[record["id"]] = {
                "status": record["status"],
                "phase": record["phase"],
                "resources": list(record["resources"]),
                "elapsed_s": record["elapsed_s"],
                "exit_code": record["exit_code"],
            }
            if record["status"] == "passed":
                if record["id"] not in checkpoint["passed_nodes"]:
                    checkpoint["passed_nodes"].append(record["id"])
                if record["id"] in checkpoint.get("failed_nodes", []):
                    checkpoint["failed_nodes"].remove(record["id"])
                if checkpoint.get("last_failed_node") == record["id"]:
                    checkpoint["last_failed_node"] = None
            elif record["status"] == "failed":
                if record["id"] not in checkpoint.setdefault("failed_nodes", []):
                    checkpoint["failed_nodes"].append(record["id"])
                checkpoint["last_failed_node"] = record["id"]
            atomic_write_json(effective_ckpt, checkpoint)

    def make_node_record(
        node: DagNode,
        *,
        status: str,
        exit_code: int = 0,
        start_offset_s: float = 0.0,
        end_offset_s: float = 0.0,
        elapsed_s: float = 0.0,
        started_utc: Optional[str] = None,
        finished_utc: Optional[str] = None,
        skip_kind: Optional[str] = None,
        skip_reason: Optional[str] = None,
        error: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        rec: Dict[str, Any] = {
            "id": node.id,
            "phase": node.phase,
            "phases": list(node.covered_phases()),
            "wave": node.wave if node.wave or node.id == "preflight_build" else validation["topo_depth"][node.id],
            "resources": list(node.resources),
            "deps": list(node.deps),
            "perf_sensitive": node.perf_sensitive,
            "full_model_loads": node.full_model_loads,
            "est_s": node.est_s,
            "cmd": list(node.cmd),
            "status": status,
            "skip_kind": skip_kind,
            "skip_reason": skip_reason,
            "exit_code": exit_code,
            "start_offset_s": round(start_offset_s, 6),
            "end_offset_s": round(end_offset_s, 6),
            "elapsed_s": round(elapsed_s, 6),
            "started_utc": started_utc or now,
            "finished_utc": finished_utc or now,
            "error": error,
        }
        if extra:
            rec.update(extra)
        return rec

    def _default_execute_dag_node(node: DagNode, node_out_dir: Path) -> Dict[str, Any]:
        injected_fail = node.id in fail_targets
        if injected_fail:
            return {"exit_code": 1, "error": f"injected failure for {node.id} (--fail-step)"}

        # Wave 4 bundle_scorecard is handled natively after node completion.
        if node.id == "bundle_scorecard":
            return {"exit_code": 0, "error": None, "native_bundle": True}

        if mode == "mock-rig":
            if mock_step_delay_s > 0.0:
                time.sleep(mock_step_delay_s)
            meta = {
                "node_id": node.id,
                "phase": node.phase,
                "resources": list(node.resources),
                "perf_sensitive": node.perf_sensitive,
                "mode": "mock-rig",
                "timestamp_utc": utc_now_iso(),
            }
            (node_out_dir / "run_meta.json").write_text(
                json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            return {"exit_code": 0, "error": None}

        # Live execution path
        log_path = node_out_dir / "output.log"
        if node.is_cpu_only():
            with log_path.open("w", encoding="utf-8") as log_fh:
                proc = subprocess.Popen(
                    list(node.cmd),
                    cwd=str(REPO_ROOT),
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )
                if not node.perf_sensitive:
                    controller.register_cpu_worker(node.id, proc.pid)
                try:
                    rc = proc.wait(timeout=node.timeout_sec)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    return {"exit_code": 124, "error": f"timed out after {node.timeout_sec}s"}
                finally:
                    if not node.perf_sensitive:
                        controller.unregister_cpu_worker(node.id)
            return {
                "exit_code": rc,
                "error": None if rc == 0 else f"command exited with code {rc}",
            }

        # GPU-tagged node routes through rig_run
        assigned_cards = node.card_indices()
        rig_argv: List[str] = [
            "--cards",
            ",".join(str(c) for c in assigned_cards),
            "--tp",
            str(max(1, len(assigned_cards))),
            "--max-sec",
            str(node.timeout_sec),
            "--out-dir",
            str(node_out_dir),
            "--",
            *node.cmd,
        ]
        try:
            rc, rig_meta = rig_run.execute_run(rig_argv)
            return {
                "exit_code": rc,
                "error": None if rc == 0 else f"rig_run exited with code {rc}",
                "rig_run": rig_meta,
            }
        except ValueError as exc:
            return {"exit_code": 2, "error": str(exc)}

    if dry_run:
        for nid in validation["topo_order"]:
            node = node_by_id[nid]
            if resume and node.id in passed_set:
                completed[node.id] = make_node_record(
                    node,
                    status="skipped",
                    skip_kind="checkpoint_passed",
                    skip_reason="already passed in checkpoint (--resume)",
                )
            else:
                completed[node.id] = make_node_record(node, status="dry-run")
    else:
        pending: List[DagNode] = []
        for node in dag_nodes:
            if resume and node.id in passed_set:
                completed[node.id] = make_node_record(
                    node,
                    status="skipped",
                    skip_kind="checkpoint_passed",
                    skip_reason="already passed in checkpoint (--resume)",
                )
            else:
                pending.append(node)

        cond = threading.Condition()
        running: Set[str] = set()
        locked_resources: Set[str] = set()
        abort_scheduling = False
        max_workers = max(1, len(pool))

        def _run_dag_worker(node: DagNode) -> None:
            nonlocal abort_scheduling
            node_out_dir = resolved_out_dir / "dag_nodes" / node.id
            node_out_dir.mkdir(parents=True, exist_ok=True)
            started_utc = utc_now_iso()
            t0 = time.monotonic()
            start_off = t0 - t_sched_start
            exit_code = 0
            error_msg: Optional[str] = None
            extra: Dict[str, Any] = {}

            try:
                cm = controller.perf_window(node.id) if node.perf_sensitive else contextlib.nullcontext()
                with cm:
                    if node_runner is not None:
                        result = node_runner(node, node_out_dir, controller)
                    else:
                        result = _default_execute_dag_node(node, node_out_dir)
                exit_code = int(result.get("exit_code", 0))
                error_msg = result.get("error")
                for k, v in result.items():
                    if k not in ("exit_code", "error"):
                        extra[k] = v
            except Exception as exc:
                exit_code = 1
                error_msg = f"unhandled exception in {node.id}: {exc}"

            t1 = time.monotonic()
            end_off = t1 - t_sched_start
            finished_utc = utc_now_iso()
            status = "passed" if exit_code == 0 else "failed"
            rec = make_node_record(
                node,
                status=status,
                exit_code=exit_code,
                start_offset_s=start_off,
                end_offset_s=end_off,
                elapsed_s=t1 - t0,
                started_utc=started_utc,
                finished_utc=finished_utc,
                error=error_msg,
                extra=extra,
            )
            persist_node_checkpoint(rec)

            with cond:
                completed[node.id] = rec
                running.discard(node.id)
                for res in node.resources:
                    locked_resources.discard(res)
                if status == "failed" and not continue_on_error:
                    abort_scheduling = True
                cond.notify_all()

        try:
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ultra-dag") as executor:
                while True:
                    with cond:
                        # Skip pending nodes whose dependencies failed or when aborting
                        still_pending: List[DagNode] = []
                        for node in pending:
                            failed_dep = next(
                                (
                                    d
                                    for d in node.deps
                                    if d in completed
                                    and completed[d]["status"] in ("failed",)
                                    or (
                                        d in completed
                                        and completed[d]["status"] == "skipped"
                                        and completed[d]["skip_kind"] in ("dependency_failed", "aborted_on_error")
                                    )
                                ),
                                None,
                            )
                            if failed_dep is not None:
                                completed[node.id] = make_node_record(
                                    node,
                                    status="skipped",
                                    skip_kind="dependency_failed",
                                    skip_reason=f"skipped because dependency {failed_dep} failed",
                                )
                            elif abort_scheduling:
                                completed[node.id] = make_node_record(
                                    node,
                                    status="skipped",
                                    skip_kind="aborted_on_error",
                                    skip_reason="skipped after earlier DAG node failure",
                                )
                            else:
                                still_pending.append(node)
                        pending = still_pending

                        if not pending and not running:
                            break

                        launched_any = False
                        next_pending: List[DagNode] = []
                        for node in pending:
                            deps_ok = all(
                                d in completed
                                and (
                                    completed[d]["status"] == "passed"
                                    or (
                                        completed[d]["status"] == "skipped"
                                        and completed[d]["skip_kind"] == "checkpoint_passed"
                                    )
                                )
                                for d in node.deps
                            )
                            if deps_ok and set(node.resources).isdisjoint(locked_resources):
                                for res in node.resources:
                                    locked_resources.add(res)
                                running.add(node.id)
                                executor.submit(_run_dag_worker, node)
                                launched_any = True
                            else:
                                next_pending.append(node)
                        pending = next_pending

                        if not launched_any:
                            if not running and pending:
                                raise RuntimeError(
                                    f"DAG scheduler deadlock: pending={[n.id for n in pending]}"
                                )
                            cond.wait(timeout=0.5)
        finally:
            controller.resume_all("scheduler_exit")

    wall_clock_s = round(time.monotonic() - t_sched_start, 6)
    ordered_nodes = [completed[nid] for nid in validation["topo_order"] if nid in completed]

    # Build Phase A/B/C/D matrix
    phases_matrix: Dict[str, Dict[str, Any]] = {}
    for ph in STAGE_ORDER:
        ph_nodes = [r for r in ordered_nodes if ph in r["phases"]]
        passed_n = sum(1 for r in ph_nodes if r["status"] == "passed")
        failed_n = sum(1 for r in ph_nodes if r["status"] == "failed")
        skipped_n = sum(1 for r in ph_nodes if r["status"] == "skipped")
        dry_n = sum(1 for r in ph_nodes if r["status"] == "dry-run")
        if failed_n > 0:
            ph_status = "fail"
        elif dry_n > 0 and passed_n == 0:
            ph_status = "dry-run"
        elif passed_n > 0:
            ph_status = "pass"
        elif skipped_n > 0:
            ph_status = "skip"
        else:
            ph_status = "skip"
        phases_matrix[ph] = {
            "release_tag": STAGE_RELEASES[ph],
            "status": ph_status,
            "total": len(ph_nodes),
            "passed": passed_n,
            "failed": failed_n,
            "skipped": skipped_n,
            "dry_run": dry_n,
            "nodes": [r["id"] for r in ph_nodes],
            "elapsed_s": round(sum(r["elapsed_s"] for r in ph_nodes), 6),
        }

    # Build resource utilization map
    resource_util: Dict[str, Dict[str, Any]] = {}
    for res in sorted(pool):
        res_nodes = [r for r in ordered_nodes if res in r["resources"] and r["status"] in ("passed", "failed")]
        busy_s = round(sum(r["elapsed_s"] for r in res_nodes), 6)
        util_pct = round((busy_s / wall_clock_s) * 100.0, 2) if wall_clock_s > 0 else 0.0
        resource_util[res] = {
            "busy_s": busy_s,
            "utilization_pct": util_pct,
            "nodes": [r["id"] for r in res_nodes],
        }

    passed_count = sum(1 for r in ordered_nodes if r["status"] == "passed")
    failed_count = sum(1 for r in ordered_nodes if r["status"] == "failed")
    skipped_count = sum(1 for r in ordered_nodes if r["status"] == "skipped")
    dry_run_count = sum(1 for r in ordered_nodes if r["status"] == "dry-run")
    ckpt_skipped_count = sum(
        1 for r in ordered_nodes if r["status"] == "skipped" and r["skip_kind"] == "checkpoint_passed"
    )

    scorecard: Dict[str, Any] = {
        "schema": SCORECARD_SCHEMA,
        "profile": "30min-dag",
        "mode": mode,
        "created_utc": utc_now_iso(),
        "git_sha": rig_run.get_git_sha(REPO_ROOT),
        "ok": failed_count == 0,
        "full_model_loads": validation["full_model_loads"],
        "max_full_model_loads": validation["max_full_model_loads"],
        "critical_path_est_s": validation["critical_path_est_s"],
        "wall_clock_s": wall_clock_s,
        "phases": phases_matrix,
        "resource_utilization": resource_util,
        "perf_window_events": controller.events,
        "nodes": ordered_nodes,
    }

    report: Dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "profile": "30min-dag",
        "created_utc": utc_now_iso(),
        "mode": mode,
        "git_sha": rig_run.get_git_sha(REPO_ROOT),
        "from_stage": "A",
        "to_stage": "D",
        "parallel_cards": card_list,
        "resource_pool": sorted(pool),
        "resumed": bool(resume),
        "checkpoint_path": str(effective_ckpt),
        "out_dir": str(resolved_out_dir),
        "validation": validation,
        "summary": {
            "ok": failed_count == 0,
            "total_steps": len(ordered_nodes),
            "passed_count": passed_count,
            "skipped_count": skipped_count,
            "blocked_hw_win_skipped_count": 0,
            "checkpoint_skipped_count": ckpt_skipped_count,
            "failed_count": failed_count,
            "dry_run_count": dry_run_count,
            "total_elapsed_s": wall_clock_s,
            "stages": phases_matrix,
        },
        "failures": [
            {
                "step_id": r["id"],
                "stage": r["phase"],
                "error": r["error"],
            }
            for r in ordered_nodes
            if r["status"] == "failed"
        ],
        "steps": ordered_nodes,
        "scorecard": scorecard,
    }

    triage_md = render_dag_triage_markdown(report, scorecard)
    bundle_info = generate_proof_bundle(resolved_out_dir, scorecard, triage_md)
    report["proof_bundle"] = bundle_info

    atomic_write_json(resolved_out_dir / "ultra_triage_report.json", report)
    _atomic_write_text(resolved_out_dir / "ultra_triage_report.md", triage_md)

    return (0 if failed_count == 0 else 1), report


def run_self_test() -> int:
    """Built-in CPU-only self-test verifying dry-run, ledger skips, parallel mock, fail->resume, and 30min-dag."""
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

        # 3. 30min-dag dry-run + mock-rig + proof-bundle verification
        rc_dag_dry, rep_dag_dry = run_dag_orchestrator(
            cards=[0, 1, 2],
            dry_run=True,
            out_dir=root / "dag_dry",
        )
        assert rc_dag_dry == 0, f"30min-dag dry-run failed: {rc_dag_dry}"
        assert rep_dag_dry["scorecard"]["full_model_loads"] == 2
        ok_b, b_errs = verify_proof_bundle(root / "dag_dry" / "proof-bundle")
        assert ok_b, f"proof bundle verification failed: {b_errs}"

        rc_dag_mock, rep_dag_mock = run_dag_orchestrator(
            cards=[0, 1, 2],
            mock_rig=True,
            out_dir=root / "dag_mock",
            state_dir=root / "dag_state",
            mock_step_delay_s=0.002,
        )
        assert rc_dag_mock == 0, f"30min-dag mock-rig failed: {rc_dag_mock}"
        assert rep_dag_mock["summary"]["passed_count"] == 10
        ok_b2, b_errs2 = verify_proof_bundle(root / "dag_mock" / "proof-bundle")
        assert ok_b2, f"mock proof bundle verification failed: {b_errs2}"

    print("ultra_e2e_a_to_d self-test: PASS")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ultra_e2e_a_to_d.py",
        description="Progressive Resumable A->D Full-Stack Ultra-Test Orchestrator.",
    )
    parser.add_argument(
        "--profile",
        default="standard",
        choices=PROFILE_CHOICES,
        help="Execution profile: 'standard' (stage-by-stage, default) or '30min-dag' (overlapped 4-track DAG).",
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
        help="Checkpoint JSON path (defaults to <out-dir>/ultra_checkpoint.json or <state-dir>/dag_checkpoint.json).",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const=_RESUME_FLAG_SENTINEL,
        default=None,
        metavar="STATE_DIR",
        help="Resume from checkpoint (or optional <state_dir> for atomic JSON checkpointing), skipping already-passed nodes.",
    )
    parser.add_argument(
        "--cards",
        default=None,
        help="Comma-separated GPU card indices for --profile 30min-dag resource pool (default: 0,1,2).",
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
        help="Inject failure on a specific step/node ID or ticket (repeatable; for fix->resume testing).",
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
        help="Output directory for ultra_triage_report.{json,md}, proof-bundle/, and step logs.",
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

    resume_enabled = args.resume is not None
    resume_state_dir: Optional[Path] = None
    if resume_enabled and args.resume != _RESUME_FLAG_SENTINEL:
        resume_state_dir = Path(args.resume)

    try:
        if args.profile == "30min-dag":
            raw_cards = args.cards if args.cards is not None else "0,1,2"
            dag_cards = rig_run.parse_cards(raw_cards)
            rc, report = run_dag_orchestrator(
                cards=dag_cards,
                out_dir=args.out_dir,
                checkpoint_path=args.checkpoint,
                state_dir=resume_state_dir,
                resume=resume_enabled,
                dry_run=args.dry_run,
                mock_rig=args.mock_rig,
                fail_nodes=args.fail_step,
                continue_on_error=args.continue_on_error,
                mock_step_delay_s=args.mock_step_delay,
            )
        else:
            raw_cards = args.cards if args.cards is not None else args.parallel_cards
            cards = rig_run.parse_cards(raw_cards)
            if not cards:
                cards = [0]
            ckpt_path = args.checkpoint
            if ckpt_path is None and resume_state_dir is not None:
                if resume_state_dir.suffix == ".json" or resume_state_dir.is_file():
                    ckpt_path = resume_state_dir
                else:
                    ckpt_path = resume_state_dir / "ultra_checkpoint.json"
            rc, report = run_orchestrator(
                from_stage=args.from_stage,
                to_stage=args.to_stage,
                checkpoint_path=ckpt_path,
                resume=resume_enabled,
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
        profile_tag = report.get("profile", "standard")
        print(
            f"ultra_e2e_a_to_d: {report['mode']} "
            f"[{profile_tag}:{report['from_stage']}->{report['to_stage']}] "
            f"{'PASS' if s['ok'] else 'FAIL'} "
            f"(passed={s['passed_count']}, skipped={s['skipped_count']}, "
            f"failed={s['failed_count']}, dry_run={s['dry_run_count']}, "
            f"elapsed={s['total_elapsed_s']:.3f}s, out={report['out_dir']})"
        )
    return rc


if __name__ == "__main__":
    sys.exit(main())
