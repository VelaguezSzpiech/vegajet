#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Assess Turbo CPU forward logit traces and greedy recall outputs against B/cpukl gates.

Usage:
    python3 -B assess.py RESULTS_DIR

Evaluates caps 0, 50, 80, 100 (permille):
  - Full-vocab logit traces {cap}.f32 (4 streams x 160 tokens = 640 positions)
    * CPU cap 0 vs GPU reference (B/bench/249984-exact-scalar-d4.f32)
    * Candidate caps (50, 80, 100) vs BOTH GPU reference and CPU cap 0
    * Gate: >= 630/640 top-1 agreement and mean_KL <= 0.005
  - Greedy recall files facts249984.{cap}.json and facts1047552.{cap}.json
    * List of generated token ID lists in lane order (lanes 1..4)
    * Decoded via P/tools/m5n/fast_report.py Tekken and checked against B/pi-fixture/manifest.json
    * Gate: all facts (3/3) present in every copy

Missing or incomplete inputs are reported honestly with no extrapolated claims.
Exit code: 0 only when all requested caps are complete and pass all logit and recall gates; 1 otherwise.
"""
import sys

sys.dont_write_bytecode = True

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

TOOLS_DIR = Path("/srv/dev/projects/m5n-fast/tools/m5n")
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from fast_report import TOKENIZER, Tekken, answer_parts  # noqa: E402
from teacher_gate import passes_teacher, trace as tg_trace  # noqa: E402

DEFAULT_CAPS = (0, 50, 80, 100)
RECALL_CONTEXTS = (249984, 1047552)
LANES = 4
STEPS_PER_LANE = 160
TOTAL_POSITIONS = LANES * STEPS_PER_LANE  # 640
VOCAB = 262144
MIN_TOP1 = 630
MAX_MEAN_KL = 0.005
FACT_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")

TRACE_DTYPE = np.dtype([("lane", "<i4"), ("step", "<i4"), ("scores", "<f4", (VOCAB,))])
RECORD_BYTES = TRACE_DTYPE.itemsize
FULL_BYTES = TOTAL_POSITIONS * RECORD_BYTES

DEFAULT_GPU_REF = Path("/srv/dev-bulk/builds/m5n/fast/bench/249984-exact-scalar-d4.f32")
DEFAULT_MANIFEST = Path("/srv/dev-bulk/builds/m5n/fast/pi-fixture/manifest.json")
DEFAULT_TOKENIZER = Path(TOKENIZER)


@dataclass
class TraceData:
    path: Path
    status: str  # missing | complete | incomplete | invalid
    reason: str = ""
    records: int = 0
    trailing_bytes: int = 0
    stream_counts: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    scores: Any = None
    order: np.ndarray | None = None


def load_trace(path: Path) -> TraceData:
    if not path.exists():
        return TraceData(path=path, status="missing", reason="file not found")
    if not path.is_file():
        return TraceData(path=path, status="invalid", reason="not a regular file")

    size = path.stat().st_size
    n_records = size // RECORD_BYTES
    trailing = size % RECORD_BYTES

    if size > FULL_BYTES or (n_records == TOTAL_POSITIONS and trailing != 0):
        return TraceData(
            path=path,
            status="invalid",
            reason=f"size {size} exceeds full trace {FULL_BYTES}",
            records=n_records,
            trailing_bytes=trailing,
        )

    if n_records == 0:
        msg = "0 complete records" + (f" ({trailing} trailing bytes)" if trailing else "")
        return TraceData(
            path=path,
            status="incomplete",
            reason=msg,
            records=0,
            trailing_bytes=trailing,
        )

    if n_records == TOTAL_POSITIONS and trailing == 0:
        try:
            scores, raw_order = tg_trace(str(path), LANES)
        except (ValueError, OSError) as exc:
            return TraceData(
                path=path,
                status="invalid",
                reason=str(exc),
                records=n_records,
                trailing_bytes=0,
            )
        return TraceData(
            path=path,
            status="complete",
            records=TOTAL_POSITIONS,
            trailing_bytes=0,
            stream_counts=[STEPS_PER_LANE] * LANES,
            scores=scores,
            order=np.asarray(raw_order, dtype=np.int64),
        )

    # Partial trace: map complete records and validate (lane, step) uniqueness/bounds.
    try:
        mm = np.memmap(path, dtype=TRACE_DTYPE, mode="r", shape=(n_records,))
        lanes = np.asarray(mm["lane"], dtype=np.int64)
        steps = np.asarray(mm["step"], dtype=np.int64)
    except (ValueError, OSError) as exc:
        return TraceData(
            path=path,
            status="invalid",
            reason=str(exc),
            records=n_records,
            trailing_bytes=trailing,
        )

    if (lanes < 0).any() or (lanes >= LANES).any() or (steps < 0).any() or (steps >= STEPS_PER_LANE).any():
        return TraceData(
            path=path,
            status="invalid",
            reason="out-of-range lane or step index",
            records=n_records,
            trailing_bytes=trailing,
        )

    keys = STEPS_PER_LANE * lanes + steps
    if np.unique(keys).size != keys.size:
        return TraceData(
            path=path,
            status="invalid",
            reason="duplicate (lane, step) records",
            records=n_records,
            trailing_bytes=trailing,
        )

    order = np.full(TOTAL_POSITIONS, -1, dtype=np.int64)
    order[keys] = np.arange(n_records, dtype=np.int64)
    counts = [int(np.count_nonzero(lanes == lane)) for lane in range(LANES)]
    msg = f"{n_records}/{TOTAL_POSITIONS} records"
    if trailing:
        msg += f", {trailing} trailing bytes"
    return TraceData(
        path=path,
        status="incomplete",
        reason=msg,
        records=n_records,
        trailing_bytes=trailing,
        stream_counts=counts,
        scores=mm["scores"],
        order=order,
    )


def stream_compare(ref: TraceData, cand: TraceData, batch_size: int = 8) -> dict[str, Any]:
    if ref.status == "missing":
        return {"status": "missing_ref", "gate": "SKIPPED", "reason": f"missing reference {ref.path.name}"}
    if cand.status == "missing":
        return {"status": "missing", "gate": "MISSING", "reason": f"missing {cand.path.name}"}
    if ref.status == "invalid":
        return {"status": "invalid_ref", "gate": "FAIL", "reason": f"invalid reference: {ref.reason}"}
    if cand.status == "invalid":
        return {"status": "invalid", "gate": "FAIL", "reason": f"invalid candidate: {cand.reason}"}
    if ref.records == 0 or cand.records == 0:
        return {
            "status": "incomplete",
            "gate": "INCOMPLETE",
            "compared": 0,
            "reason": f"ref={ref.records}/{TOTAL_POSITIONS}, cand={cand.records}/{TOTAL_POSITIONS}",
        }

    stream_hits = [0] * LANES
    stream_compared = [0] * LANES
    stream_kl_sum = [0.0] * LANES
    stream_peak_kl = [0.0] * LANES
    stream_max_abs = [0.0] * LANES

    for lane in range(LANES):
        base = lane * STEPS_PER_LANE
        ref_idx = ref.order[base : base + STEPS_PER_LANE]
        cand_idx = cand.order[base : base + STEPS_PER_LANE]
        valid = np.flatnonzero((ref_idx >= 0) & (cand_idx >= 0))
        for off in range(0, len(valid), batch_size):
            pos = valid[off : off + batch_size]
            x = ref.scores[ref_idx[pos]]
            y = cand.scores[cand_idx[pos]]
            if not np.isfinite(x).all():
                return {
                    "status": "invalid_ref",
                    "gate": "FAIL",
                    "reason": f"nonfinite logit in reference (lane {lane})",
                }
            if not np.isfinite(y).all():
                return {
                    "status": "invalid",
                    "gate": "FAIL",
                    "reason": f"nonfinite logit in candidate (lane {lane})",
                }

            top = x.argmax(axis=1)
            stream_hits[lane] += int(np.count_nonzero(top == y.argmax(axis=1)))
            stream_compared[lane] += len(pos)

            if np.array_equal(x, y):
                continue

            x64 = x.astype(np.float64)
            y64 = y.astype(np.float64)
            stream_max_abs[lane] = max(stream_max_abs[lane], float(np.abs(x64 - y64).max()))
            for vals in (x64, y64):
                vals -= vals.max(axis=1, keepdims=True)
                vals -= np.log(np.exp(vals).sum(axis=1, keepdims=True))
            kl = np.sum(np.exp(x64) * (x64 - y64), axis=1)
            stream_kl_sum[lane] += float(kl.sum())
            stream_peak_kl[lane] = max(stream_peak_kl[lane], float(kl.max()))

    compared = sum(stream_compared)
    hits = sum(stream_hits)
    total_kl = sum(stream_kl_sum)
    peak_kl = max(stream_peak_kl)
    max_abs = max(stream_max_abs)

    if compared == 0:
        return {
            "status": "incomplete",
            "gate": "INCOMPLETE",
            "compared": 0,
            "reason": "no overlapping (lane, step) positions",
        }

    streams = [
        {
            "lane": lane,
            "compared": stream_compared[lane],
            "top1": stream_hits[lane],
            "mean_kl": (stream_kl_sum[lane] / stream_compared[lane]) if stream_compared[lane] else None,
            "peak_kl": stream_peak_kl[lane] if stream_compared[lane] else None,
            "max_abs": stream_max_abs[lane] if stream_compared[lane] else None,
        }
        for lane in range(LANES)
    ]

    complete = ref.status == "complete" and cand.status == "complete" and compared == TOTAL_POSITIONS
    mean_kl = total_kl / compared
    if complete:
        passed = bool(passes_teacher(hits, mean_kl, turbo=True, fast=True))
        return {
            "status": "complete",
            "gate": "PASS" if passed else "FAIL",
            "compared": compared,
            "top1": hits,
            "mean_kl": mean_kl,
            "peak_kl": peak_kl,
            "max_abs": max_abs,
            "streams": streams,
        }

    cannot_pass = (hits + (TOTAL_POSITIONS - compared) < MIN_TOP1) or (total_kl / TOTAL_POSITIONS > MAX_MEAN_KL)
    return {
        "status": "incomplete",
        "gate": "FAIL" if cannot_pass else "INCOMPLETE",
        "compared": compared,
        "top1": hits,
        "mean_kl": mean_kl,
        "peak_kl": peak_kl,
        "max_abs": max_abs,
        "cannot_pass_full": cannot_pass,
        "reason": f"partial comparison ({compared}/{TOTAL_POSITIONS} positions)",
        "streams": streams,
    }


def assess_recall(path: Path, ctx: int, tok: Tekken, manifest: dict[str, Any]) -> dict[str, Any]:
    lanes_cfg = manifest["checkpoints"][str(ctx)]["lanes"]
    expected_copies = len(lanes_cfg)
    if not path.exists():
        return {"path": str(path), "ctx": ctx, "status": "missing", "gate": "MISSING"}
    if not path.is_file():
        return {
            "path": str(path),
            "ctx": ctx,
            "status": "invalid",
            "gate": "FAIL",
            "reason": "not a regular file",
        }

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {
            "path": str(path),
            "ctx": ctx,
            "status": "invalid",
            "gate": "FAIL",
            "reason": f"invalid JSON: {exc}",
        }

    if not isinstance(raw, list):
        return {
            "path": str(path),
            "ctx": ctx,
            "status": "invalid",
            "gate": "FAIL",
            "reason": f"expected JSON list of token lists, got {type(raw).__name__}",
        }

    n_present = len(raw)
    if n_present == 0:
        return {
            "path": str(path),
            "ctx": ctx,
            "status": "incomplete",
            "gate": "INCOMPLETE",
            "present_copies": 0,
            "expected_copies": expected_copies,
            "lanes": [],
            "reason": f"0/{expected_copies} copies present",
        }

    if n_present > expected_copies:
        return {
            "path": str(path),
            "ctx": ctx,
            "status": "invalid",
            "gate": "FAIL",
            "present_copies": n_present,
            "expected_copies": expected_copies,
            "lanes": [],
            "reason": f"{n_present} copies exceeds manifest {expected_copies} lanes",
        }

    lane_results: list[dict[str, Any]] = []
    for i, ids in enumerate(raw):
        want = [str(item["code"]) for item in lanes_cfg[str(i + 1)]["facts"]]
        if not isinstance(ids, list) or not ids:
            lane_results.append(
                {
                    "lane": i + 1,
                    "status": "invalid",
                    "ok": False,
                    "correct": 0,
                    "expected_count": len(want),
                    "expected": want,
                    "reason": "empty or non-list token sequence",
                }
            )
            continue
        if not all(isinstance(t, int) and not isinstance(t, bool) and 0 <= t < VOCAB for t in ids):
            lane_results.append(
                {
                    "lane": i + 1,
                    "status": "invalid",
                    "ok": False,
                    "correct": 0,
                    "expected_count": len(want),
                    "expected": want,
                    "reason": "invalid token ID (must be int in 0..262143)",
                }
            )
            continue

        thought, visible = answer_parts(tok, ids)
        text = tok.decode(visible)
        codes = FACT_RE.findall(text)
        correct = sum(code in codes for code in want)
        missing_codes = [code for code in want if code not in codes]
        lane_results.append(
            {
                "lane": i + 1,
                "status": "ok",
                "ok": correct == len(want),
                "correct": correct,
                "expected_count": len(want),
                "ordered": want == codes,
                "tokens": len(ids),
                "reasoning": len(thought),
                "visible": len(visible),
                "expected": want,
                "found": codes,
                "missing": missing_codes,
            }
        )

    any_invalid = any(item["status"] == "invalid" for item in lane_results)
    all_present_ok = all(item["ok"] for item in lane_results)

    if any_invalid:
        status, gate = "invalid", "FAIL"
    elif n_present < expected_copies:
        status = "incomplete"
        gate = "FAIL" if not all_present_ok else "INCOMPLETE"
    else:
        status = "complete"
        gate = "PASS" if all_present_ok else "FAIL"

    return {
        "path": str(path),
        "ctx": ctx,
        "status": status,
        "gate": gate,
        "present_copies": n_present,
        "expected_copies": expected_copies,
        "lanes": lane_results,
    }


def format_compare_line(label: str, res: dict[str, Any]) -> str:
    st = res["status"]
    if st == "missing":
        return f"  {label}: MISSING ({res['reason']})"
    if st == "missing_ref":
        return f"  {label}: SKIPPED ({res['reason']})"
    if st in ("invalid", "invalid_ref"):
        return f"  {label}: INVALID [{res['gate']}] ({res['reason']})"
    if res.get("compared", 0) == 0:
        return f"  {label}: INCOMPLETE [0/640] ({res.get('reason', 'no overlap')})"

    compared = res["compared"]
    s_part = ",".join(
        f"{s['top1']}/{s['compared']}" if s["compared"] else "0/0" for s in res["streams"]
    )
    prefix = "present_" if st == "incomplete" else ""
    extra = f" ({res['reason']})" if st == "incomplete" else ""
    return (
        f"  {label}: {res['gate']} "
        f"{prefix}top1={res['top1']}/{compared} "
        f"{prefix}mean_KL={res['mean_kl']:.9g} "
        f"peak_KL={res['peak_kl']:.9g} "
        f"max_abs={res['max_abs']:.9g} "
        f"streams=[{s_part}]{extra}"
    )


def format_recall_line(ctx: int, cap: int, res: dict[str, Any]) -> str:
    name = f"facts{ctx}.{cap}.json"
    st = res["status"]
    if st == "missing":
        return f"  {name}: MISSING"
    if st == "invalid" and not res.get("lanes"):
        return f"  {name}: INVALID [FAIL] ({res['reason']})"
    lanes = res["lanes"]
    copies = f"{res['present_copies']}/{res['expected_copies']}"
    per_copy = ",".join(f"{l['correct']}/{l['expected_count']}" for l in lanes)
    details = []
    for l in lanes:
        if l["status"] == "invalid":
            details.append(f"L{l['lane']}:{l['reason']}")
        elif not l["ok"]:
            details.append(f"L{l['lane']} missing {l['missing']}")
    tail = f" ({'; '.join(details)})" if details else ""
    if st == "incomplete" and not lanes:
        return f"  {name}: INCOMPLETE ({res['reason']})"
    return f"  {name}: {res['gate']} copies={copies} facts=[{per_copy}]{tail}"


def summarize_cap(
    cap: int,
    trace_info: TraceData,
    comp_gpu: dict[str, Any],
    comp_cpu0: dict[str, Any] | None,
    recalls: dict[int, dict[str, Any]],
) -> str:
    all_missing = (
        trace_info.status == "missing"
        and all(r["status"] == "missing" for r in recalls.values())
    )
    if all_missing:
        return "MISSING"

    gates = [comp_gpu["gate"]]
    if comp_cpu0 is not None:
        gates.append(comp_cpu0["gate"])
    gates.extend(r["gate"] for r in recalls.values())

    if "FAIL" in gates:
        return "FAIL"
    if any(g in ("MISSING", "INCOMPLETE", "SKIPPED") for g in gates):
        return "INCOMPLETE"
    return "PASS"


def assess(
    results_dir: Path,
    gpu_ref_path: Path,
    manifest_path: Path,
    tokenizer_path: Path,
    caps: tuple[int, ...],
) -> tuple[int, dict[str, Any], list[str]]:
    if not results_dir.is_dir():
        raise FileNotFoundError(f"results directory does not exist: {results_dir}")
    if not gpu_ref_path.is_file():
        raise FileNotFoundError(f"GPU reference trace not found: {gpu_ref_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer_path}")

    gpu_ref = load_trace(gpu_ref_path)
    if gpu_ref.status != "complete":
        raise ValueError(f"GPU reference trace invalid or incomplete: {gpu_ref_path} ({gpu_ref.reason})")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tok = Tekken(str(tokenizer_path))

    traces = {cap: load_trace(results_dir / f"{cap}.f32") for cap in caps}
    cpu0 = traces[0] if 0 in traces else load_trace(results_dir / "0.f32")

    comp_gpu: dict[int, dict[str, Any]] = {}
    comp_cpu0: dict[int, dict[str, Any]] = {}
    for cap in caps:
        comp_gpu[cap] = stream_compare(gpu_ref, traces[cap])
        if cap != 0:
            if traces[cap].status == "missing":
                comp_cpu0[cap] = {
                    "status": "missing",
                    "gate": "MISSING",
                    "reason": f"missing {traces[cap].path.name}",
                }
            elif cpu0.status == "missing":
                comp_cpu0[cap] = {
                    "status": "missing_ref",
                    "gate": "SKIPPED",
                    "reason": "missing CPU cap 0 trace 0.f32",
                }
            else:
                comp_cpu0[cap] = stream_compare(cpu0, traces[cap])

    recalls: dict[int, dict[int, dict[str, Any]]] = {}
    for cap in caps:
        recalls[cap] = {
            ctx: assess_recall(results_dir / f"facts{ctx}.{cap}.json", ctx, tok, manifest)
            for ctx in RECALL_CONTEXTS
        }

    cap_status = {
        cap: summarize_cap(cap, traces[cap], comp_gpu[cap], comp_cpu0.get(cap), recalls[cap])
        for cap in caps
    }

    lines = [
        f"RESULTS_DIR: {results_dir}",
        f"GPU_REF:     {gpu_ref_path}",
        f"MANIFEST:    {manifest_path}",
        f"GATES:       logit >= {MIN_TOP1}/{TOTAL_POSITIONS} and mean_KL <= {MAX_MEAN_KL}; recall = all facts (3/3) per copy (4 copies)",
        "",
        "[Trace Inventory]",
    ]
    for cap in caps:
        t = traces[cap]
        if t.status == "missing":
            lines.append(f"  {cap}.f32: MISSING")
        elif t.status == "complete":
            lines.append(f"  {cap}.f32: COMPLETE 640/640 streams={t.stream_counts}")
        else:
            lines.append(f"  {cap}.f32: {t.status.upper()} ({t.reason}) streams={t.stream_counts}")

    lines.extend(["", "[Logit Gates (630/640, KL<=0.005)]"])
    for cap in caps:
        lines.append(format_compare_line(f"cap={cap} vs gpu_ref", comp_gpu[cap]))
        if cap != 0:
            lines.append(format_compare_line(f"cap={cap} vs cpu_cap0", comp_cpu0[cap]))

    lines.extend(["", "[Factual Recall Gates (all facts per copy)]"])
    for cap in caps:
        for ctx in RECALL_CONTEXTS:
            lines.append(format_recall_line(ctx, cap, recalls[cap][ctx]))

    lines.extend(["", "[Cap Summary]"])
    for cap in caps:
        lines.append(f"  cap={cap}: {cap_status[cap]}")

    if all(v == "PASS" for v in cap_status.values()):
        overall = "PASS"
        exit_code = 0
    elif any(v == "FAIL" for v in cap_status.values()):
        overall = "FAIL"
        exit_code = 1
    elif all(v == "MISSING" for v in cap_status.values()):
        overall = "MISSING"
        exit_code = 1
    else:
        overall = "INCOMPLETE"
        exit_code = 1
    lines.append(f"OVERALL: {overall}")

    report = {
        "results_dir": str(results_dir),
        "gpu_ref": str(gpu_ref_path),
        "manifest": str(manifest_path),
        "gates": {"min_top1": MIN_TOP1, "total_positions": TOTAL_POSITIONS, "max_mean_kl": MAX_MEAN_KL},
        "caps": {
            str(cap): {
                "status": cap_status[cap],
                "trace": {
                    "path": str(traces[cap].path),
                    "status": traces[cap].status,
                    "records": traces[cap].records,
                    "trailing_bytes": traces[cap].trailing_bytes,
                    "stream_counts": traces[cap].stream_counts,
                    "reason": traces[cap].reason,
                },
                "vs_gpu_ref": comp_gpu[cap],
                "vs_cpu_cap0": comp_cpu0.get(cap),
                "recall": {str(ctx): recalls[cap][ctx] for ctx in RECALL_CONTEXTS},
            }
            for cap in caps
        },
        "overall": overall,
    }
    return exit_code, report, lines


def parse_caps(text: str) -> tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in text.split(",") if x.strip())
    if not vals:
        raise argparse.ArgumentTypeError("caps list cannot be empty")
    return vals


def main() -> int:
    parser = argparse.ArgumentParser(description="Assess Turbo CPU forward outputs and factual recall gates.")
    parser.add_argument("results_dir", type=Path, help="Directory containing {cap}.f32 and facts*.{cap}.json")
    parser.add_argument("--gpu-ref", type=Path, default=DEFAULT_GPU_REF, help="Path to GPU reference .f32 trace")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to pi-fixture manifest.json")
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER, help="Path to tekken.json")
    parser.add_argument("--caps", type=parse_caps, default=DEFAULT_CAPS, help="Comma-separated permille caps (default: 0,50,80,100)")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write JSON summary")
    args = parser.parse_args()

    try:
        rc, report, lines = assess(args.results_dir, args.gpu_ref, args.manifest, args.tokenizer, args.caps)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print("\n".join(lines))
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
