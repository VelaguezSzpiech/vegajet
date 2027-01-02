#!/usr/bin/env python3
"""playbook.py: cross-model proven win registry and Auto-MRI next-target diff.

Subcommands:
  vj playbook status [ENGINE] [--regime single|swarm|all] [--json]
  vj playbook mark ENGINE WIN_ID --status done|in_progress|ready|na [--note TEXT]
  vj playbook mri-diff BEFORE AFTER [--out NEXT_TARGET.json] [--flow FLOW_DIR]
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_REGISTRY = HERE / "playbooks.json"
CEILING_BAR_MS = 0.50
KNEE_WARN_MS = 0.35


def load_registry(path: Path = DEFAULT_REGISTRY) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_registry(data: dict, path: Path = DEFAULT_REGISTRY) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def pending_for_engine(
    engine: str,
    regime: str = "all",
    registry_path: Path = DEFAULT_REGISTRY,
) -> list[dict]:
    data = load_registry(registry_path)
    out = []
    for win in data.get("wins", []):
        st = win.get("status", {}).get(engine, "ready")
        if st in ("done", "na"):
            continue
        if regime != "all" and regime not in win.get("regimes", []):
            continue
        item = dict(win)
        item["engine_status"] = st
        out.append(item)
    out.sort(key=lambda w: (-float(w.get("expected_gain_ms", 0.0)), w["id"]))
    return out


def _finite_float(val, label: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"invalid boolean for {label}")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"non-finite or negative value for {label}: {val!r}")
    return f


def _extract_timing_dict(obj: dict, name: str) -> dict[str, float | None]:
    if "ms" in obj and obj["ms"] is not None and obj["ms"] != "":
        ms = _finite_float(obj["ms"], f"{name}.ms")
    elif "us" in obj and obj["us"] is not None and obj["us"] != "":
        ms = _finite_float(obj["us"], f"{name}.us") / 1000.0
    else:
        raise ValueError(f"bucket {name!r} missing required 'ms' or 'us' timing field")

    floor: float | None = None
    if "floor_ms" in obj and obj["floor_ms"] is not None and obj["floor_ms"] != "":
        floor = _finite_float(obj["floor_ms"], f"{name}.floor_ms")
    elif "floor_us" in obj and obj["floor_us"] is not None and obj["floor_us"] != "":
        floor = _finite_float(obj["floor_us"], f"{name}.floor_us") / 1000.0
    return {"ms": ms, "floor_ms": floor}


def _load_mri_buckets(path: Path) -> dict[str, dict[str, float | None]]:
    """Parse MRI timing data from JSON or TSV/CSV into {bucket: {ms, floor_ms|None}}."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"empty MRI file: {path}")
    buckets: dict[str, dict[str, float | None]] = {}
    if path.suffix.lower() == ".json" or text.startswith("{") or text.startswith("["):
        raw = json.loads(text)
        if isinstance(raw, dict):
            src = raw.get("buckets", raw)
            if isinstance(src, dict):
                for name, val in src.items():
                    if isinstance(val, dict):
                        buckets[str(name)] = _extract_timing_dict(val, str(name))
                    elif isinstance(val, (int, float)) and not isinstance(val, bool):
                        buckets[str(name)] = {"ms": _finite_float(val, str(name)), "floor_ms": None}
                    else:
                        raise ValueError(f"unsupported bucket value for {name!r}: {val!r}")
            elif isinstance(src, list):
                for row in src:
                    if not isinstance(row, dict):
                        raise ValueError(f"expected object row in MRI list, got {type(row).__name__}")
                    name = str(row.get("bucket") or row.get("name") or row.get("part") or "").strip()
                    if not name:
                        raise ValueError("MRI row missing bucket/name/part")
                    buckets[name] = _extract_timing_dict(row, name)
            else:
                raise ValueError("MRI 'buckets' must be a dict or list")
        elif isinstance(raw, list):
            for row in raw:
                if not isinstance(row, dict):
                    raise ValueError(f"expected object row in MRI list, got {type(row).__name__}")
                name = str(row.get("bucket") or row.get("name") or row.get("part") or "").strip()
                if not name:
                    raise ValueError("MRI row missing bucket/name/part")
                buckets[name] = _extract_timing_dict(row, name)
        else:
            raise ValueError(f"unsupported MRI JSON root: {type(raw).__name__}")
    else:
        lines = text.splitlines()
        delim = "\t" if "\t" in lines[0] else ","
        reader = csv.DictReader(lines, delimiter=delim)
        fields = set(reader.fieldnames or [])
        if not (fields & {"ms", "us"}):
            raise ValueError(f"MRI table {path} missing required 'ms' or 'us' column (found: {sorted(fields)})")
        for row in reader:
            name = (row.get("bucket") or row.get("name") or row.get("part") or "").strip()
            if not name:
                continue
            buckets[name] = _extract_timing_dict(row, name)

    if not buckets:
        raise ValueError(f"no MRI buckets found in {path}")
    return buckets


def compute_mri_diff(before_path: Path, after_path: Path) -> dict:
    before = _load_mri_buckets(before_path)
    after = _load_mri_buckets(after_path)
    all_names = sorted(set(before) | set(after))
    rows = []
    before_total = 0.0
    after_total = 0.0
    for name in all_names:
        b_entry = before.get(name)
        a_entry = after.get(name)
        b_ms = float(b_entry["ms"]) if b_entry is not None else 0.0
        a_ms = float(a_entry["ms"]) if a_entry is not None else 0.0
        a_floor = a_entry["floor_ms"] if a_entry is not None else None
        b_floor = b_entry["floor_ms"] if b_entry is not None else None
        floor_ms = float(a_floor if a_floor is not None else (b_floor if b_floor is not None else 0.0))
        gap_ms = max(0.0, a_ms - floor_ms)
        delta_ms = a_ms - b_ms
        before_total += b_ms
        after_total += a_ms
        rows.append({
            "bucket": name,
            "before_ms": round(b_ms, 4),
            "after_ms": round(a_ms, 4),
            "delta_ms": round(delta_ms, 4),
            "floor_ms": round(floor_ms, 4),
            "gap_ms": round(gap_ms, 4),
            "actionable": gap_ms >= CEILING_BAR_MS,
            "knee_only": 0.0 < gap_ms < KNEE_WARN_MS,
        })
    rows.sort(key=lambda r: (-r["gap_ms"], -r["after_ms"], r["bucket"]))
    top = rows[0]
    actionable = [r for r in rows if r["actionable"]]
    if actionable:
        recommendation = (
            f"target {actionable[0]['bucket']} "
            f"(gap {actionable[0]['gap_ms']:.2f} ms vs floor; after={actionable[0]['after_ms']:.2f} ms)"
        )
    elif top["gap_ms"] >= KNEE_WARN_MS:
        recommendation = (
            f"marginal target {top['bucket']} (gap {top['gap_ms']:.2f} ms < 0.50 ms bar); "
            "prefer architectural lever (TorchSpec QAT / Quest 2-stage / INT8 BAR0)"
        )
    else:
        recommendation = (
            "all buckets at diminishing-returns knee (< 0.35 ms gap): "
            "stop micro-tweaks and attack speculative numerator, 1M indexer, or PCIe exchange"
        )
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "before_file": str(before_path),
        "after_file": str(after_path),
        "before_total_ms": round(before_total, 4),
        "after_total_ms": round(after_total, 4),
        "saved_ms": round(before_total - after_total, 4),
        "top_target": top,
        "actionable_count": len(actionable),
        "recommendation": recommendation,
        "buckets": rows,
    }


def cmd_status(args: argparse.Namespace) -> int:
    reg_path = Path(args.registry)
    data = load_registry(reg_path)
    if args.engine:
        pending = pending_for_engine(args.engine, args.regime, reg_path)
        if args.json:
            print(json.dumps({"engine": args.engine, "pending": pending}, indent=2))
            return 0
        if not pending:
            print(f"{args.engine}: all applicable fleet playbooks applied or N/A")
            return 0
        print(f"Unapplied fleet playbooks for {args.engine} (regime={args.regime}, ranked by expected gain):")
        for w in pending:
            print(
                f"  - [{w['engine_status']:11s}] {w['id']:22s} (~{w['expected_gain_ms']:.1f} ms) "
                f"{w['title']} | {w['module']} ({w['switch_hint']})"
            )
        return 0

    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    print(f"VegaJet Fleet Playbook Registry ({len(data.get('wins', []))} proven wins):")
    for w in data.get("wins", []):
        st = " ".join(f"{k}={v}" for k, v in sorted(w.get("status", {}).items()))
        print(f"  {w['id']:22s} ~{w['expected_gain_ms']:3.1f} ms | {st}")
    return 0


def cmd_mark(args: argparse.Namespace) -> int:
    reg_path = Path(args.registry)
    lock_path = reg_path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        data = load_registry(reg_path)
        for w in data.get("wins", []):
            if w["id"] == args.win_id:
                w.setdefault("status", {})[args.engine] = args.status
                if args.note:
                    w.setdefault("notes", {})[args.engine] = args.note
                data["updated"] = time.strftime("%Y-%m-%d")
                save_registry(data, reg_path)
                print(f"marked {args.engine}:{args.win_id} -> {args.status}")
                return 0
    print(f"unknown win_id: {args.win_id}", file=sys.stderr)
    return 2


def cmd_mri_diff(args: argparse.Namespace) -> int:
    try:
        report = compute_mri_diff(Path(args.before), Path(args.after))
    except (OSError, ValueError) as exc:
        print(f"mri-diff error: {exc}", file=sys.stderr)
        return 2
    out_paths: list[Path] = []
    if args.out:
        out_paths.append(Path(args.out))
    if args.flow:
        out_paths.append(Path(args.flow) / "next_target.json")
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps(report, indent=2) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, p)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(
        f"MRI diff: {report['before_total_ms']:.2f} ms -> {report['after_total_ms']:.2f} ms "
        f"(saved {report['saved_ms']:+.2f} ms)"
    )
    for b in report["buckets"][:6]:
        flag = "ACT" if b["actionable"] else ("KNEE" if b["knee_only"] else "LOW")
        print(
            f"  [{flag:4s}] {b['bucket']:24s} {b['before_ms']:6.2f} -> {b['after_ms']:6.2f} ms "
            f"(delta {b['delta_ms']:+6.2f}, floor {b['floor_ms']:5.2f}, gap {b['gap_ms']:5.2f})"
        )
    print("Next target:", report["recommendation"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registry", default=str(DEFAULT_REGISTRY), help="Path to playbooks.json")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("status", help="Show unapplied fleet playbooks for an engine")
    s.add_argument("engine", nargs="?", help="Engine key (hy41|ds41|qwen4|nano)")
    s.add_argument("--regime", choices=["single", "swarm", "all"], default="all")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_status)

    m = sub.add_parser("mark", help="Mark a fleet playbook status for an engine")
    m.add_argument("engine")
    m.add_argument("win_id")
    m.add_argument("--status", choices=["done", "in_progress", "ready", "na"], required=True)
    m.add_argument("--note", default="")
    m.set_defaults(func=cmd_mark)

    d = sub.add_parser("mri-diff", help="Diff before/after MRI timings and emit next_target.json")
    d.add_argument("before", help="Before MRI JSON/TSV/CSV")
    d.add_argument("after", help="After MRI JSON/TSV/CSV")
    d.add_argument("--out", help="Write next_target JSON here")
    d.add_argument("--flow", help="Also write <flow>/next_target.json for climb.py status")
    d.add_argument("--json", action="store_true")
    d.set_defaults(func=cmd_mri_diff)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
