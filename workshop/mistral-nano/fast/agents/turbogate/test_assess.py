#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Offline CPU verification tests for assess.py using existing precomputed references only."""
import sys

sys.dont_write_bytecode = True

import json
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np

HERE = Path(__file__).resolve().parent
TMP = HERE / "tmp"
BENCH = Path("/srv/dev-bulk/builds/m5n/fast/bench")
TOOLS = Path("/srv/dev/projects/m5n-fast/tools/m5n")

if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import assess  # noqa: E402
from fast_report import parse  # noqa: E402
from teacher_gate import compare as tg_compare, trace as tg_trace  # noqa: E402


def extract_recall_lanes(log_path: Path, variant: str, name: str, c: int) -> list[list[int]]:
    for arm in parse(log_path):
        if arm["variant"] == variant and arm["op"] == "recall" and arm["name"] == name and arm["c"] == c:
            return [arm["results"][i]["ids"] for i in range(c)]
    raise RuntimeError(f"missing recall arm {variant} {name} c={c} in {log_path}")


def link_or_slice(src: Path, dst: Path, n_records: int | None = None, trailing_bytes: int = 0) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if n_records is None and trailing_bytes == 0:
        dst.symlink_to(src)
        return
    nbytes = (n_records or 0) * assess.RECORD_BYTES + trailing_bytes
    with src.open("rb") as fin, dst.open("wb") as fout:
        remaining = nbytes
        while remaining > 0:
            chunk = fin.read(min(remaining, 8 * 1024 * 1024))
            if not chunk:
                break
            fout.write(chunk)
            remaining -= len(chunk)


def run_cli(results_dir: Path, json_out: Path | None = None) -> tuple[int, str, dict | None]:
    cmd = [sys.executable, "-B", str(HERE / "assess.py"), str(results_dir)]
    if json_out is not None:
        cmd.extend(["--json", str(json_out)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    data = json.loads(json_out.read_text(encoding="utf-8")) if json_out and json_out.exists() else None
    return proc.returncode, proc.stdout + proc.stderr, data


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)

    # Extract real precomputed recall token ID lists from B/jointD5.log and B/controls.log.
    joint_d5 = Path("/srv/dev-bulk/builds/m5n/fast/jointD5.log")
    controls = Path("/srv/dev-bulk/builds/m5n/fast/controls.log")
    facts_250k_pass = extract_recall_lanes(joint_d5, "facts/copy", "facts249984", 4)
    facts_250k_fail = extract_recall_lanes(controls, "index/current", "facts249984", 4)
    facts_1m_pass = extract_recall_lanes(joint_d5, "oracle/copy", "facts1047552", 4)
    facts_1m_fail = extract_recall_lanes(joint_d5, "facts/copy", "facts1047552", 4)
    facts_1m_c2 = extract_recall_lanes(joint_d5, "facts/copy", "facts1047552", 2)

    gpu_ref_path = BENCH / "249984-exact-scalar-d4.f32"
    exact_batch_path = BENCH / "249984-exact-batch-d4.f32"
    diff_scalar_path = BENCH / "249984-diff-scalar-d4.f32"
    control_path = BENCH / "249984-control.f32"

    # 1. Exact parity check against teacher_gate.compare on precomputed references.
    print("[Test 1] Parity check vs teacher_gate.compare")
    tg_ref = tg_trace(str(gpu_ref_path), 4)
    ref_top = np.empty(640, dtype=np.int32)
    for p in range(0, 640, 64):
        ref_top[p : p + 64] = tg_ref[0][tg_ref[1][p : p + 64]].argmax(axis=1)
    a_ref = assess.load_trace(gpu_ref_path)
    for path in (exact_batch_path, diff_scalar_path, control_path):
        tg_hits, tg_mean, tg_peak, tg_diff = tg_compare(tg_ref, tg_trace(str(path), 4), ref_top)
        res = assess.stream_compare(a_ref, assess.load_trace(path))
        assert res["status"] == "complete"
        assert res["top1"] == tg_hits, (path.name, res["top1"], tg_hits)
        assert abs(res["mean_kl"] - tg_mean) < 1e-15, (path.name, res["mean_kl"], tg_mean)
        assert abs(res["peak_kl"] - tg_peak) < 1e-15, (path.name, res["peak_kl"], tg_peak)
        assert abs(res["max_abs"] - tg_diff) < 1e-15, (path.name, res["max_abs"], tg_diff)
        print(f"  parity OK {path.name}: top1={tg_hits}/640 mean_KL={tg_mean:.9g} gate={res['gate']}")

    # 2. Complete passing directory (all 4 caps, all 4 lanes for 249984 & 1047552).
    print("[Test 2] Complete PASS directory")
    case_pass = TMP / "case_pass"
    shutil.rmtree(case_pass, ignore_errors=True)
    case_pass.mkdir()
    for cap, src in [(0, gpu_ref_path), (50, exact_batch_path), (80, gpu_ref_path), (100, exact_batch_path)]:
        link_or_slice(src, case_pass / f"{cap}.f32")
        (case_pass / f"facts249984.{cap}.json").write_text(json.dumps(facts_250k_pass), encoding="utf-8")
        (case_pass / f"facts1047552.{cap}.json").write_text(json.dumps(facts_1m_pass), encoding="utf-8")
    rc, out, rep = run_cli(case_pass, TMP / "case_pass.json")
    assert rc == 0, f"expected rc=0, got {rc}\n{out}"
    assert rep["overall"] == "PASS"
    for cap in ("0", "50", "80", "100"):
        assert rep["caps"][cap]["status"] == "PASS"
        assert rep["caps"][cap]["vs_gpu_ref"]["top1"] == 640
        assert rep["caps"][cap]["vs_gpu_ref"]["mean_kl"] == 0.0
    print("  case_pass OK (exit=0, OVERALL: PASS)")

    # 3. Mixed passing/failing/missing directory.
    print("[Test 3] Mixed PASS/FAIL/MISSING directory")
    case_mixed = TMP / "case_mixed"
    shutil.rmtree(case_mixed, ignore_errors=True)
    case_mixed.mkdir()
    for cap, src in [(0, gpu_ref_path), (50, exact_batch_path), (80, diff_scalar_path), (100, control_path)]:
        link_or_slice(src, case_mixed / f"{cap}.f32")
    (case_mixed / "facts249984.0.json").write_text(json.dumps(facts_250k_pass), encoding="utf-8")
    (case_mixed / "facts1047552.0.json").write_text(json.dumps(facts_1m_pass), encoding="utf-8")
    (case_mixed / "facts249984.50.json").write_text(json.dumps(facts_250k_pass), encoding="utf-8")
    (case_mixed / "facts1047552.50.json").write_text(json.dumps(facts_1m_pass), encoding="utf-8")
    (case_mixed / "facts249984.80.json").write_text(json.dumps(facts_250k_fail), encoding="utf-8")
    (case_mixed / "facts1047552.80.json").write_text(json.dumps(facts_1m_fail), encoding="utf-8")
    # Intentionally omit facts*.100.json -> must report MISSING with no score claim.
    rc, out, rep = run_cli(case_mixed, TMP / "case_mixed.json")
    assert rc == 1, f"expected rc=1, got {rc}\n{out}"
    assert rep["overall"] == "FAIL"
    assert rep["caps"]["0"]["status"] == "PASS"
    assert rep["caps"]["50"]["status"] == "PASS"
    assert rep["caps"]["80"]["status"] == "FAIL"
    assert rep["caps"]["80"]["vs_gpu_ref"]["top1"] == 624
    assert rep["caps"]["80"]["recall"]["249984"]["gate"] == "FAIL"
    assert rep["caps"]["80"]["recall"]["1047552"]["gate"] == "FAIL"
    assert rep["caps"]["100"]["status"] == "FAIL"
    assert rep["caps"]["100"]["vs_gpu_ref"]["top1"] == 623
    assert rep["caps"]["100"]["recall"]["249984"]["gate"] == "MISSING"
    assert rep["caps"]["100"]["recall"]["1047552"]["gate"] == "MISSING"
    assert "facts249984.100.json: MISSING" in out
    assert "facts1047552.100.json: MISSING" in out
    print("  case_mixed OK (exit=1, cap0/50 PASS, cap80/100 FAIL, missing recall reported honestly)")

    # 4. Empty directory (all files missing -> no claims).
    print("[Test 4] Empty directory (all missing)")
    case_empty = TMP / "case_empty"
    shutil.rmtree(case_empty, ignore_errors=True)
    case_empty.mkdir()
    rc, out, rep = run_cli(case_empty, TMP / "case_empty.json")
    assert rc == 1
    assert rep["overall"] == "MISSING"
    for cap in ("0", "50", "80", "100"):
        assert rep["caps"][cap]["status"] == "MISSING"
        assert rep["caps"][cap]["vs_gpu_ref"]["gate"] == "MISSING"
    print("  case_empty OK (exit=1, OVERALL: MISSING)")

    # 5. Incomplete traces, partial recall copies, corrupt JSON, 0-byte trace.
    print("[Test 5] Incomplete & malformed inputs")
    case_inc = TMP / "case_incomplete"
    shutil.rmtree(case_inc, ignore_errors=True)
    case_inc.mkdir()
    link_or_slice(gpu_ref_path, case_inc / "0.f32", n_records=320, trailing_bytes=100)
    link_or_slice(diff_scalar_path, case_inc / "50.f32", n_records=160, trailing_bytes=0)
    (case_inc / "80.f32").write_bytes(b"")  # 0-byte file
    # 100.f32 omitted (missing)
    (case_inc / "facts249984.0.json").write_text(json.dumps(facts_250k_pass[:2]), encoding="utf-8")
    (case_inc / "facts1047552.0.json").write_text(json.dumps(facts_1m_c2), encoding="utf-8")
    (case_inc / "facts249984.50.json").write_text("[]", encoding="utf-8")
    (case_inc / "facts249984.80.json").write_text("{bad json", encoding="utf-8")
    rc, out, rep = run_cli(case_inc, TMP / "case_incomplete.json")
    assert rc == 1
    assert rep["caps"]["0"]["trace"]["status"] == "incomplete"
    assert rep["caps"]["0"]["trace"]["records"] == 320
    assert rep["caps"]["0"]["trace"]["trailing_bytes"] == 100
    assert rep["caps"]["0"]["vs_gpu_ref"]["gate"] == "INCOMPLETE"
    assert rep["caps"]["0"]["vs_gpu_ref"]["compared"] == 320
    assert rep["caps"]["0"]["recall"]["249984"]["gate"] == "INCOMPLETE"
    assert rep["caps"]["0"]["recall"]["1047552"]["gate"] == "INCOMPLETE"
    assert rep["caps"]["50"]["vs_gpu_ref"]["compared"] == 160
    assert rep["caps"]["80"]["trace"]["status"] == "incomplete"
    assert rep["caps"]["80"]["recall"]["249984"]["gate"] == "FAIL"
    assert rep["caps"]["100"]["status"] == "MISSING"
    print("  case_incomplete OK (partial traces/recalls and corrupt JSON handled honestly)")

    # 6. Invalid .f32 traces (nonfinite logit, duplicate position, out-of-range lane).
    print("[Test 6] Corrupt .f32 traces (NaN, duplicate, out-of-range)")
    case_bad = TMP / "case_corrupt"
    shutil.rmtree(case_bad, ignore_errors=True)
    case_bad.mkdir()
    link_or_slice(gpu_ref_path, case_bad / "0.f32", n_records=4)
    mm0 = np.memmap(case_bad / "0.f32", dtype=assess.TRACE_DTYPE, mode="r+")
    mm0["scores"][0, 123] = np.nan
    mm0.flush()
    del mm0

    link_or_slice(gpu_ref_path, case_bad / "50.f32", n_records=2)
    mm50 = np.memmap(case_bad / "50.f32", dtype=assess.TRACE_DTYPE, mode="r+")
    mm50["lane"][1] = mm50["lane"][0]
    mm50["step"][1] = mm50["step"][0]
    mm50.flush()
    del mm50

    link_or_slice(gpu_ref_path, case_bad / "80.f32", n_records=2)
    mm80 = np.memmap(case_bad / "80.f32", dtype=assess.TRACE_DTYPE, mode="r+")
    mm80["lane"][1] = 9
    mm80.flush()
    del mm80

    rc, out, rep = run_cli(case_bad, TMP / "case_corrupt.json")
    assert rc == 1
    assert rep["caps"]["0"]["vs_gpu_ref"]["status"] == "invalid"
    assert "nonfinite" in rep["caps"]["0"]["vs_gpu_ref"]["reason"]
    assert rep["caps"]["50"]["trace"]["status"] == "invalid"
    assert "duplicate" in rep["caps"]["50"]["trace"]["reason"]
    assert rep["caps"]["80"]["trace"]["status"] == "invalid"
    assert "out-of-range" in rep["caps"]["80"]["trace"]["reason"]
    print("  case_corrupt OK (NaN, duplicate, out-of-range rejected cleanly)")

    # Clean up large temporary test slices in tmp/ after verification.
    for sub in ("case_pass", "case_mixed", "case_empty", "case_incomplete", "case_corrupt"):
        shutil.rmtree(TMP / sub, ignore_errors=True)
    for jf in TMP.glob("case_*.json"):
        jf.unlink()

    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
