#!/usr/bin/env python3
"""Independent CPU KL, top-1, and recall verification for B/cpukl/results.

Polls for remaining facts1047552.{0,50,80,100}.json (5s intervals, up to 90s),
then runs an independent numpy float64 verification of {0,50,80,100}.f32 against:
  - GPU reference B/bench/249984-exact-scalar-d4.f32
  - CPU unpruned 0.f32
  - B/bench/truth.i32 (legacy teacher token hits)
and checks all available facts249984 / facts1047552 recall outputs.
"""
import sys

sys.dont_write_bytecode = True

import json
import re
import time
from pathlib import Path
import numpy as np

TOOLS_DIR = Path("/srv/dev/projects/m5n-fast/tools/m5n")
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from fast_report import TOKENIZER, Tekken, answer_parts  # noqa: E402

B_DIR = Path("/srv/dev-bulk/builds/m5n/fast")
RESULTS_DIR = B_DIR / "cpukl" / "results"
GPU_REF = B_DIR / "bench" / "249984-exact-scalar-d4.f32"
TRUTH_PATH = B_DIR / "bench" / "truth.i32"
MANIFEST_PATH = B_DIR / "pi-fixture" / "manifest.json"
OUT_DIR = Path("/srv/dev-bulk/builds/m5n/fast/agents/turboreport")

CAPS = (0, 50, 80, 100)
VOCAB = 262144
LANES = 4
STEPS = 160
TOTAL = LANES * STEPS
DTYPE = np.dtype([("lane", "<i4"), ("step", "<i4"), ("scores", "<f4", (VOCAB,))])
FULL_BYTES = TOTAL * DTYPE.itemsize
FACT_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")


def poll_for_1047552(max_wait_sec: int = 90, interval_sec: int = 5) -> bool:
    targets = [RESULTS_DIR / f"facts1047552.{c}.json" for c in CAPS]
    deadline = time.monotonic() + max_wait_sec
    while True:
        if all(p.is_file() and p.stat().st_size > 0 for p in targets):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(interval_sec)


def load_ordered_trace(path: Path) -> np.ndarray:
    assert path.stat().st_size == FULL_BYTES, f"unexpected size {path}"
    mm = np.memmap(path, dtype=DTYPE, mode="r")
    lanes = np.asarray(mm["lane"], dtype=np.int64)
    steps = np.asarray(mm["step"], dtype=np.int64)
    keys = STEPS * lanes + steps
    assert np.array_equal(np.sort(keys), np.arange(TOTAL)), f"bad keys in {path}"
    order = np.argsort(keys)
    return mm["scores"], order


def compare_traces(ref_scores, ref_order, cand_scores, cand_order) -> dict:
    hits_by_lane = [0] * LANES
    kl_sum_by_lane = [0.0] * LANES
    peak_kl_by_lane = [0.0] * LANES
    max_abs_by_lane = [0.0] * LANES

    for lane in range(LANES):
        base = lane * STEPS
        for off in range(0, STEPS, 8):
            sl = slice(base + off, base + off + 8)
            x = ref_scores[ref_order[sl]]
            y = cand_scores[cand_order[sl]]
            assert np.isfinite(x).all() and np.isfinite(y).all()
            hits_by_lane[lane] += int(np.count_nonzero(x.argmax(axis=1) == y.argmax(axis=1)))
            if np.array_equal(x, y):
                continue
            x64 = x.astype(np.float64)
            y64 = y.astype(np.float64)
            max_abs_by_lane[lane] = max(max_abs_by_lane[lane], float(np.abs(x64 - y64).max()))
            lx = x64 - x64.max(axis=1, keepdims=True)
            lx -= np.log(np.exp(lx).sum(axis=1, keepdims=True))
            ly = y64 - y64.max(axis=1, keepdims=True)
            ly -= np.log(np.exp(ly).sum(axis=1, keepdims=True))
            kl = np.sum(np.exp(lx) * (lx - ly), axis=1)
            kl_sum_by_lane[lane] += float(kl.sum())
            peak_kl_by_lane[lane] = max(peak_kl_by_lane[lane], float(kl.max()))

    top1 = sum(hits_by_lane)
    mean_kl = sum(kl_sum_by_lane) / TOTAL
    peak_kl = max(peak_kl_by_lane)
    max_abs = max(max_abs_by_lane)
    passed = (top1 >= 630) and (mean_kl <= 0.005)
    return {
        "top1": top1,
        "total": TOTAL,
        "mean_kl": mean_kl,
        "peak_kl": peak_kl,
        "max_abs": max_abs,
        "streams_top1": hits_by_lane,
        "streams_mean_kl": [s / STEPS for s in kl_sum_by_lane],
        "gate": "PASS" if passed else "FAIL",
    }


def truth_hits(scores, order, truth: np.ndarray) -> int:
    hits = 0
    for off in range(0, TOTAL, 32):
        x = scores[order[off : off + 32]]
        hits += int(np.count_nonzero(x.argmax(axis=1) == truth[off : off + 32]))
    return hits


def check_recall(ctx: int, cap: int, tok: Tekken, manifest: dict) -> dict:
    p = RESULTS_DIR / f"facts{ctx}.{cap}.json"
    lanes_cfg = manifest["checkpoints"][str(ctx)]["lanes"]
    expected_copies = len(lanes_cfg)
    if not p.exists():
        return {"status": "pending", "present_copies": 0, "expected_copies": expected_copies}
    data = json.loads(p.read_text(encoding="utf-8"))
    lanes_out = []
    for i, ids in enumerate(data):
        want = [str(item["code"]) for item in lanes_cfg[str(i + 1)]["facts"]]
        thought, visible = answer_parts(tok, ids)
        text = tok.decode(visible)
        codes = FACT_RE.findall(text)
        correct = sum(c in codes for c in want)
        lanes_out.append({
            "lane": i + 1,
            "correct": correct,
            "expected": len(want),
            "tokens": len(ids),
            "text": text,
            "ok": correct == len(want),
        })
    all_ok = all(x["ok"] for x in lanes_out)
    status = "complete" if len(data) == expected_copies else "partial"
    return {
        "status": status,
        "present_copies": len(data),
        "expected_copies": expected_copies,
        "all_present_ok": all_ok,
        "lanes": lanes_out,
    }


def main() -> int:
    found_1047552 = poll_for_1047552(max_wait_sec=90, interval_sec=5)
    print(f"facts1047552 available after polling: {found_1047552}")

    gpu_scores, gpu_order = load_ordered_trace(GPU_REF)
    truth = np.fromfile(TRUTH_PATH, dtype="<i4")
    assert truth.size == TOTAL
    gpu_truth_hits = truth_hits(gpu_scores, gpu_order, truth)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    tok = Tekken(TOKENIZER)

    loaded = {c: load_ordered_trace(RESULTS_DIR / f"{c}.f32") for c in CAPS}
    cpu0_scores, cpu0_order = loaded[0]

    report = {
        "gpu_ref": str(GPU_REF),
        "gpu_ref_truth_hits": gpu_truth_hits,
        "caps": {},
    }

    for c in CAPS:
        sc, ord_idx = loaded[c]
        vs_gpu = compare_traces(gpu_scores, gpu_order, sc, ord_idx)
        vs_cpu0 = compare_traces(cpu0_scores, cpu0_order, sc, ord_idx) if c != 0 else None
        t_hits = truth_hits(sc, ord_idx, truth)
        r249 = check_recall(249984, c, tok, manifest)
        r1047 = check_recall(1047552, c, tok, manifest)
        report["caps"][str(c)] = {
            "truth_hits": t_hits,
            "vs_gpu_ref": vs_gpu,
            "vs_cpu_cap0": vs_cpu0,
            "recall_249984": r249,
            "recall_1047552": r1047,
        }
        print(
            f"cap={c:3d}: truth_hits={t_hits}/640 | "
            f"vs_gpu_ref={vs_gpu['gate']} top1={vs_gpu['top1']}/640 mean_KL={vs_gpu['mean_kl']:.9g} peak_KL={vs_gpu['peak_kl']:.9g} max_abs={vs_gpu['max_abs']:.9g}"
        )
        if vs_cpu0 is not None:
            print(
                f"         vs_cpu0   ={vs_cpu0['gate']} top1={vs_cpu0['top1']}/640 mean_KL={vs_cpu0['mean_kl']:.9g} peak_KL={vs_cpu0['peak_kl']:.9g} max_abs={vs_cpu0['max_abs']:.9g}"
            )
        print(f"         recall249984={r249['status']} ({r249['present_copies']}/{r249['expected_copies']}) ok={r249.get('all_present_ok')}")
        print(f"         recall1047552={r1047['status']} ({r1047['present_copies']}/{r1047['expected_copies']}) ok={r1047.get('all_present_ok')}")

    (OUT_DIR / "independent_kl_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
