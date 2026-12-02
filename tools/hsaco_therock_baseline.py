#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Maintainer tool for the VJ-212 TheRock pin (ops/hsaco_therock_baseline.json).

The pin is measured, never hand-written: compile the gfx906 code objects with the qualified
TheRock toolchain and record what the audit measured.

    cmake --preset gpu-gfx906 -DVEGAJET_ROCM_PATH=<therock prefix>
    cmake --build build/gpu-gfx906 -j8                     # -> build/gpu-gfx906/hsaco/*.hsaco
    python3 tools/hsaco_therock_baseline.py --write        # regenerate and gate against it
    python3 tools/hsaco_therock_baseline.py --check        # --write, then refuse if anything moved

Every waiver in the pin names the finding it reviewed, one line of why it is safe, and the source
line a reviewer read; this script owns the three reasons below and re-derives every anchor from
the kernel source, so the pin cannot claim a review of code that moved. It refuses (exit 1) when
a waived finding is no longer raised (retire the waiver instead of leaving a dead note), when an
anchor text is gone or ambiguous, or when --check sees a pin that would change.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hsaco_audit  # noqa: E402  (the audit tool owns the rules and the pin schema)

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "ops" / "hsaco_therock_baseline.json"
MANIFEST = ROOT / "ops" / "kernels" / "hsaco_gates.txt"
HSACO_DIR = ROOT / "build" / "gpu-gfx906" / "hsaco"
BARRIER_RULE = "barrier leaves buffer_wbinvl1_vol unordered"
COMMENT = (
    "Pinned VJ-212 TheRock 7.12 gfx906 findings for the whole vj_add_hsaco() set, "
    "measured, never waived: a new finding, any growth (VGPR/SGPR/LDS/private/.text), a vanished "
    "kernel or a changed code-object count fails. Each waiver names the reviewed finding, why it "
    "is safe, and the source line that was read; the strict reason is still recorded, so a waiver "
    "cannot hide a change. Regenerate with tools/hsaco_therock_baseline.py --write after an "
    "intended change.")

# One reviewed waiver per finding, with the source line a reviewer read. Written as an anchor
# (text, not a line number) so the script can re-derive the line and prove the text still exists.
WAIVERS = {
    "ornith_gdn_conv_recur_splitv_quant_m1_kernel": (
        BARRIER_RULE,
        "stores are grid_barrier_m's own barrier-word atomicAdd and its bounded -1 bar16 spin, both "
        "completed by the s_waitcnt vmcnt(0) + buffer_wbinvl1_vol the executed path reaches before "
        "the only s_barrier (the spin back-edge is after it): rule false positive, not a race",
        ("ops/kernels/vj_ornith_attn.hip", "S_out[(static_cast<int32_t>(r) - 8) * 128] = sv;")),
    "ornith_moe_group_sort_kernel": (
        BARRIER_RULE,
        "no hazard: window opens at the exp_cnt store, which only a following host launch reads and "
        "which the s_waitcnt vmcnt(0) lgkmcnt(0) the sm_cur offset requires completes first",
        ("ops/kernels/vj_ornith_moe.hip", "sm_cur[tid]  = ex_off;")),
}


class PinError(RuntimeError):
    pass


def anchor(source, text):
    """{source, line, text} for one unique occurrence of text, or a PinError."""
    path = ROOT / source
    hits = [n for n, line in enumerate(path.read_text().splitlines(), 1) if text in line] \
        if path.is_file() else []
    if len(hits) != 1:
        raise PinError(f"waiver anchor {text!r} matches {len(hits)} lines of {source}")
    return {"source": source, "line": hits[0], "text": text}


def also_vgpr_over(row):
    """A kernel under its ceiling that still anchors a review note (it is in the 48/64 cliff band)."""
    return row["vgpr_count"] > hsaco_audit.ceiling(row["klass"]) - 16


def waived(rows):
    found = {}
    for row in rows:
        if row["name"] in WAIVERS:
            reviewed, reason, site = WAIVERS[row["name"]]
            if reviewed not in row["failures"]:
                raise PinError(f"{row['name']} no longer raises {reviewed!r}: retire its waiver")
            found[row["name"]] = {"reviewed": reviewed, "reason": reason, "anchor": anchor(*site)}
    return found


def measure():
    """Audit the built code objects once; return (object count, rows)."""
    classes = hsaco_audit.manifest(str(MANIFEST))
    files = sorted(HSACO_DIR.glob("*.hsaco"))
    if not files:
        raise PinError(f"no code objects under {HSACO_DIR.relative_to(ROOT)}: build gpu-gfx906 first")
    rows = []
    for path in files:
        rows += hsaco_audit.audit(path, os.environ.get("LLVM_OBJDUMP", "llvm-objdump"),
                                  os.environ.get("LLVM_READOBJ", "llvm-readobj"), classes)
    missing = sorted({r["name"] for r in rows} - set(classes))
    if missing:
        raise PinError("kernels missing from the gate manifest: " + ", ".join(missing))
    return len(files), rows


def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="rewrite the pin from the build")
    parser.add_argument("--check", action="store_true", help="fail if --write would change the pin")
    args = parser.parse_args(argv)
    if not (args.write or args.check):
        parser.error("choose --write or --check")
    try:
        objects, rows = measure()
        waivers = waived(rows)
        expected = hsaco_audit.findings(rows, waivers)
        before = BASELINE.read_text() if BASELINE.exists() else ""
        hsaco_audit.write_baseline(BASELINE, "gfx906", objects, rows, comment=COMMENT,
                                   waivers=waivers)
        after = BASELINE.read_text()
        if args.check and (not before or not same(json.loads(before), json.loads(after))):
            if before:
                BASELINE.write_text(before)
            else:
                BASELINE.unlink()
            raise PinError("the build no longer matches the pin: review the diff, then --write")
        pinned_objects, pinned = hsaco_audit.load_baseline(BASELINE, "gfx906")
        result = hsaco_audit.gate(rows, objects, pinned_objects, pinned)
        if result["regressions"]:
            raise PinError("gate still fails after regeneration: " + "; ".join(result["regressions"]))
        if not same(pinned, expected) or objects != pinned_objects:
            raise PinError("the written pin is not what the audit measured")
        print(f"pin: {objects} code objects, {len(rows)} kernels, {len(pinned)} findings "
              f"({len(waivers)} reviewed waivers) for gfx906")
        return 0
    except (PinError, hsaco_audit.AuditError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
