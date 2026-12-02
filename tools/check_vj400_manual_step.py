#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Pin the MANUAL_RUN step VJ-400-upload-h2d to the KFD/SDMA upload checks it must run.

The step replaced a SKIP ("no KFD/SDMA H2D upload adapter in this branch"). A skip that came back, a probe that
misses the built target, or a PASS criterion that no longer reads the engine/byte-exactness from the bench JSON
would silently turn a hardware check into a no-op, so each of those is asserted here, offline.

What this proves:
  - the step is declared in the heavy tier list and there is exactly one `step VJ-400-upload-h2d` block, with no
    `skip VJ-400-upload-h2d` left in the script (the old line, or a new one);
  - the block builds `vj400_upload_bench` from the gpu-gfx906 preset and runs that binary through `q --cards`;
  - its PASS criterion is anchored on the bench JSON: result PASS, H2D engine sdma, byte-exact (0 mismatched words),
    D2H engine sdma in the default mode, and execution rc 0 — each checked with a `grep ... > /dev/null` (never
    `grep -q` under `set -euo pipefail`);
  - the only SKIP left in the block is the bench's own exit-77 (no KFD device) branch, which requires rc == 77;
  - the bench source itself keeps the device gate (compiled_with_gpu + /dev/kfd -> 77), the poison-before-download
    proof and the adapter upload.

Run: python3 tools/check_vj400_manual_step.py [--repo-root DIR]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

STEP = "VJ-400-upload-h2d"
BENCH = "vj400_upload_bench"
ADAPTER = "core/upload_device_sdma.cpp"
CONTRACT = "include/vegajet/upload_device.hpp"
LANE = "cmake/lanes/vj400.cmake"


class Report:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.checked = 0

    def ok(self, cond: bool, what: str) -> None:
        self.checked += 1
        if not cond:
            self.failures.append(what)


def step_block(text: str, step_id: str) -> str:
    """Lines from `step <id> ...` up to the next `step `/`skip ` at column 0 or the next block header."""
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.startswith(f"step {step_id} ") or line == f"step {step_id}":
            start = i
            break
    if start is None:
        return ""
    end = len(lines)
    for j in range(start + 1, len(lines)):
        line = lines[j]
        if line.startswith(("step ", "skip #", "# ---- ")) or re.match(r"^(step|skip) [A-Za-z0-9]", line):
            end = j
            break
    return "\n".join(lines[start:end])


def tier_section(text: str, tier: str) -> str:
    m = re.search(rf"^{tier.upper()}_TIER_STEPS=\((.*?)^\)", text, re.S | re.M)
    return m.group(1) if m else ""


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0] if __doc__ else None)
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args(argv)
    root = Path(args.repo_root)
    manual = (root / "ops" / "rig_jobs" / "MANUAL_RUN.sh").read_text(encoding="utf-8")
    bench = (root / "tools" / f"{BENCH}.cpp").read_text(encoding="utf-8")
    adapter = (root / ADAPTER).read_text(encoding="utf-8")
    adapter_header = (root / "core" / "upload_device_sdma.hpp").read_text(encoding="utf-8")
    contract = (root / CONTRACT).read_text(encoding="utf-8")
    lane = (root / LANE).read_text(encoding="utf-8")
    r = Report()

    # 1. Declared once in the heavy tier, exactly one step block, no skip for this id.
    r.ok(re.search(rf"^\s*{re.escape(STEP)}\s*$", tier_section(manual, "heavy"), re.M) is not None,
         f"{STEP} is not a heavy-tier step")
    r.ok(manual.count(f"step {STEP} ") == 1, f"expected exactly one `step {STEP}` block")
    r.ok(re.search(rf"^skip {re.escape(STEP)} ", manual, re.M) is None,
         f"a `skip {STEP}` line is still present")
    r.ok("no KFD/SDMA H2D upload adapter" not in manual, "the old 'no adapter in this branch' skip text survived")

    # 2. The block builds the bench and runs it on one leased card.
    block = step_block(manual, STEP)
    r.ok(bool(block), f"no block found for {STEP}")
    r.ok(f"--target {BENCH}" in block, f"the block does not build the {BENCH} target")
    r.ok(re.search(r"cmake --build --preset gpu-gfx906", block) is not None,
         "the block does not build from the gpu-gfx906 preset")
    r.ok(f'q --cards "$vj400_card"' in block, "the block does not run through `q --cards`")
    r.ok(f"$B/{BENCH}\" --mib" in block, f"the block does not run {BENCH}")
    r.ok(f'q --cards "$vj400_card" --label {STEP} -- env VEGAJET_HSACO_DIR="$B/hsaco" "$B/{BENCH}"' in block,
         f"the block does not run {BENCH} in the leased-card job with VEGAJET_HSACO_DIR=$B/hsaco")
    r.ok(re.search(r"^\s*vj400_card=\$\{VJ400_UPLOAD_CARD:-0\}", block, re.M) is not None,
         "the lease does not default to a single card")

    # 3. PASS criterion reads the bench JSON; every probe is `grep ... > /dev/null`.
    for needle, what in (
        ('"result": "PASS"', "result PASS"),
        ('"h2d_engine": "sdma"', "H2D engine sdma"),
        ('"mismatch_words": 0', "byte-exact round trip"),
        ('"d2h_engine": "sdma"', "D2H engine sdma"),
    ):
        r.ok(f"grep -F '{needle}'" in block, f"PASS criterion does not check {what}")
    r.ok("grep -q" not in block, "the block probes with `grep -q` (SIGPIPE 141 under pipefail)")
    r.ok(re.search(r'\[\[ \$vj400_rc -eq 0 \]\] \|\| die', block) is not None, "the block accepts a nonzero rc")
    r.ok(re.search(r"if \[\[ \$vj400_mode == sdma \]\]; then", block) is not None,
         "the D2H engine check is not tied to the default sdma mode")

    # 4. The only skip left is the bench's own 77 (no device), and it requires rc == 77.
    r.ok(block.count("skip ") == 1, "the block still contains a bare skip")
    r.ok(re.search(r"if \[\[ \$vj400_rc -eq 77 \]\]; then\s*\n\s*skip ", block) is not None,
         "the remaining skip is not gated on the bench's exit 77")

    # 5. The bench keeps the device gate, the poison proof and the adapter leg.
    r.ok("compiled_with_gpu()" in bench and '"/dev/kfd"' in bench and "return kSkip;" in bench,
         "the bench no longer gates on a real device (77)")
    r.ok("std::fill(host.begin(), host.end(), 0xA5A5A5A5u);" in bench,
         "the bench does not poison the host buffer before the download")
    r.ok("adapter.upload_range(" in bench and "adapter.download_range(" in bench,
         "the bench does not drive the upload adapter on both legs")
    r.ok("\\\"h2d_engine\\\": \\\"sdma\\\"" in bench,
         "the bench JSON does not name the H2D engine")

    # 6. The adapter really is the engine path, and it is compiled only in device-capable builds.
    r.ok("sdma_upload(" in adapter and "sdma_download(" in adapter and "sdma_copy(" in adapter,
         "the adapter does not use the runtime's SDMA entry points")
    r.ok(re.search(r"class\s+SdmaUploadDevice\s+final\s*:\s*public\s+UploadDevice", adapter_header) is not None,
         "the adapter no longer implements the upload contract")
    r.ok("upload_range" in contract and "download_range" in contract, "the contract lost its range interface")
    r.ok(f"core/upload_device_sdma.cpp" in lane, "the lane does not compile the adapter")
    r.ok(re.search(r"if\(NOT VEGAJET_CPU_ONLY\)\s*\n\s*add_executable\(" + BENCH, lane) is not None,
         f"the lane builds {BENCH} outside a NOT VEGAJET_CPU_ONLY guard")

    for failure in r.failures:
        print(f"FAIL {STEP}: {failure}")
    print(f"VJ-400 upload step checks: {r.checked}, failures: {len(r.failures)}")
    return 1 if r.failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
