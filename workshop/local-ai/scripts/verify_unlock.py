#!/usr/bin/env python3
"""Prove the RTX 3070 gpu-unlock is active and that the documented levers exist.

Checks, in order:
  1. the boot log records the unlock (module log line + the speed-selector write)
  2. a BF16 GEMM with FP32 accumulate measures unlocked-class throughput
  3. the thermal guard is running with a fresh heartbeat
  4. the findings rollup carries the full-context levers

Prints UNLOCK OK when every check passes. Exit 0 = clean.
"""
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_SRC = ROOT / "scripts/bf16_tflops.cu"
BENCH_BIN = Path("/tmp/bf16_tflops")
STOCK_TFLOPS = 40.0      # RTX 3070 stock, BF16 with FP32 accumulate
UNLOCKED_MIN = 55.0      # clearly above stock, below the ~72 ceiling


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def main() -> int:
    failures = []

    def check(ok, label, detail=""):
        print(f"  {'ok  ' if ok else 'FAIL'} {label}{('  ' + detail) if detail else ''}")
        if not ok:
            failures.append(label)

    print("boot log")
    log = sh(["sudo", "-n", "journalctl", "-k", "-b"]).stdout
    check("gpu_unlock: unlocked" in log, "kernel log records 'unlocked'")
    check("ss0=0x88888888" in log, "speed selector SS0=0x88888888 written")
    check("ss1=0x8" in log, "IMLA4 selector SS1=0x8 written")
    check("device=0x2484" in log, "targeted our device (GA104 0x2484)")

    print("bf16 throughput")
    if not BENCH_BIN.exists():
        build = sh(["/usr/local/cuda/bin/nvcc", "-O3", "-arch=sm_86", "-lcublas",
                    str(BENCH_SRC), "-o", str(BENCH_BIN)])
        check(build.returncode == 0, "benchmark built")
    if BENCH_BIN.exists():
        out = sh([str(BENCH_BIN), "4096", "30"]).stdout
        m = re.search(r"BF16 \(FP32 accumulate\): ([\d.]+) TFLOPS", out)
        tf = float(m.group(1)) if m else 0.0
        # 55 TFLOPS sits between the ~40 stock rate and the ~72 unlocked ceiling.
        check(tf > UNLOCKED_MIN, f"measured {tf:.1f} TFLOPS > {UNLOCKED_MIN:.0f} (stock ~{STOCK_TFLOPS:.0f})")
    else:
        check(False, "benchmark binary present")

    print("thermal guard")
    ps = sh(["ps", "-eo", "pid,cmd", "--no-headers"]).stdout
    guards = [l for l in ps.splitlines() if "guard.py" in l and "grep" not in l]
    check(len(guards) == 1, "exactly one guard running", f"(found {len(guards)})")
    hb = ROOT / "run/heartbeat"
    age = time.time() - hb.stat().st_mtime if hb.exists() else 1e9
    check(age < 15, f"heartbeat fresh ({age:.0f}s)")

    print("documentation")
    rollup = (ROOT / "results/findings-rollup.md").read_text(encoding="utf-8")
    check(rollup.count("\n## F") >= 60, "rollup has >= 60 findings",
          f"({rollup.count(chr(10) + '## F')})")
    for tag, needle in [
        ("F56 working-window KV", "32 K GPU window"),
        ("F37 cache-ram cliff", "exceeds cache size limit"),
        ("F38 sizing formula", "cache-ram \u2265 39 MiB"),
        ("F53 KV under MTP measured", "under MTP, KV type does not matter"),
        ("F54 unlock verified", "68.40 TFLOPS"),
    ]:
        check(needle in rollup, tag)

    print()
    print("UNLOCK OK" if not failures else "UNLOCK FAIL " + str(failures))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
