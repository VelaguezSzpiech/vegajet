#!/usr/bin/env python3
"""Run every documentation/evidence validator in one go. Read-only; never loads the GPU.

Run before ending a session and after editing docs, the research log, GOLDEN.md or run records.
`--session <id>` gates only your own runs; other sessions' open runs do not fail your check.
Exit 0 only if every validator passes.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def checks(session):
    runs = ["scripts/bench_record.py", "audit"] + (["--session", session] if session else [])
    return [
        ("golden", ["scripts/golden_check.py"], "GOLDEN OK"),
        ("runs", runs, "RUNS CLEAN"),
        ("research-log", ["scripts/audit_research_log.py"], "RESEARCH LOG CLEAN"),
        ("docs-context", ["scripts/verify_docs_context.py"], "DOCS OK"),
        ("docs-audit", ["scripts/audit_docs.py"], "AUDIT CLEAN"),
    ]


def main() -> int:
    session = sys.argv[sys.argv.index("--session") + 1] if "--session" in sys.argv else None
    bad = 0
    for name, cmd, ok in checks(session):
        r = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True)
        out = (r.stdout + r.stderr).strip().splitlines()
        passed = r.returncode == 0 and any(ok in line for line in out)
        bad += not passed
        print(f"{'PASS' if passed else 'FAIL'} {name:13} {out[-1] if out else '(no output)'}")
        if not passed:
            for line in out[-15:]:
                print(f"    {line}")
    print("ALL CHECKS PASS" if not bad else f"{bad} CHECK(S) FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
