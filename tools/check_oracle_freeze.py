#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Fail closed if the reviewed legacy oracle source or checksum record changes."""

import argparse
import hashlib
from pathlib import Path
import re
import sys

ORACLE = "models/ornith/ornith_gpu.cpp"
RECORD = "tools/oracle_freeze.sha256"


def check(root: Path) -> str:
    record = (root / RECORD).read_bytes()
    pattern = rb"([0-9a-f]{64})  " + re.escape(ORACLE.encode("ascii")) + rb"\n"
    match = re.fullmatch(pattern, record)
    if match is None:
        raise ValueError("checksum record must contain exactly one canonical SHA-256 entry")
    expected = match.group(1).decode("ascii")
    digest = hashlib.sha256()
    with (root / ORACLE).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"{ORACLE} changed: expected {expected}, observed {actual}; "
                         "owner review required (docs/plan/ORNITH_ORACLE.md)")
    return actual


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        digest = check(args.root)
    except (OSError, ValueError) as error:
        print(f"ORACLE FREEZE: FAIL: {error}", file=sys.stderr)
        return 1
    print(f"ORACLE FREEZE: PASS {ORACLE} {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
