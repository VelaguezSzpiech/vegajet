#!/usr/bin/env python3
"""Documentation consistency audit for the MI50 research set.

Checks that no document still asserts a conclusion our own run artifacts contradict,
and that every required section is present. Exit 0 = clean.

Usage: python3 scripts/audit_docs.py
"""
import re
import sys

DOCS = [
    "results/benchmarks.md",
    "results/mi50-findings-digest.md",
    "results/community-mi50-corpus.md",
    "FINDINGS.md",
    "NOTES.md",
]
LOG = "results/research-log-mi50.md"

REQUIRED = {
    "results/community-mi50-corpus.md": [
        "Part 15", "Part 16", "Part 17", "## 83.", "## 84.", "RETRACTED",
    ],
    "results/mi50-findings-digest.md": [
        "MTP hazard",
        "Four levers already in our log",
        "Corrections adopted from the coverage audit",
    ],
    "FINDINGS.md": [
        "Four unfired levers",
        "no longer blocked",
        "Byte-verified complete via `scripts/gguf_meta.py`",
    ],
    "results/benchmarks.md": [
        "REJECTED as inconclusive",
        "CORRECTION (verified from the run artifacts",
        "Arm-matching gate",
    ],
}


def main() -> int:
    docs = {p: open(p, encoding="utf-8").read() for p in DOCS}
    problems = []

    # 1. 29.72 must never be presented as an MI50-only result.
    for path, text in docs.items():
        for m in re.finditer(r".{0,90}29\.72.{0,90}", text):
            s = m.group(0)
            if "MI50" in s and not re.search(r"not|wrong|mixed|RETRACT", s, re.I):
                problems.append((path, "29.72 presented as MI50-only"))

    # 2. Graph capture must not be described as a closed null result.
    for path, text in docs.items():
        for m in re.finditer(r".{0,50}DISABLE_GRAPHS.{0,120}", text):
            s = m.group(0)
            if re.search(r"no gain|closed at", s) and not re.search(
                r"REJECT|inconclusive|Superseded", s
            ):
                problems.append((path, "graph capture claimed closed"))

    # 3. The shard-4 claim was inverted; the missing shard is shard 1.
    for path, text in docs.items():
        for m in re.finditer(r".{0,40}shard 4.{0,60}", text):
            s = m.group(0)
            if "missing" in s and "was wrong" not in s and "inverted" not in s:
                problems.append((path, "shard-4 claim still inverted"))

    # 4. Required sections survive edits.
    for path, needles in REQUIRED.items():
        for needle in needles:
            if needle not in docs[path]:
                problems.append((path, f"missing section: {needle}"))

    log = open(LOG, encoding="utf-8").read()
    print("QUERIES", len(re.findall(r"^\*\*Q\d+\*\*", log, re.M)))
    print("SIZES", {p.split("/")[-1]: len(t.splitlines()) for p, t in docs.items()})
    print("PROBLEMS", problems)
    print("AUDIT CLEAN" if not problems else "AUDIT DIRTY")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
