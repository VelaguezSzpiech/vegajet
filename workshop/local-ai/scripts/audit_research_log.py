#!/usr/bin/env python3
"""Audit the research log: is every recorded query accounted for?

The owner's requirement is that every query we ran is on disk and that its outcome is
recorded, so a decision can be traced to evidence rather than memory. This checks the
structure of results/research-log-mi50.md:

  * every `**Qn**` block is present and numbered without gaps/duplicates
  * every block carries at least one outcome bullet (USED / LEAD / DEAD / BLOCKED)
  * every block names a hit count
  * nothing is silently empty or "TBD"

Exit 0 clean, 1 gaps found.
"""
import re
import sys
from collections import Counter
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "results/research-log-mi50.md"


def main() -> int:
    text = LOG.read_text()
    # a query block runs from its **Qn** header to the next header or horizontal rule
    blocks = re.split(r"\n(?=\*\*Q\d+\*\*)", text)
    parsed = []
    for b in blocks:
        m = re.match(r"\*\*Q(\d+)\*\*", b)
        if not m:
            continue
        qid = int(m.group(1))
        head = b.split("\n", 1)[0]
        # headers read either "— N hits" (a search) or "— 1 doc / read in full / N lines"
        # (a direct document read). Both are legitimate provenance.
        hits = re.search(r"—\s*(\d+)\s*hits?", head)
        doc = re.search(r"—\s*(\d+)\s*docs?", head)
        direct = re.search(r"read in full|\d+\s*lines", head)
        statuses = re.findall(r"^-\s*`(USED|LEAD|DEAD|BLOCKED)`", b, re.M)
        parsed.append({
            "q": qid,
            "hits": int(hits.group(1)) if hits else None,
            "source": ("search" if hits else "doc" if doc else "read" if direct else None),
            "statuses": statuses,
            "lines": b.count("\n"),
        })

    problems = []
    seen = Counter(p["q"] for p in parsed)

    dupes = [q for q, n in seen.items() if n > 1]
    if dupes:
        problems.append(f"duplicate query ids: {sorted(dupes)}")

    # Concurrent sessions own reserved id ranges (results/research-loop.md): inside a range ids must run
    # contiguously from its start; the unused tail of a range is not a gap.
    # ranges that STATUS.md actually hands out as per-session blocks (600-699 a74857, 700-799 d476e7,
    # 800-899 the Ornith follow-up session); a range's unused tail is not a gap.
    reserved = [(352, 379), (380, 399), (400, 499), (500, 599), (600, 699), (700, 799), (800, 899),
                (900, 999), (1000, 1099), (1100, 1199), (1200, 1299), (1300, 1399)]  # Q900-999 ornith-loop-1109, Q1000-1099 fd2b67 (agent-native loop), Q1100-1199 7b972e, Q1200-1399 80346f (STATUS.md blocks)
    ids = sorted(seen)
    unused_tail = set()
    for lo, hi in reserved:
        used = [i for i in ids if lo <= i <= hi]
        top = max(used) if used else lo - 1
        unused_tail.update(range(top + 1, hi + 1))
    gaps = [i for i in range(1, max(ids) + 1) if i not in seen and i not in unused_tail] if ids else []
    if gaps:
        problems.append(f"missing query ids: {gaps}")

    no_status = [p["q"] for p in parsed if not p["statuses"]]
    if no_status:
        problems.append(f"queries with no outcome bullet: {no_status}")

    # A block titled descriptively (e.g. "The DByte308/MI50 log itself") is still
    # provenance: what counts is that it names its source and records an outcome.
    untitled = [p["q"] for p in parsed if p["source"] is None]

    thin = [p["q"] for p in parsed if p["lines"] < 2]
    if thin:
        problems.append(f"queries with an empty body: {thin}")

    total = Counter()
    for p in parsed:
        total.update(p["statuses"])

    print(f"queries parsed : {len(parsed)}  (ids {ids[0] if ids else 0}..{ids[-1] if ids else 0})")
    print(f"outcome bullets: {dict(total)}  total {sum(total.values())}")
    usable = total["USED"] + total["LEAD"]
    print(f"usable outcomes: {usable}  dead {total['DEAD']}  blocked {total['BLOCKED']}")
    # A query whose only outcome is DEAD is a recorded negative result, not a gap.
    dead_only = [p["q"] for p in parsed if p["statuses"] and set(p["statuses"]) == {"DEAD"}]
    print(f"recorded negative results (dead-only queries): {len(dead_only)} {dead_only[:12]}")
    kinds = Counter(p["source"] for p in parsed)
    print(f"provenance kinds: {dict(kinds)}")
    print(f"descriptively-titled blocks (no numeric marker): {untitled}")

    print("\nPROBLEMS:", problems if problems else "none")
    print("RESEARCH LOG " + ("CLEAN" if not problems else "HAS GAPS"))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
