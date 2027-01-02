#!/usr/bin/env python3
"""Research-loop queue manager.

State lives in results/research-queue.json so the loop survives session boundaries.
Pairs with results/research-loop.md (the protocol) and results/research-log-mi50.md
(the append-only query log with contiguous Q ids).

Subcommands
-----------
  add "question text" [--depth 2] [--parent T3] [--theme tuning] [--priority 5]
  next [--n 30] [--theme X] [--include-deep]
        Print the next batch of pending threads. Any thread whose question is already
        in the log (token Jaccard >= 0.7) is marked 'dup' and skipped -- this is the
        guard against re-issuing the same public query in a later wave.
  mark T3 --status answered --qid Q134
  stats
  validate            Fail if the queue references a Q id absent from the log, or if a
                      thread is answered/dead without a qid/reason.

Design rules encoded here (see research-loop.md):
  * depth cap 3 -- next refuses to emit pending threads with depth > 3;
  * every USED/LEAD finding must spawn children, which callers add with --parent;
  * the log id sequence must stay contiguous (delegated to audit_research_log.py).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
QUEUE = ROOT / "results/research-queue.json"
LOG = ROOT / "results/research-log-mi50.md"
MAX_DEPTH = 3
DUP_JACCARD = 0.70
STOP = set(
    "a an the of for on in to and or with vs versus how what why is are does do "
    "best most optimized optimisation optimization way ways".split()
)


def norm(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in toks if t not in STOP and len(t) > 1}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_queue() -> dict:
    if QUEUE.exists():
        return json.loads(QUEUE.read_text(encoding="utf-8"))
    return {"version": 1, "next_thread": 1, "threads": []}


def save_queue(q: dict) -> None:
    QUEUE.write_text(json.dumps(q, indent=2) + "\n", encoding="utf-8")


def logged_queries() -> list[tuple[str, str]]:
    """[(qid, query_text)] parsed from the research log.

    Accepts both `**Q12** \\`text\\`` and the few descriptively-titled blocks that omit
    the backticks, so the dedupe sees every id the audit counts.
    """
    if not LOG.exists():
        return []
    out = []
    for m in re.finditer(r"^\*\*(Q\d+)\*\*[ \t]*(.+)$", LOG.read_text(encoding="utf-8"), re.M):
        out.append((m.group(1), m.group(2).strip().strip("`").strip()))
    return out


def cmd_add(q: dict, a) -> int:
    tid = f"T{q['next_thread']}"
    q["next_thread"] += 1
    q["threads"].append({
        "id": tid,
        "question": a.question,
        "depth": a.depth,
        "parent": a.parent,
        "theme": a.theme,
        "priority": a.priority,
        "status": "pending",
        "qid": None,
        "note": None,
    })
    save_queue(q)
    print(tid)
    return 0


def cmd_next(q: dict, a) -> int:
    have = [(qid, norm(txt), txt) for qid, txt in logged_queries()]
    changed = False
    batch = []
    for th in q["threads"]:
        if th["status"] != "pending":   # "running" is already dispatched; never re-emit
            continue
        if a.theme and th.get("theme") != a.theme:
            continue
        if th["depth"] > MAX_DEPTH:
            continue
        nt = norm(th["question"])
        dup = next(((qid, txt) for qid, lt, txt in have
                    if jaccard(nt, lt) >= DUP_JACCARD), None)
        if dup:
            th["status"] = "dup"
            th["note"] = f"already asked as {dup[0]}: {dup[1]}"
            changed = True
            continue
        batch.append(th)

    # shallow first, then priority (higher wins), then age
    batch.sort(key=lambda t: (t["depth"], -t.get("priority", 0), int(t["id"][1:])))
    if not a.include_deep:
        batch = [t for t in batch if t["depth"] <= 2] or batch
    if changed:
        save_queue(q)

    for th in batch[: a.n]:
        th["status"] = "running"
    if batch[: a.n]:
        save_queue(q)

    for th in batch[: a.n]:
        parent = f" (parent {th['parent']})" if th.get("parent") else ""
        print(f"{th['id']}\td{th['depth']}\t[{th.get('theme', '-')}] {th['question']}{parent}")
    held = max(0, len(batch) - a.n)
    print(f"\n# emitted {min(len(batch), a.n)} of {len(batch)}"
          + (f"; {held} held back by --n" if held else ""), file=sys.stderr)
    return 0


def cmd_mark(q: dict, a) -> int:
    for th in q["threads"]:
        if th["id"] == a.thread:
            th["status"] = a.status
            if a.qid:
                th["qid"] = a.qid
            if a.note:
                th["note"] = a.note
            save_queue(q)
            print(f"{a.thread} -> {a.status}" + (f" ({a.qid})" if a.qid else ""))
            return 0
    print(f"no such thread: {a.thread}", file=sys.stderr)
    return 1


def cmd_stats(q: dict, a) -> int:
    counts: dict[str, int] = {}
    for th in q["threads"]:
        counts[th["status"]] = counts.get(th["status"], 0) + 1
    by_depth: dict[str, int] = {}
    for th in q["threads"]:
        k = f"d{th['depth']}"
        by_depth[k] = by_depth.get(k, 0) + 1
    print("status:", json.dumps(counts, sort_keys=True))
    print("depth: ", json.dumps(by_depth, sort_keys=True))
    print("log queries:", len(logged_queries()))
    return 0


def cmd_validate(q: dict, a) -> int:
    ids = {qid for qid, _ in logged_queries()}
    problems = []
    for th in q["threads"]:
        # only a status that claims evidence needs a qid; a retired-on-paper thread does not
        if th["status"] in ("answered", "lead") and not th.get("qid"):
            problems.append(f"{th['id']}: {th['status']} without qid")
        if th.get("qid") and th["qid"] not in ids:
            problems.append(f"{th['id']}: qid {th['qid']} not in log")
        if th["status"] == "dead" and not th.get("note"):
            problems.append(f"{th['id']}: dead without reason")
        if th["depth"] > MAX_DEPTH:
            problems.append(f"{th['id']}: depth {th['depth']} exceeds cap {MAX_DEPTH}")
    for p in problems:
        print("FAIL", p)
    print("QUEUE OK" if not problems else f"{len(problems)} problem(s)")
    return 0 if not problems else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["add", "next", "mark", "stats", "validate"])
    ap.add_argument("question", nargs="?")
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--parent")
    ap.add_argument("--theme")
    ap.add_argument("--priority", type=int, default=0)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--include-deep", action="store_true")
    ap.add_argument("--thread")
    ap.add_argument("--status", choices=["pending", "running", "answered", "lead", "dead", "dup"])
    ap.add_argument("--qid")
    ap.add_argument("--note")
    a = ap.parse_args()

    q = load_queue()
    if a.cmd == "add":
        if not a.question:
            print("add needs a question", file=sys.stderr)
            return 1
        return cmd_add(q, a)
    if a.cmd == "next":
        return cmd_next(q, a)
    if a.cmd == "mark":
        if not a.thread or not a.status:
            print("mark needs --thread and --status", file=sys.stderr)
            return 1
        return cmd_mark(q, a)
    if a.cmd == "stats":
        return cmd_stats(q, a)
    return cmd_validate(q, a)


if __name__ == "__main__":
    sys.exit(main())
