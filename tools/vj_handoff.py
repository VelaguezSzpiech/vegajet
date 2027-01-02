#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Public-safe handoffs for VegaJet reports. Run from the repository root."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

DIR = Path("docs/kb/handoffs")
ID = re.compile(r"[a-z0-9][a-z0-9-]{0,79}")
RESULTS = ("pass", "fail", "blocked", "neutral")
SCOPES = ("cpu", "gpu", "static", "simulation")
LIMIT = 65536


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(rows, finished=False):
    require(rows and all(isinstance(r, dict) for r in rows), "expected event objects")
    previous = None
    for i, row in enumerate(rows):
        kind = row.get("kind")
        keys = {"at", "kind", "note"}
        require(kind in ("begin", "result", "handoff"), "unknown event")
        if kind == "result":
            keys.update(("outcome", "scope", "evidence"))
            require(row.get("outcome") in RESULTS and row.get("scope") in SCOPES,
                    "invalid outcome or measurement scope")
        require(set(row) == keys, "missing or unknown fields")
        for value in row.values():
            require(isinstance(value, str) and value.isprintable() and
                    0 < len(value.strip()) <= 500, "use short single-line public summaries")
        require(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:Z|\+00:00)", row["at"]),
                "use UTC timestamps (Z or +00:00)")
        # Other VegaJet harnesses emit Z. Compare instants, not their spelling.
        at = datetime.fromisoformat(row["at"].replace("Z", "+00:00"))
        require((i == 0) == (kind == "begin"), "start with exactly one hypothesis")
        if previous is not None:
            require(at >= previous, "timestamps moved backwards")
        previous = at
        if kind == "handoff":
            require(i >= 2 and i == len(rows) - 1, "record evidence before the final handoff")
    if finished:
        require(rows[-1]["kind"] == "handoff", "missing final handoff / next action")


def read(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= LIMIT,
            "expected a small regular handoff file")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def journal(run_id):
    require(ID.fullmatch(run_id), "invalid run ID")
    require(not DIR.is_symlink(), "invalid handoff directory")
    return DIR / (run_id + ".jsonl")


def event(args):
    path = journal(args.id)
    DIR.mkdir(parents=True, exist_ok=True)
    rows = [] if args.cmd == "begin" else read(path)
    row = dict(kind=args.cmd, at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               note=args.note)
    if args.cmd == "result":
        row.update(scope=args.scope, outcome=args.outcome, evidence=args.evidence)
    validate(rows + [row])
    line = json.dumps(row, ensure_ascii=True) + "\n"
    require((path.stat().st_size if rows else 0) + len(line) <= LIMIT, "handoff is full")
    with path.open("x" if args.cmd == "begin" else "a", encoding="utf-8") as file:
        file.write(line)
    print(path)


def run(args):
    # Preflight the public metadata before invoking the child. Never record argv or output.
    command = args.command
    require(command, "supply a command after --")
    rows = read(journal(args.id))
    observation = argparse.Namespace(cmd="result", id=args.id, note=args.label,
                                     scope=args.scope, outcome="neutral", evidence=args.evidence)
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    probe = dict(at=at, kind="result", note=args.label, scope=args.scope,
                 outcome="neutral", evidence=args.evidence)
    validate(rows + [probe])
    # Reserve room for the longest exit-status label and a terminal handoff.
    path = journal(args.id)
    require(path.stat().st_size + len(json.dumps(probe)) + 4096 <= LIMIT,
            "insufficient space to record another command and handoff")
    try:
        rc = subprocess.run(command).returncode
    except OSError:
        rc = 127
        observation.outcome = "blocked"
        observation.note = "Could not launch: " + args.label
    else:
        observation.outcome = "pass" if rc == 0 else "fail"
        observation.note = f"Exit {rc}: {args.label}"
    event(observation)
    return 128 - rc if rc < 0 else rc


def git(*args):
    return subprocess.check_output(["git", *args])


def check(base):
    # Compare committed PR state, not the caller's working tree or dynamic shell inputs.
    merge = git("merge-base", "--", base, "HEAD").decode().strip()
    raw = git("diff", "--no-renames", "--name-status", "-z", merge, "HEAD", "--")
    fields = raw.decode("utf-8", "surrogateescape").split("\0")[:-1]
    needs, added = False, 0
    for status, name in zip(fields[::2], fields[1::2]):
        p = Path(name)
        if p.is_relative_to(DIR):
            require(status == "A" and p.parent == DIR and p.suffix == ".jsonl"
                    and ID.fullmatch(p.stem), "use a new run ID; published records are immutable")
            require(git("ls-tree", "HEAD", "--", name).startswith(b"100644 blob "),
                    "expected regular non-executable record")
            obj = "HEAD:" + name
            require(int(git("cat-file", "-s", obj)) <= LIMIT, "handoff too large")
            validate([json.loads(s) for s in git("show", obj).decode().splitlines()], True)
            added += 1
        elif (p.parts[0] in (".agents", ".hermes", ".github", ".claude") or
              p.name in ("AGENTS.md", "CLAUDE.md", "GEMINI.md", "SKILL.md") or
              not (p.suffix.lower() in (".md", ".rst") or p.name == "LICENSE")):
            needs = True
    require(not needs or added, "implementation/test change needs a new docs/kb/handoffs record")
    print(f"handoff check passed ({added} new)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name in ("begin", "result", "handoff"):
        sub = commands.add_parser(name)
        sub.add_argument("id")
        sub.add_argument("note", help="hypothesis, observed result, or concrete next action")
        if name == "result":
            sub.add_argument("--scope", required=True, choices=SCOPES)
            sub.add_argument("--outcome", required=True, choices=RESULTS)
            sub.add_argument("--evidence", required=True, help="safe test, artifact or judge run ID")
    sub = commands.add_parser("run", help="run a check, record its exit result, return its exit code")
    sub.add_argument("--scope", required=True, choices=SCOPES)
    sub.add_argument("--evidence", required=True)
    sub.add_argument("id")
    sub.add_argument("label", help="short public-safe check description (not the command)")
    sub.add_argument("command", nargs=argparse.REMAINDER)
    commands.add_parser("check").add_argument("base", help="base commit/ref for committed HEAD")
    commands.add_parser("report", help="list recorded runs, latest evidence and handoff")
    args = parser.parse_args()
    require(Path.cwd().resolve() == Path(git("rev-parse", "--show-toplevel").decode().strip()),
            "run at repository root")
    if args.cmd == "run":
        require(0 < len(args.label) <= 460, "use a short public label")
        if args.command[:1] == ["--"]:
            args.command = args.command[1:]
        return run(args)
    if args.cmd == "check":
        check(args.base)
    elif args.cmd == "report":
        for path in sorted(DIR.glob("*.jsonl")):
            rows = read(path)
            validate(rows)
            print(f"{rows[0]['at']} {path.stem}: {rows[0]['note']}")
            for r in rows[1:]:
                if r["kind"] == "result":
                    print(f"  {r['at']} {r['scope']}/{r['outcome']}: {r['note']} [{r['evidence']}]")
                else:
                    print(f"  Next: {r['note']}")
            if rows[-1]["kind"] != "handoff":
                print("  OPEN: no handoff yet")
    else:
        event(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as err:
        sys.exit(f"handoff: {err}")
