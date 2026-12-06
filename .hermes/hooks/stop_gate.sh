#!/usr/bin/env bash
set -euo pipefail

if [[ -e "$HOME/local-ai/run/TRIPPED" ]]; then
  echo 'BLOCKED: hardware guard is latched. Owner grant 2026-12-06: the agent may clear it itself (sudo mv ~/local-ai/run/TRIPPED ~/local-ai/run/TRIPPED.cleared-<ts>-<reason>), then rerun this gate.' >&2
  exit 3
fi

here="$(dirname -- "${BASH_SOURCE[0]}")"
state="$here/../pipeline_state.json"
todo="$here/../TODO.md"
python3 - "$state" "$todo" <<'PY'
import json
import re
from pathlib import Path
import sys

REQUIRED = ("t1_fastgate_wave64_eps", "t2_qwen4exp_tp3", "t3_hy4_flashnext_tp3", "t4_plugplay_serve_final")

# TODO.md: every checkbox must be checked, and each required task needs a section with at least one box.
try:
    text = Path(sys.argv[2]).read_text()
except OSError as exc:
    print(f"BLOCKED: cannot read .hermes/TODO.md ({type(exc).__name__}).", file=sys.stderr)
    sys.exit(2)
unchecked = [line.strip() for line in text.splitlines() if re.match(r"^\s*[-*]\s+\[\s\]", line)]
sections = {}
current = None
for line in text.splitlines():
    head = re.match(r"^#+\s+(\S+)", line)
    if head:
        current = head[1]
    elif current and re.match(r"^\s*[-*]\s+\[[ xX]\]", line):
        sections[current] = sections.get(current, 0) + 1
missing = [t for t in REQUIRED if not sections.get(t)]
if missing:
    print("BLOCKED: TODO.md has no checkboxes for: " + ", ".join(missing), file=sys.stderr)
    sys.exit(2)
if unchecked:
    print(f"BLOCKED: {len(unchecked)} unchecked TODO.md boxes, first: {unchecked[0]}", file=sys.stderr)
    sys.exit(2)

try:
    tasks = json.loads(Path(sys.argv[1]).read_text())["tasks"]
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("missing tasks")
    pending = []
    seen = set()
    for task in tasks:
        name, status = task["id"], task["status"]
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("invalid or duplicate task ID")
        if status not in ("PENDING", "IN_PROGRESS", "BLOCKED", "DONE"):
            raise ValueError("invalid task status")
        seen.add(name)
        if status != "DONE":
            pending.append(name)
except (OSError, ValueError, TypeError, KeyError) as exc:
    print(f"BLOCKED: cannot validate pipeline state ({type(exc).__name__}).", file=sys.stderr)
    sys.exit(2)

absent = [t for t in REQUIRED if t not in seen]
if absent:
    print("BLOCKED: pipeline_state.json is missing tasks: " + ", ".join(absent), file=sys.stderr)
    sys.exit(2)
if pending:
    print("BLOCKED: unfinished pipeline tasks: " + ", ".join(pending), file=sys.stderr)
    sys.exit(2)
PY
