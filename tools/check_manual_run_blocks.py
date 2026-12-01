#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Parse every MANUAL_RUN.sh block standalone.

Steps sit under `# ---- <ID>: text` headers. A header tagged `[fast]` or `[heavy]`
opens an `if tier_includes <tier>; then` wrapper; following untagged headers continue
that same wrapper until its closing `fi`. Header and wrapper boundaries therefore do
not line up, and a body can start in one block and end in another.

This tool resolves the wrappers over the whole script first: every `if tier_includes`
line and the `fi` that balances it become `true` at the same indentation, so each body
keeps its inner `if/else/fi` exactly as written. It then cuts at headers and requires
`bash -n` to accept each block on its own. Blocks that only parse because of a wrapper
belonging to another block fail here. Exit 1 on any failure.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HEADER = re.compile(r"^# ---- (?P<id>VJ-\d+(?: / VJ-\d+)?|J\d+(?:-[a-z0-9]+)?): (?P<rest>.*)$")
TIER_TAG = re.compile(r"\[(fast|heavy)\]")
CONTINUATIONS = {"J2-tp2", "J2-tp3", "VJ-403-devices"}
TIER_OPEN = re.compile(r"^(\s*)if tier_includes (?:fast|heavy); then$")
# Only a compound command starts at the beginning of a line. `if`/`for`/`fi` written
# inside a string argument (e.g. `bash -c "for c in ...; do ... fi"`) are values to bash
# and must not move the depth counter.
OPENER = re.compile(r"^(if |for \w|for$|while |until |case )")
CLOSER = re.compile(r"^(fi|done|esac)(\s|;|$)")
WRAPPER_CLOSE = re.compile(r"^(fi|done|esac)(\s*#.*)?$")
TAIL_PREFIX = "# ---- Pack"


def neutralize_tier(lines):
    """Every `if tier_includes X; then` line and the `fi` that balances it become `true`.

    The close is found by depth from the opener, counting only lines that start a
    compound (`if`/`for`/`while`/`case`/`until`) and only standalone `fi`/`done`/`esac`
    at column 0. That skips inner constructs (including indented `if`s written on one
    `; ... fi` line) and matches what bash itself sees.
    """
    out = list(lines)
    for i, line in enumerate(out):
        if not TIER_OPEN.match(line):
            continue
        depth = 0
        for j in range(i, len(out)):
            text = out[j]
            if text != text.lstrip():
                continue  # indented: always inside a body, never a wrapper boundary
            t = text.strip()
            if OPENER.match(t):
                depth += 1
            elif WRAPPER_CLOSE.match(t):
                depth -= 1
                if depth == 0:
                    out[i] = "true # tier wrapper open"
                    out[j] = "true # tier wrapper close"
                    break
    return out


def segments(lines):
    out, current = [], None
    for line in lines:
        if line.startswith(TAIL_PREFIX):
            break
        header = HEADER.match(line)
        if header:
            sid = header.group("id").strip()
            if current is None or sid not in CONTINUATIONS:
                current = [sid, []]
                out.append(current)
        if current is not None:
            current[1].append(line)
    return out


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "ops/rig_jobs/MANUAL_RUN.sh")
    failures, checked = 0, 0
    # Neutralize over the whole file: a wrapper opened before the pack tail can close
    # after it. Only the per-block cut stops at the tail.
    lines = neutralize_tier(path.read_text().splitlines())
    for sid, block in segments(lines):
        if not block:
            continue
        checked += 1
        with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as fh:
            fh.write("\n".join(block) + "\n")
            tmp = fh.name
        rc = subprocess.run(["bash", "-n", tmp], capture_output=True, text=True)
        Path(tmp).unlink()
        if rc.returncode != 0:
            failures += 1
            first = rc.stderr.strip().splitlines()[0] if rc.stderr else "syntax error"
            print(f"FAIL {sid}: {first.split(': ', 1)[-1]}")
        # Valid syntax, wrong program: a `\` continuation followed by a comment line joins the comment onto the
        # command, so everything after it is dropped (VJ-221 2026-12-01: `q ... -- \` + comment -> q got no command).
        for a, b in zip(block, block[1:]):
            if a.rstrip().endswith("\\") and not a.lstrip().startswith("#") and b.lstrip().startswith("#"):
                failures += 1
                print(f"FAIL {sid}: line continuation into a comment: {a.strip()[:70]!r}")
    print(f"MANUAL_RUN blocks checked: {checked}, syntax failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
