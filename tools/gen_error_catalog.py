#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Generate core/error_catalog_data.inc from docs/errors.json (the machine-readable catalogue).

  tools/gen_error_catalog.py            # rewrite the committed include
  tools/gen_error_catalog.py --check    # exit 1 when the committed include is stale

Only the code, title and one-line fix are embedded: the CLI must print the same fix the docs show.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "docs" / "errors.json"
TARGET = ROOT / "core" / "error_catalog_data.inc"
HEADER = """// SPDX-License-Identifier: AGPL-3.0-only
// Generated from docs/errors.json by tools/gen_error_catalog.py; do not edit by hand.
// Regenerate with: tools/gen_error_catalog.py
"""


def c_string(text):
    out = text.replace("\\", "\\\\").replace('"', '\\"')
    return '"' + out.replace("\n", " ") + '"'


def render():
    doc = json.loads(SOURCE.read_text())
    lines = [HEADER.rstrip("\n"), "// clang-format off"]
    for entry in doc["codes"]:
        lines.append("    {%s, %s, %s}," % (c_string(entry["code"]), c_string(entry["title"]), c_string(entry["fix"])))
    lines.append("// clang-format on")
    return "\n".join(lines) + "\n"


def main(argv):
    text = render()
    if "--check" in argv[1:]:
        current = TARGET.read_text() if TARGET.exists() else ""
        if current != text:
            print("%s is stale; run tools/gen_error_catalog.py" % TARGET.relative_to(ROOT), file=sys.stderr)
            return 1
        print("%s matches docs/errors.json" % TARGET.relative_to(ROOT))
        return 0
    TARGET.write_text(text)
    print("wrote %s (%d codes)" % (TARGET.relative_to(ROOT), text.count("VJ-E")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
