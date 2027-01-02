#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Stage an experimental bounded-shutdown candidate without changing frozen artifacts."""
import hashlib
from pathlib import Path
import sys

# The original pulse/timed/split/paired proof chain identifies exact bytes of
# guarded.py. Never silently update a previously measured digest for a new build.
GUARD = "fa48ce89582c28d727b794fc9557590c20c540d34143f55889343d96c07f72af"
SERVER = "ed2ed45b9b2f6050dbf52b2dd3aacd96c21d38428603792898b0a17d617c4918"


def patch(path, digest, edits):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"unrecognized {path.name} source revision")
    text = raw.decode()
    for before, after in edits:
        if text.count(before) != 1:
            raise ValueError("unrecognized guarded host layout")
        text = text.replace(before, after)
    return text


def stage(out):
    guard = out / "guarded.py"
    server = out / "hy41_serve.py"
    new_guard = patch(guard, GUARD, [
        ("import tempfile", "import tempfile\nfrom thermal_process import stop_group"),
        ("""            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            path.unlink(missing_ok=True)
            print('peak HBM, junction, VrMem1 raw', monitor.peaks, file=sys.stderr)""",
         """            # A thermal fault or completed launcher never authorizes further dispatch.
            # Invalidate first; preserve the pinned supervisor's immediate KILL semantics.
            try:
                path.unlink(missing_ok=True)
            finally:
                stop_group(child, immediate=True)
                print('peak HBM, junction, VrMem1 raw', monitor.peaks, file=sys.stderr)"""),
    ])
    new_server = patch(server, SERVER, [
        ("from hy41_text import ", "from thermal_process import read_hy41_frame\nfrom hy41_text import "),
        ("""            with open(path) as source:
                return [int(x) for x in source.read().split()]""",
         """            return read_hy41_frame(path)"""),
    ])
    guard.write_text(new_guard)
    server.write_text(new_server)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
