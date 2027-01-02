#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Pack synthetic public/private canaries with docker-py 7.1.0; never contact a daemon.
Optional: --inventory also checks which current checkout paths would be included;
it inspects only names and emits counts, not private names or file contents.
"""
import argparse
from pathlib import Path
import tempfile
import tarfile

from docker.utils.build import tar, exclude_paths

ROOT = Path(__file__).resolve().parents[1]
DENY = ("runs/private", "nest/runs/private", "state/private", "nest/state/private",
        "docs/kb/EXPERIMENT_LEDGER.tsv", "docs/kb/.DEAD_ENDS.md.scratch", "workshop/private",
        "workshop-data-test/trace", "workshop-logs.tar.zst", "nest/traces.tar.zst",
        ".env", "nest/.env.local", ".git/config", ".claude/session", "nest/logs/private",
        "nest/weights/shard", "nest/model." + "gguf", "rig-results/private", "nest/rig-results/private")
ALLOW = ("CMakeLists.txt", "Dockerfile", "tools/irongate/selftest.py", "tools/irongate/fixtures/example.hsaco",
         "tests/example.cpp", "packaging/systemd/vegajet.service", "tools/kb/kb.jsonl")


def rules():
    return [s for line in (ROOT / ".dockerignore").read_text().splitlines()
            if (s := line.strip()) and not s.startswith("#")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for f in (*ALLOW, *DENY):
            dest = root / f
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("synthetic context marker\n")
        archive = tar(str(root), exclude=rules())
        try:
            with tarfile.open(fileobj=archive) as tf:
                members = set(tf.getnames())
        finally:
            archive.close()
        if members.intersection(DENY) or not set(ALLOW).issubset(members):
            raise SystemExit("FAIL: Docker context canary contract")
        print(f"PASS: {len(DENY)} denied and {len(ALLOW)} required canaries in SDK-packed context")
    if args.inventory:
        members = exclude_paths(str(ROOT), rules())
        leaked = any(p == "workshop" or p.startswith("workshop/") for p in members)
        needed = ("CMakeLists.txt", "Dockerfile", "tools/irongate/selftest.py", "tools/kb/kb.jsonl")
        if leaked or not set(needed).issubset(members):
            raise SystemExit("FAIL: published workshop context contract")
        print(f"PASS: {len(members)} context entries; zero workshop entries, required build/tool entries retained")


if __name__ == "__main__":
    main()
