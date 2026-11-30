#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""SHA-256 manifest for a directory of .hsaco code objects (VJ-217).

Writes the manifest that the loader already understands: one line per file,
``<sha256hex> <bytes> <name>``, the format of core/hsaco_bundle.cpp
(parse_manifest: exactly three whitespace-free fields, relative paths only).
``--format sha256sum`` writes the two-field ``sha256sum -c`` form instead, for
hosts that want to use the coreutils verifier rather than the loader.

Verification is fail-closed: a listed file that is missing, resized or has a
different digest fails, and so does a file the manifest does not list
(``--strict-extra``) so a dropped code object cannot ride along silently.

Standard library only: hashlib, pathlib, argparse.

  python3 tools/hsaco_manifest.py --root build/hsaco
  python3 tools/hsaco_manifest.py --root build/hsaco --verify
  python3 tools/hsaco_manifest.py --root build/hsaco --format sha256sum --output SHE256
  python3 tools/hsaco_manifest.py --root build/hsaco --verify --json

Stable diagnostic names (also the exit path of every failure):
  E_USAGE, E_ROOT, E_OUTPUT, E_EMPTY, E_MANIFEST, E_MISSING, E_MODIFIED, E_EXTRA, E_WRITE
Exit codes: 0 success, 1 verification failure, 2 usage/IO failure.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

SPDX = "AGPL-3.0-only"
MANIFEST_NAME = "SHA256SUMS"
SCHEMA = "vegajet-hsaco-manifest/1"
EXIT_OK = 0
EXIT_VERIFY = 1
EXIT_USAGE = 2


class ManifestError(Exception):
    """A failure with one stable diagnostic name and one exit code."""

    def __init__(self, name, message, rc=EXIT_USAGE):
        super().__init__(message)
        self.name = name
        self.message = message
        self.rc = rc


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hsaco_files(root):
    """Top-level ``*.hsaco`` files, sorted by name (deterministic manifest)."""
    root = Path(root)
    if not root.is_dir():
        raise ManifestError("E_ROOT", "not a directory: %s" % root)
    return sorted((p for p in root.iterdir() if p.is_file() and p.name.endswith(".hsaco")),
                  key=lambda p: p.name)


def build_entries(root):
    entries = []
    for path in hsaco_files(root):
        st = path.stat()
        entries.append({"name": path.name, "bytes": st.st_size, "sha256": sha256_file(path)})
    if not entries:
        raise ManifestError("E_EMPTY", "no .hsaco files in %s" % root)
    return entries


def render(entries, fmt="cpp"):
    lines = []
    for e in entries:
        if fmt == "cpp":
            lines.append("%s %d %s" % (e["sha256"], e["bytes"], e["name"]))
        else:
            lines.append("%s  %s" % (e["sha256"], e["name"]))
    return "\n".join(lines) + "\n"


def safe_name(name):
    """The loader rejects anything but a plain relative file name."""
    if not name or name.startswith("/") or "\\" in name or name in (".", ".."):
        return False
    return "/" not in name and not any(ord(ch) < 0x20 or ord(ch) > 0x7E for ch in name)


def parse(text):
    """Parse either manifest form into [{name, bytes|None, sha256}]."""
    entries = []
    seen = set()
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) not in (2, 3):
            raise ManifestError("E_MANIFEST", "line %d: expected '<sha256> <bytes> <name>' "
                                              "or '<sha256>  <name>'" % line_no, EXIT_VERIFY)
        digest = fields[0].lower()
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ManifestError("E_MANIFEST", "line %d: invalid SHA-256 hex" % line_no, EXIT_VERIFY)
        if len(fields) == 3:
            if not fields[1].isdigit():
                raise ManifestError("E_MANIFEST", "line %d: invalid byte count" % line_no, EXIT_VERIFY)
            size = int(fields[1])
            name = fields[2]
        else:
            size = None
            name = fields[1]
        if not safe_name(name):
            raise ManifestError("E_MANIFEST", "line %d: unsafe path '%s'" % (line_no, name), EXIT_VERIFY)
        if name in seen:
            raise ManifestError("E_MANIFEST", "line %d: duplicate path '%s'" % (line_no, name), EXIT_VERIFY)
        seen.add(name)
        entries.append({"name": name, "bytes": size, "sha256": digest})
    if not entries:
        raise ManifestError("E_MANIFEST", "manifest has no entries", EXIT_VERIFY)
    return entries


def verify(root, manifest_path=None, strict_extra=False):
    """Check every listed file; return (problems, checked_count, extra_files)."""
    root = Path(root)
    if not root.is_dir():
        raise ManifestError("E_ROOT", "not a directory: %s" % root)
    path = Path(manifest_path) if manifest_path else root / MANIFEST_NAME
    if not path.is_file():
        raise ManifestError("E_MANIFEST", "manifest does not exist: %s" % path, EXIT_VERIFY)
    try:
        entries = parse(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ManifestError("E_MANIFEST", "cannot read %s: %s" % (path, e.strerror or e), EXIT_VERIFY)
    problems = []
    for e in entries:
        target = root / e["name"]
        if not target.is_file():
            problems.append({"name": e["name"], "reason": "missing"})
            continue
        size = target.stat().st_size
        if e["bytes"] is not None and size != e["bytes"]:
            problems.append({"name": e["name"], "reason": "size %d != %d" % (size, e["bytes"])})
            continue
        digest = sha256_file(target)
        if digest != e["sha256"]:
            problems.append({"name": e["name"], "reason": "sha256 %s != %s" % (digest, e["sha256"])})
    extra = []
    if strict_extra:
        listed = {e["name"] for e in entries}
        extra = [p.name for p in hsaco_files(root) if p.name not in listed]
        for name in extra:
            problems.append({"name": name, "reason": "not listed in the manifest"})
    return problems, len(entries), extra


def write_manifest(root, output=None, fmt="cpp"):
    entries = build_entries(root)
    out = Path(output) if output else (Path(root) / MANIFEST_NAME)
    try:
        out.write_text(render(entries, fmt), encoding="utf-8", newline="\n")
    except OSError as e:
        raise ManifestError("E_WRITE", "cannot write %s: %s" % (out, e.strerror or e))
    return out, entries


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Write or verify a SHA-256 manifest for a directory of .hsaco files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="formats: cpp = '<sha256> <bytes> <name>' (core/hsaco_bundle.cpp), "
               "sha256sum = '<sha256>  <name>' (sha256sum -c)")
    ap.add_argument("--root", default=".", help="directory holding the .hsaco files (default: .)")
    ap.add_argument("--output", help="manifest path (default: <root>/SHA256SUMS)")
    ap.add_argument("--format", choices=("cpp", "sha256sum"), default="cpp")
    ap.add_argument("--verify", action="store_true", help="verify instead of writing")
    ap.add_argument("--strict-extra", action="store_true",
                    help="with --verify: an .hsaco file missing from the manifest is a failure")
    ap.add_argument("--json", action="store_true", help="machine-readable result")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    try:
        if a.verify:
            problems, checked, extra = verify(a.root, a.output, a.strict_extra)
            ok = not problems
            if a.json:
                print(json.dumps({"schema": SCHEMA, "spdx": SPDX, "ok": ok, "root": str(a.root),
                                  "manifest": a.output or str(Path(a.root) / MANIFEST_NAME),
                                  "checked": checked, "problems": problems,
                                  "unlisted": extra}, indent=2))
            elif ok:
                print("hsaco manifest OK: %d code object(s) verified in %s" % (checked, a.root))
            else:
                for p in problems:
                    print("hsaco manifest: %s: %s" % (p["name"], p["reason"]), file=sys.stderr)
                print("hsaco manifest: %d problem(s) in %d entr(ies)"
                      % (len(problems), checked), file=sys.stderr)
            return EXIT_OK if ok else EXIT_VERIFY
        out, entries = write_manifest(a.root, a.output, a.format)
        total = sum(e["bytes"] for e in entries)
        if a.json:
            print(json.dumps({"schema": SCHEMA, "spdx": SPDX, "ok": True,
                              "manifest": str(out), "root": str(a.root),
                              "format": a.format, "entries": entries, "bytes": total}, indent=2))
        else:
            print("hsaco manifest: wrote %d entr(ies), %d bytes to %s"
                  % (len(entries), total, out))
        return EXIT_OK
    except ManifestError as e:
        print("hsaco_manifest: %s: %s" % (e.name, e.message), file=sys.stderr)
        return e.rc


if __name__ == "__main__":
    sys.exit(main())
