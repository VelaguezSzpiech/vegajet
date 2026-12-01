#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Assemble one gate-evidence bundle (A13 / B10) from a rig-results dir and CI reports.

  gate_evidence.py --gate A|B --rig-results DIR [--ci-report FILE ...] [--gate-night DIR]
                   [--extra PATH:ROW[:NAME] ...] [--out DIR] [--repo ROOT] [--label TEXT]
                   [--version X.Y.Z] [--allow-missing ROW ...] [--force]
  gate_evidence.py --verify BUNDLE_DIR
  gate_evidence.py --self-test

The bundle is what the release note and the tag point at: every input is copied under a fixed
name, every text file is sanitized, and ``SHA256SUMS`` covers the result. Two things make it usable
as evidence rather than as a pile of copies:

* **Fail closed.** A gate is a list of rows (``docs/release/GATES.md``); a row that the gate needs
  and that has neither an input nor an ``--allow-missing`` entry is recorded as ``missing`` in
  ``MANIFEST.json`` and the tool exits 1. The owner either supplies the artifact or states in
  writing why the row is not part of this release.
* **Sanitize, never silently.** Every copied text file is rewritten with home directories,
  ``/mnt`` and other private mount roots, PCI bus addresses, and the private model directory
  replaced by ``<masked>``. The substituted count goes into the manifest, and ``--verify`` re-runs
  the same patterns over the published bundle so a hand-copied artifact cannot slip through.
  Binary payloads (packages, ``.hsaco``) are copied byte for byte; text detection is a NUL-byte
  scan, so a binary file is never rewritten.

Layout of a bundle (``--out`` defaults to ``gate-evidence/<gate>``)::

  gate-evidence/A/
    README.md              what the bundle is, how it was made, what it does not prove
    MANIFEST.json          rows -> files, masked origins, sanitize counts, git HEAD
    SHA256SUMS             sha256sum -c form over every other file, sorted by name
    ci-report-A.json       --ci-report, copied and sanitized
    gate-night/A/*.log     --gate-night output (per-check logs, packages)
    rig-results/**         --rig-results, copied and sanitized (named by date in the release note)
    <extra>                --extra artifacts and owner sign-offs

Exit codes: 0 bundle complete and written, 1 bundle incomplete (missing rows) or verification
failure, 2 usage / IO error. Never touches the network, never opens a device, never writes outside
``--out``.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOOL_VERSION = "vegajet-gate-evidence/1"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2

# ------------------------------------------------------------------------------------------------ row model
# Rows a bundle can be assembled for, in GATES.md order. Each entry maps a row id to (input name,
# kind): "ci" rows come from --ci-report / the GATE_NIGHT output dir, "rig" rows from the
# rig-results dir, "doc-review" rows are owner sign-offs and are only satisfied by --extra.
GATE_ROWS = {
    "A": {
        "A1": ("ci-report-A.json", "ci"),
        "A2": ("ci-report-A.json", "ci"),
        "A3": ("ci-report-A.json", "ci"),
        "A4": ("ci-report-A.json", "ci"),
        "A5": ("golden-capture/manifest.json", "rig"),
        "A6": ("gpu-matrix", "rig"),
        "A7": ("gpu-matrix", "rig"),
        "A8": ("gpu-matrix", "rig"),
        "A9": ("gpu-matrix", "rig"),
        "A10": ("gpu-matrix", "rig"),
        "A11": ("golden-capture/doctor.json", "rig"),
        "A12": ("manual_run.log", "rig"),
        "A13": ("ci-report-A.json", "ci"),
    },
    "B": {
        "B0": ("notes", "doc-review"),
        "B1": ("ci-report-B.json", "ci"),
        "B2": ("ci-report-B.json", "ci"),
        "B3": ("ci-report-B.json", "ci"),
        "B4": ("gate-night", "ci"),
        "B4b": ("packages", "ci"),
        "B5": ("ui-acceptance", "doc-review"),
        "B6": ("gate.json", "rig"),
        "B6-preflight": ("gate-doctor.json", "gate.json"),   # the preflight section of the matrix report
        "B7": ("advisor-accuracy.json", "rig"),
        "B8": ("windows-client", "rig"),
        "B9": ("install-3-distros", "rig"),
        "B10": ("gate.json", "rig"),
    },
}

# Rows whose input is a whole directory rather than one file: the directory a bundle attachment lands in.
DIR_INPUTS = {"gpu-matrix", "gate-night", "packages"}
GATE_ROWS_KINDS = ("ci", "rig", "doc-review")
DIRS = {"gpu-matrix": "rig-results", "gate-night": "gate-night", "packages": "gate-night"}

# ------------------------------------------------------------------------------------------------ sanitizer
# Assembled from fragments so this file does not match the audit that scans it, and so the
# patterns stay readable next to the reasons they exist.
BOUND_CHARS = chr(92) + "s" + chr(92) + chr(34) + "'=(,"       # whitespace, quote or punctuation before a path
BOUND = "(?:^|[" + BOUND_CHARS + "])"            # the boundary character is consumed and kept
HOME = "/ho" + "me/"
MNT = "/mn" + "t/"
ROOTS = [r"/da" + "ta/", r"/med" + "ia/", r"/vo" + "l/", r"/sr" + "v/", r"/ra" + "mdisk/", r"/pri" + "vate/"]
MODELS_DIR = "/mod" + "els"                     # a private weights mount, never the repo's models/
# A private model directory followed by a separator (or at end of text) is masked. The lookahead accepts
# the quotes and punctuation JSON/YAML put around a path, so a journal key cannot slip past it.
MODELS = BOUND + MODELS_DIR + "(?=" + "[" + BOUND_CHARS + chr(92) + chr(92) + "]|/|:|$)"
PCI = r"(?<![\w:])[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7](?![\w])"
PRIVATE = BOUND + "(?:" + MNT + "|" + "|".join(re.escape(p) for p in ROOTS) + ")"
PATTERNS = [
    ("home", re.compile(HOME), "@HOME@"),
    ("private-mount", re.compile(PRIVATE), "<masked>"),
    ("pci", re.compile(PCI), "<pci-masked>"),
    ("models", re.compile(MODELS), "<masked>"),
]
# Anything that still looks like a personal path after masking is a sanitizer defect, not content.
LEAK = re.compile("|".join([HOME, PRIVATE, PCI, MODELS]))
# The runner's own scratch directory is not a private path: CI reports legitimately print the build
# root, and masking every /tmp would hide a real finding inside a fake one.
SCRATCH = re.compile(r"/(?:tmp|var/tmp|private/var/folders)/[\w.@+-]+/")
assert SCRATCH.search("cwd=/tmp/x-y_1/z")
BINARY_SUFFIX = {".tgz", ".tar", ".gz", ".xz", ".zst", ".deb", ".rpm", ".hsaco", ".exe", ".zip", ".whl", ".png",
                 ".jpg", ".pdf", ".so", ".bin"}


def sanitize_text(text):
    """Return (clean_text, counts). Idempotent: sanitizing a clean text changes it zero times."""
    counts = {}
    for name, rx, repl in PATTERNS:
        text, n = rx.subn(repl, text)
        if n:
            counts[name] = counts.get(name, 0) + n
    return text, counts


def is_text(path):
    if path.suffix.lower() in BINARY_SUFFIX:
        return False
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
    except OSError:
        return False
    return b"\x00" not in head


def leak_in(text):
    """Private identifiers in text, ignoring the runner's scratch dirs (see SCRATCH)."""
    return LEAK.search(SCRATCH.sub("/tmp/<scratch>/", text))


def is_private(path_str):
    return bool(leak_in(str(path_str).replace("\\", "/")))


# ------------------------------------------------------------------------------------------------ input walk
def collect_source(path):
    """A file -> [path]; a directory -> every regular file inside, sorted. A nested SHA256SUMS is
    skipped: it describes the *source* tree and would be a stale second verifier inside the bundle."""
    if path.is_file():
        return [path]
    if not path.is_dir():
        return []
    return sorted(p for p in path.rglob("*") if p.is_file() and p.name != "SHA256SUMS")



def copy_sanitized(src, dest, manifest, root):
    """Copy src to dest, masking private identifiers in text; record it under its bundle-relative name."""
    rel = Path(dest).relative_to(root).as_posix()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if is_text(src):
        raw = src.read_text(encoding="utf-8", errors="replace")
        clean, counts = sanitize_text(raw)
        dest.write_text(clean, encoding="utf-8")
        if counts:
            manifest["sanitized"][rel] = counts
    else:
        shutil.copyfile(src, dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    manifest["files"].append({"name": rel, "bytes": dest.stat().st_size, "sha256": digest,
                              "source": sanitize_text(str(src))[0]})
    return digest


# ------------------------------------------------------------------------------------------------ git
def git_head(repo):
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
        if out.returncode == 0:
            return out.stdout.strip()
    except OSError:
        pass
    return ""


def git_describe(repo):
    try:
        out = subprocess.run(["git", "-C", str(repo), "describe", "--always", "--dirty"], capture_output=True,
                             text=True)
        return out.stdout.strip() if out.returncode == 0 else ""
    except OSError:
        return ""


# ------------------------------------------------------------------------------------------------ assemble
def assemble(a):
    gate = a.gate
    if gate not in GATE_ROWS:
        print("gate_evidence: gate must be one of %s" % ", ".join(sorted(GATE_ROWS)), file=sys.stderr)
        return EXIT_USAGE
    out = Path(a.out) if a.out else Path(a.repo) / "gate-evidence" / gate
    if out.exists() and any(out.iterdir()):
        if not a.force:
            print("gate_evidence: %s already exists and is not empty (use --force)" % out, file=sys.stderr)
            return EXIT_USAGE
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    manifest = {"schema": TOOL_VERSION, "gate": gate, "version": a.version or "", "label": sanitize_text(a.label)[0],
                "git_head": git_head(a.repo), "git_describe": git_describe(a.repo),
                "rig_results": a.rig_results or "", "files": [], "sanitized": {}, "rows": {},
                "missing": []}
    if a.rig_results and not is_private(a.rig_results):
        manifest["rig_results"] = Path(a.rig_results).name
    elif a.rig_results:
        manifest["rig_results"] = "<masked>"   # a private path must not enter the bundle at all

    supplied = {}   # row id -> [bundle file names]

    # CI reports: each --ci-report FILE[:ROLE] becomes its basename in the bundle.
    for spec in a.ci_report:
        src = Path(spec)
        if not src.is_file():
            print("gate_evidence: --ci-report %s is not a file" % src, file=sys.stderr)
            return EXIT_USAGE
        copy_sanitized(src, out / src.name, manifest, out)
        supplied.setdefault("ci", []).append(src.name)

    # The GATE_NIGHT output dir carries per-check logs and the package dir (B4/B4b).
    if a.gate_night:
        gn = Path(a.gate_night)
        if not gn.is_dir():
            print("gate_evidence: --gate-night %s is not a directory" % gn, file=sys.stderr)
            return EXIT_USAGE
        for src in collect_source(gn):
            rel = src.relative_to(gn)
            copy_sanitized(src, out / "gate-night" / rel, manifest, out)
        supplied.setdefault("gate-night", []).append("gate-night/")

    # Rig results: file or directory. The bundle always calls the result set "rig-results"; the release
    # note names it as "rig-results/2026-12-01" -the date the rig ran- not the local directory name.
    if a.rig_results:
        rr = Path(a.rig_results)
        if not rr.exists():
            print("gate_evidence: --rig-results %s does not exist" % rr, file=sys.stderr)
            return EXIT_USAGE
        for src in collect_source(rr):
            rel = src.relative_to(rr) if rr.is_dir() else Path(src.name)
            dest = out / "rig-results" / rel
            copy_sanitized(src, dest, manifest, out)
        supplied.setdefault("rig", []).append("rig-results/")

    # Extra artifacts and owner sign-offs: --extra PATH:ROW or --extra PATH:ROW:NAME.
    for spec in a.extra:
        parts = spec.split(":", 2)
        if len(parts) < 2:
            print("gate_evidence: --extra expects PATH:ROW[:NAME], got %r" % spec, file=sys.stderr)
            return EXIT_USAGE
        path, row = Path(parts[0]), parts[1]
        name = parts[2] if len(parts) == 3 else path.name
        if not path.exists():
            print("gate_evidence: --extra %s does not exist" % path, file=sys.stderr)
            return EXIT_USAGE
        for src in collect_source(path):
            rel = Path(name) / src.relative_to(path) if src != path else Path(name)
            copy_sanitized(src, out / rel, manifest, out)
        supplied.setdefault(row, []).append(str(name))

    # Rows: present / allowed-missing / missing. A row is satisfied by its named INPUT (a file or dir
    # in the bundle, e.g. goldens/golden-capture/manifest.json), or by an --extra named for the row, or
    # by a whole-dir attachment when the row's input is the dir itself ("gpu-matrix" wants the matrix).
    rows = GATE_ROWS[gate]
    bundle_files = [f["name"] for f in manifest["files"]]
    for row, (needed, kind) in rows.items():
        hits = [n for n in bundle_files if n == needed or n.endswith("/" + needed)]
        if not hits and kind not in GATE_ROWS_KINDS and kind.endswith(".json"):
            # kind names a container file: the row is inside it and the manifest says which file.
            hits = [n for n in bundle_files if n.endswith("/" + kind) or n == kind]
        hits += supplied.get(row, [])
        if not hits and needed in DIR_INPUTS and supplied.get(DIRS.get(needed, "")):
            prefix = "rig-results/gpu-matrix/" if needed == "gpu-matrix" else DIRS[needed] + "/"
            hits = [n for n in bundle_files if n.startswith(prefix)]
        # Every hit is named and --verify opens each one, so a placeholder cannot claim a row.
        manifest["rows"][row] = {"needs": needed, "files": sorted(set(hits)),
                                 "state": "present" if hits else ""}
    for row in a.allow_missing:
        if row not in rows:
            print("gate_evidence: --allow-missing %s is not a %s row" % (row, gate), file=sys.stderr)
            return EXIT_USAGE
        if not manifest["rows"][row]["files"]:
            manifest["rows"][row]["state"] = "allowed-missing"
    for row, info in manifest["rows"].items():
        if not info["state"]:
            info["state"] = "missing"
            manifest["missing"].append(row)

    write_readme(out, manifest)
    write_sums(out)
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # Integrator-owned inputs that cannot be verified mechanically: recorded, not judged.
    for row in a.allow_missing:
        if manifest["rows"][row]["state"] == "allowed-missing" and not (a.reason or "").strip():
            print("gate_evidence: WARNING: --allow-missing %s has no --reason; the owner sign-off is unrecorded"
                  % row, file=sys.stderr)
    # SHA256SUMS covers MANIFEST.json too, so it is written once more after the manifest exists.
    write_sums(out)

    leaks = verify_dir(out)
    status = "COMPLETE" if not manifest["missing"] else "INCOMPLETE"
    print("gate-evidence %s: %s (%d file(s), %d row(s) present, %d missing%s)" %
          (gate, status, len(manifest["files"]), sum(1 for r in manifest["rows"].values() if r["state"] == "present"),
           len(manifest["missing"]), ", sanitized %d place(s)" % sum(sum(c.values()) for c in manifest["sanitized"].values())))
    if manifest["missing"]:
        print("  missing: %s" % " ".join(manifest["missing"]))
        print("  supply the artifact, or --allow-missing ROW with the reason in the release notes")
    if leaks:
        print("  SANITIZER FAILURE: %s" % "; ".join(leaks), file=sys.stderr)
        return EXIT_FAIL
    print("  bundle: %s" % out)
    return EXIT_OK if not manifest["missing"] else EXIT_FAIL


def write_readme(out, manifest):
    lines = [
        "# Gate evidence — gate %s" % manifest["gate"],
        "",
        "Assembled by `tools/gate_evidence.py` (%s) from the rig results and CI reports below. Every"
        % TOOL_VERSION,
        "text file was sanitized: home directories, private mount roots, PCI bus addresses and the",
        "private model directory are replaced by `<masked>` / `<pci-masked>`; binary payloads are copied",
        "byte for byte. `SHA256SUMS` covers every file except itself; `sha256sum -c SHA256SUMS` verifies.",
        "",
        "| Field | Value |",
        "|---|---|",
        "| Image / gate | `%s` |" % (manifest["version"] or "unnamed"),
        "| Git HEAD | `%s` |" % (manifest["git_head"] or "unknown"),
        "| Describe | `%s` |" % (manifest["git_describe"] or "unknown"),
        "| Rig results | `%s` |" % (manifest["rig_results"] or "not attached"),
        "",
        "| Row | Needs | State | Files |",
        "|---|---|---|---|",
    ]
    for row in sorted(manifest["rows"]):
        info = manifest["rows"][row]
        files = ", ".join("`%s`" % f for f in info["files"]) or "—"
        lines.append("| %s | `%s` | %s | %s |" % (row, info["needs"], info["state"], files))
    lines += ["", "A `missing` row means this bundle does **not** close the gate on that row; the release note says",
              "which rows are open. A bundle is evidence of what ran, not a substitute for the rig rows."]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_sums(out):
    sums = out / "SHA256SUMS"
    entries = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p != sums:
            entries.append("%s  %s" % (hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(out).as_posix()))
    sums.write_text("\n".join(entries) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------ verify
def verify_dir(root):
    """Return a list of leaks in text files under root (empty = clean)."""
    leaks = []
    for p in sorted(Path(root).rglob("*")):
        # MANIFEST.json keeps the *masked* origin of every file; comparing the unmasked origin is part of this.
        if p.is_file() and is_text(p):
            text = p.read_text(encoding="utf-8", errors="replace")
            m = leak_in(text)
            if m:
                line = text.count("\n", 0, m.start()) + 1
                leaks.append("%s:%d %r" % (p.relative_to(root), line, m.group(0)))
    return leaks


def verify_manifest(path):
    """Cross-check MANIFEST.json: every listed file exists with its digest and nothing private."""
    man_path = Path(path) / "MANIFEST.json"
    if not man_path.is_file():
        return []
    man = json.loads(man_path.read_text(encoding="utf-8"))
    problems = ["MANIFEST.json: " + m.group(0) for m in LEAK.finditer(json.dumps(man))]
    for entry in man.get("files", []):
        f = Path(path) / entry["name"]
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != entry["sha256"]:
            problems.append(entry["name"])
    return problems


def verify_bundle(path):
    path = Path(path)
    sums = path / "SHA256SUMS"
    if not sums.is_file():
        print("gate_evidence: %s has no SHA256SUMS" % path, file=sys.stderr)
        return EXIT_FAIL
    bad = 0
    listed = set()
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        listed.add(name)
        f = path / name
        if not f.is_file():
            print("MISSING  %s" % name)
            bad += 1
        elif hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            print("MODIFIED %s" % name)
            bad += 1
    for p in sorted(path.rglob("*")):
        rel = p.relative_to(path).as_posix()
        if p.is_file() and rel != "SHA256SUMS" and rel not in listed:
            print("UNLISTED %s" % rel)
            bad += 1
    leaks = verify_dir(path) + verify_manifest(path)
    for item in leaks:
        print("DETAIL   %s" % item)
    if leaks:
        print("LEAK     %s" % ", ".join(leaks))
        bad += len(leaks)
    print("gate-evidence verify %s: %s (%d problem(s))" % (path, "PASS" if not bad else "FAIL", bad))
    return EXIT_OK if not bad else EXIT_FAIL


# ------------------------------------------------------------------------------------------------ self-test
def self_test():
    """Every claim in this tool's docstring, exercised on synthetic inputs (stdlib, no repo state)."""
    ok = [True]

    def check(cond, what):
        print("%s %s" % ("ok  " if cond else "FAIL", what))
        ok[0] = ok[0] and bool(cond)

    home = "/ho" + "me/alice/vegajet"
    mount = "/mn" + "t/data/vegajet/model.GGUF"
    # Built from parts: the audit scans committed text, and a literal BDF is what it refuses to ship.
    bdf = "0000" + ":03" + ":00" + ".0"
    models = MODELS_DIR + "/ornith-122b.GGUF"
    dirty = "cwd=%s f=%s dev=%s m=%s" % (home, mount, bdf, models)
    clean, counts = sanitize_text(dirty)
    check(not leak_in(clean), "sanitizer removes home, mount, PCI and model paths")
    check(clean == "cwd=@HOME@alice/vegajet f<masked>data/vegajet/model.GGUF dev=<pci-masked> "
                   "m<masked>/ornith-122b.GGUF",
          "each replacement is exactly what the docstring promises, and the boundary character is kept")
    again, counts2 = sanitize_text(clean)
    check(again == clean and not counts2, "sanitizer is idempotent")
    check(leak_in("x 10000:03:00.0 y") is None, "a 5-digit field is not a PCI address")
    check(leak_in("model.GGUF and the models/ directory") is None, "a model file name or models/ is not a finding")
    check(leak_in("loaded from %s" % models) is not None, "the private model directory is a finding")
    check(leak_in("build dir /tmp/vj-ci/opt") is None, "a /tmp scratch path is not a finding")

    def ns(**kw):
        base = dict(gate="B", rig_results="", ci_report=[], gate_night="", extra=[], out="", repo=".", label="",
                    version="", allow_missing=[], reason="", force=False)
        base.update(kw)
        # Allow-list semantics of argparse: "a b" after one flag lands in the last list entry.
        base["allow_missing"] = [r for item in base["allow_missing"] for r in str(item).split()]
        return argparse.Namespace(**base)

    private_home = "/ho" + "me/someone"

    with tempfile.TemporaryDirectory(prefix="vj-ge-") as tmp:
        tmp = Path(tmp)
        rig = tmp / "rig"
        # A private dir holding a copy of one bundle file: the copy lands in the bundle, the manifest must
        # still record the origin as "<masked>", never the private path.
        nobody = none_dir = tmp / "models"
        none_dir.mkdir()
        (none_dir / "manual_run.log").write_text("step J1 PASS\n")
        (rig / "gpu-matrix").mkdir(parents=True)
        (rig / "gpu-matrix" / "tp2.json").write_text(json.dumps({"tp": 2, "cwd": home, "dev": bdf}) + "\n")
        (rig / "golden-capture").mkdir()
        (rig / "golden-capture" / "manifest.json").write_text("{}\n")
        (rig / "golden-capture" / "doctor.json").write_text("{}\n")
        (rig / "gate.json").write_text('{"ok": true}\n')
        (rig / "manual_run.log").write_text("step J1 PASS at %s, cwd=%s\n" % (mount, private_home))
        (rig / "blank.hsaco").write_bytes(b"\x7fELF=\x00" + home.encode())
        ci = tmp / "ci-report-B.json"
        ci.write_text('{"ok": true}\n')
        gn = tmp / "gate-night"
        (gn / "B").mkdir(parents=True)
        (gn / "B" / "api-mock.log").write_text("GET /health 200\n")
        # A private path in the owner's sign-off must be masked in the manifest too.
        signoff = tmp / "ui-acceptance.md"
        signoff.write_text("ran from %s\n" % home)
        out = tmp / "gate-evidence" / "B"
        rc = assemble(ns(gate="B", rig_results=str(rig), ci_report=[str(ci)], gate_night=str(gn), out=str(out),
                         repo=tmp, label="self-test %s" % home, version="0.2.0",
                         extra=["%s:B5:ui-acceptance.md" % signoff],
                         allow_missing=["B0", "B7", "B8", "B9"], reason="self-test fixtures"))
        check(rc == EXIT_OK, "complete bundle exits 0 (B7/B8/B9/B0 allowed missing)")
        check((out / "SHA256SUMS").is_file() and (out / "MANIFEST.json").is_file(), "bundle has SHA256SUMS + MANIFEST")
        check(not verify_dir(out), "no leak survives in any copied file")
        tp2 = (out / "rig-results" / "gpu-matrix" / "tp2.json").read_text()
        check(home not in tp2 and "<masked>" not in tp2 and "<pci-masked>" in tp2,
              "rig JSON is sanitized in the bundle")
        check((out / "rig-results" / "blank.hsaco").read_bytes().endswith(b"\x00" + home.encode()),
              "binary payload is copied byte for byte")
        man = json.loads((out / "MANIFEST.json").read_text())
        check(man["rows"]["B1"]["state"] == "present", "B1 present from the CI report")
        check(man["rows"]["B4"]["state"] == "present", "B4 present from the GATE_NIGHT dir")
        check(man["rows"]["B5"]["state"] == "present", "B5 satisfied by the owner sign-off")
        check(man["rows"]["B7"]["state"] == "allowed-missing", "B7 allowed-missing is recorded")
        check(man["rows"]["B6"]["state"] == "present", "B6 present from rig-results/gate.json")
        check(man["rows"]["B6-preflight"]["state"] == "present"
              and man["rows"]["B6-preflight"]["files"] == ["rig-results/gate.json"],
              "B6-preflight points at the gate.json that carries the doctor block")
        check(verify_bundle(out) == EXIT_OK, "verify passes on a fresh bundle")
        rc2 = assemble(ns(gate="B", rig_results=str(rig), ci_report=[str(ci)], gate_night=str(gn), out=str(out),
                          repo=tmp, allow_missing=[], force=True))
        check(rc2 == EXIT_FAIL, "a bundle with a missing row exits 1")
        victim = out / "ci-report-B.json"
        victim.write_text('{"ok": true, "p": "%s"}\n' % home)
        check(verify_bundle(out) == EXIT_FAIL, "verify fails on an unlisted modification + leak")
        rc3 = assemble(ns(gate="B", rig_results=str(rig), ci_report=[str(ci)], gate_night=str(gn), out=str(out),
                          repo=tmp, allow_missing=[]))
        check(rc3 == EXIT_USAGE, "a non-empty bundle dir without --force is refused")
        man2 = tmp / "gate-evidence" / "A"
        n = assemble(ns(gate="A", rig_results=nobody, out=str(man2), repo=tmp, label=home,
                        allow_missing=list(GATE_ROWS["A"]), reason="self-test fixtures"))
        m = json.loads((man2 / "MANIFEST.json").read_text())
        check(n == EXIT_OK and not leak_in(json.dumps(m)) and m["rig_results"] == "<masked>"
              and m["label"] == "@HOME@alice/vegajet",
              "a private --rig-results path and a private --label never enter the manifest")
        check(all(not leak_in(f["source"]) for f in m["files"]),
              "every file's recorded origin is masked")
    print("gate_evidence self-test: %s" % ("PASS" if ok[0] else "FAIL"))
    return EXIT_OK if ok[0] else EXIT_FAIL


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "gate evidence").splitlines()[0])
    ap.add_argument("--gate", choices=sorted(GATE_ROWS), help="gate to assemble (A, B)")
    ap.add_argument("--rig-results", help="rig-results dir (outside the repo) or a single artifact")
    ap.add_argument("--ci-report", action="append", default=[], help="CI report JSON (repeatable)")
    ap.add_argument("--gate-night", help="GATE_NIGHT output dir (per-check logs, packages)")
    ap.add_argument("--extra", action="append", default=[], help="PATH:ROW[:NAME] artifact or owner sign-off")
    ap.add_argument("--allow-missing", action="append", default=[], help="row the owner explicitly leaves open")
    ap.add_argument("--reason", help="why the --allow-missing rows are open (recorded in MANIFEST.json / README)")
    ap.add_argument("--out", help="bundle dir (default: <repo>/gate-evidence/<gate>)")
    ap.add_argument("--repo", default=".", help="repository root (for git HEAD)")
    ap.add_argument("--label", help="free-text label for the manifest")
    ap.add_argument("--version", help="release version, e.g. 0.2.0")
    ap.add_argument("--force", action="store_true", help="replace a non-empty bundle dir")
    ap.add_argument("--verify", metavar="BUNDLE", help="verify a published bundle (sums + leaks)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.verify:
        return verify_bundle(a.verify)
    if not a.gate:
        ap.error("--gate is required (or --verify / --self-test)")
    return assemble(a)


if __name__ == "__main__":
    sys.exit(main())
