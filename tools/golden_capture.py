#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""VJ-105: capture one golden reference set from the rig into rig-results/golden/<date>/.

  tools/golden_capture.py --model MODEL --dry-run                 # print the plan, touch nothing
  tools/golden_capture.py --model MODEL --cards 0,1,2             # run it on the rig
  tools/golden_capture.py --model MODEL --rig --json              # whole rig, manifest on stdout

One golden directory per capture, all of it from the same commit:

  perf.json                     `vegajet bench --json-out` scorecard (vegajet.bench.v1)
  parity_code.tokens            129-token greedy parity vector (code prompt, --dump-tokens)
  logits.vjlg                   full-vocabulary held-out logits (VJLG v1, --dump-logits)
  hw_profile.sanitized.json     per-GPU topology / clock / bandwidth snapshot, identities masked
  doctor.json                   `vegajet doctor --json`, identities masked
  <step>.log                    stdout + stderr of every step
  manifest.json                 SHA-256 of every artifact + git commit + exact commands + toolchain

Rules this tool keeps:
  * Every command that opens a device node goes through tools/rig_queue.sh (card locks, timeout, rc in
    the shared results log). Host-only commands (git, --version) run directly.
  * --dry-run prints the plan and exits 0 without creating the output directory and without GPU work, so it
    is safe on a CPU-only host and is what the unit tests exercise.
  * Recorded identities (PCI addresses, unique ids, firmware strings, command lines) are masked before they
    are written; nothing here should carry a machine identifier off the rig.
  * A failed step does not abort the capture: the manifest records rc per step and the exit code is 1, so a
    partial set is still labelled partial instead of looking complete.

The comparison half is tools/golden_compare.py; tolerances are documented there.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_SCHEMA = "vegajet.golden_manifest.v1"
RIG_QUEUE = REPO_ROOT / "tools" / "rig_queue.sh"

# Keys whose values identify one machine. They are replaced, never truncated, so the shape of the document stays
# parseable by tools/vegajet_fit.py and core/quant_repacker.cpp readers.
MASK_KEYS = frozenset(
    {"bdf", "unique_id", "vbios_version", "vbios", "cmdline", "serial", "serial_number", "uuid"}
)
BDF_RE = re.compile(r"\b[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b")
MASK = "<masked>"


def mask_identities(value):
    """Recursively replaces machine identities: keys in MASK_KEYS and any PCI-address-shaped string."""
    if isinstance(value, dict):
        return {k: (MASK if k in MASK_KEYS else mask_identities(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [mask_identities(v) for v in value]
    if isinstance(value, str):
        return BDF_RE.sub(MASK, value)
    return value


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state():
    def run(*args):
        try:
            out = subprocess.run(["git", *args], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        except OSError:
            return ""
        return out.stdout.strip() if out.returncode == 0 else ""

    commit = run("rev-parse", "HEAD")
    return {
        "commit": commit,
        "short": commit[:12],
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(run("status", "--porcelain")),
    }


def host_state():
    return {
        "arch": platform.machine(),
        "system": platform.system(),
        "kernel": platform.release(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }


def toolchain_state(vegajet, dry_run):
    state = {"python": platform.python_version(), "cc": None, "vegajet": None}
    try:
        cc = subprocess.run(["cc", "--version"], capture_output=True, text=True, check=False)
        if cc.returncode == 0 and cc.stdout.strip():
            state["cc"] = cc.stdout.strip().splitlines()[0]
    except OSError:
        pass
    if dry_run:
        return state
    try:
        ver = subprocess.run([vegajet, "--version"], capture_output=True, text=True, check=False)
        if ver.returncode == 0:
            state["vegajet"] = (ver.stdout or "").strip().splitlines()[:1]
    except OSError:
        pass
    return state


def build_steps(args, out_dir):
    """The capture: (name, argv, gpu) tuples in run order. argv[0] is the vegajet binary."""
    model = args.model
    steps = [
        ("doctor-json", [args.vegajet, "doctor", "--json"], True),
        # Calibrates HBM2 streaming / clocks and writes the versioned profile the planner reads at boot.
        ("hw-profile", [args.vegajet, "doctor", "--bench"], True),
        ("perf", [args.vegajet, "bench", model, "--tp", str(args.tp), "--json-out", str(out_dir / "perf.json")], True),
        # 129 greedy tokens of the built-in code prompt: the parity vector the nightly gate compares 129/129.
        ("parity-code", [args.vegajet, "bench", model, "--tp", str(args.tp), "--dump-tokens",
                         str(out_dir / "parity_code.tokens")], True),
        # Full-vocabulary logits of the held-out prompts (VJLG v1) -> eval/kld.py reads them directly.
        ("logits", [args.vegajet, "bench", model, "--tp", str(args.tp), "--dump-logits",
                    str(out_dir / "logits.vjlg")], True),
    ]
    if args.prompt:
        for step in steps:
            if step[0] == "logits":
                step[1].extend(["--prompt", args.prompt])
    if args.decode_tokens:
        for step in steps:
            if step[0] in ("parity-code", "perf"):
                step[1].extend(["--n-predict", str(args.decode_tokens)])
    return steps


def rig_command(step, args):
    """Wraps one GPU step in tools/rig_queue.sh; host-only steps run as-is."""
    name, argv, gpu = step
    if not gpu:
        return list(argv)
    cards = args.cards
    if args.rig:
        queue = [str(RIG_QUEUE), "--rig", "--priority", str(args.priority)]
    else:
        queue = [str(RIG_QUEUE), "--cards", cards, "--priority", str(args.priority)]
    queue += ["--timeout", str(args.timeout), "--label", "golden-" + name, "--"]
    return queue + list(argv)


def default_out(date):
    """Default capture root: $RIG_RESULTS/golden/<date> when the rig sets it (same variable tools/rig_queue.sh
    appends its run log to), else rig-results/golden/<date> inside this repository."""
    root = os.environ.get("RIG_RESULTS")
    base = Path(root) if root else REPO_ROOT / "rig-results"
    return base / "golden" / date


def shorten(arg):
    """Readable form of one argv element: repository paths lose the prefix."""
    text = str(arg)
    prefix = str(REPO_ROOT) + os.sep
    return text[len(prefix):] if text.startswith(prefix) else text


def print_plan(steps, args, out_dir, git):
    print("golden_capture plan (dry run: nothing is executed, no directory is created)")
    print("  date:     %s" % args.date)
    print("  out:      %s" % display_path(out_dir))
    print("  model:    %s" % args.model)
    print("  cards:    %s" % ("whole rig" if args.rig else args.cards))
    print("  git:      %s (%s%s)" % (git["short"] or "unknown", git["branch"] or "detached",
                                     ", dirty" if git["dirty"] else ""))
    print("  steps:")
    for index, step in enumerate(steps, 1):
        name, _, gpu = step
        print("    [%d/%d] %-12s %s" % (index, len(steps), name, "rig_queue (GPU)" if gpu else "host-only"))
        print("           %s" % " ".join(shorten(a) for a in rig_command(step, args)))
        print("           -> %s" % display_path(step_outputs(name, out_dir)))
    print("  then:     mask identities in doctor.json / hw_profile, write manifest.json")
    print("            (sha256 of every artifact, git commit, toolchain, per-step rc and seconds)")


def step_outputs(name, out_dir):
    return {
        "doctor-json": out_dir / "doctor.json",
        "hw-profile": out_dir / "hw_profile.sanitized.json",
        "perf": out_dir / "perf.json",
        "parity-code": out_dir / "parity_code.tokens",
        "logits": out_dir / "logits.vjlg",
    }.get(name, out_dir / (name + ".log"))


def display_path(path):
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def run_step(step, args, out_dir, name):
    cmd = rig_command(step, args)
    log_path = out_dir / (name + ".log")
    started = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("# %s\n# %s\n" % (name, " ".join(cmd)))
        log.flush()
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, check=False)
        log.write(proc.stdout or "")
    # doctor --json writes the report on stdout and nothing else; keep it as the artifact, log keeps the raw text.
    if name == "doctor-json" and proc.returncode == 0:
        write_json(out_dir / "doctor.json", mask_identities(parse_json(proc.stdout or "")))
    if name == "hw-profile" and proc.returncode == 0:
        copy_hw_profile(args, out_dir)
    return {"name": name, "cmd": cmd, "rc": proc.returncode, "seconds": round(time.time() - started, 3),
            "log": log_path.name}


def parse_json(text):
    """doctor --json prints one JSON document and may append advisory [WARN] lines: decode the first value only."""
    text = text.strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in doctor output")
    value, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(value, dict):
        raise ValueError("doctor output is not a JSON object")
    return value


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def copy_hw_profile(args, out_dir):
    source = Path(args.hw_profile).expanduser()
    if not source.is_file():
        raise FileNotFoundError("hardware profile not written: %s" % display_path(source))
    profile = json.loads(source.read_text(encoding="utf-8"))
    write_json(out_dir / "hw_profile.sanitized.json", mask_identities(profile))


def artifacts_of(out_dir, exclude=("manifest.json",)):
    rows = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path.name in exclude:
            continue
        rows.append({"path": path.relative_to(out_dir).as_posix(), "bytes": path.stat().st_size,
                     "sha256": sha256_file(path)})
    return rows


def main(argv=None):
    today = time.strftime("%Y-%m-%d", time.gmtime())
    ap = argparse.ArgumentParser(description="Capture a golden reference set from the rig (VJ-105).")
    ap.add_argument("--model", required=True, help="model path passed to `vegajet bench` (rig-local, not recorded)")
    ap.add_argument("--out", help="output directory (default: rig-results/golden/<date> in this repository)")
    ap.add_argument("--date", default=today, help="run label, also the manifest date (default: UTC today)")
    ap.add_argument("--vegajet", default=os.environ.get("VJ_VEGAJET", "build/vegajet"), help="server binary")
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel size passed to every step")
    ap.add_argument("--cards", default="0", help="card list for tools/rig_queue.sh, e.g. 0,1,2")
    ap.add_argument("--rig", action="store_true", help="take the whole rig (rig_queue.sh --rig)")
    ap.add_argument("--priority", type=int, default=3, choices=(0, 1, 2, 3, 4))
    ap.add_argument("--timeout", type=int, default=3600, help="per-step timeout in seconds")
    ap.add_argument("--prompt", help="override the held-out logits prompt (default: the four built-ins)")
    ap.add_argument("--decode-tokens", type=int, help="pass --n-predict N to the perf and parity steps")
    ap.add_argument("--hw-profile", default="~/.config/vegajet/hw_profile.json",
                    help="where `doctor --bench` writes the calibrated profile")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit without GPU work")
    ap.add_argument("--json", action="store_true", help="print the manifest (or the dry-run plan) as JSON")
    args = ap.parse_args(argv)
    if args.tp < 1:
        print("golden_capture: --tp must be >= 1", file=sys.stderr)
        return 2
    if args.rig:
        args.cards = ""  # rig_queue.sh expands --rig itself; keep --cards out of the argv
    out_dir = Path(args.out) if args.out else default_out(args.date)
    git = git_state()
    steps = build_steps(args, out_dir)

    if args.dry_run:
        if args.json:
            print(json.dumps({"dry_run": True, "out": display_path(out_dir), "date": args.date, "git": git,
                              "steps": [{"name": s[0], "gpu": s[2], "cmd": rig_command(s, args)} for s in steps]},
                             indent=2, sort_keys=True))
        else:
            print_plan(steps, args, out_dir, git)
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("git") is None:
        print("golden_capture: git is required for the manifest commit field", file=sys.stderr)
        return 2
    results = []
    for step in steps:
        name = step[0]
        if step[2] and not RIG_QUEUE.is_file():
            print("golden_capture: missing %s" % display_path(RIG_QUEUE), file=sys.stderr)
            return 2
        try:
            row = run_step(step, args, out_dir, name)
        except (OSError, ValueError, FileNotFoundError) as exc:
            row = {"name": name, "cmd": rig_command(step, args), "rc": 2, "seconds": 0.0,
                   "log": name + ".log", "error": str(exc)}
        results.append(row)
        print("[%s] rc=%d %.1fs" % (name, row["rc"], row["seconds"]), flush=True)

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "date": args.date,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": git,
        "host": host_state(),
        "toolchain": toolchain_state(args.vegajet, False),
        "capture": {"tp": args.tp, "cards": "rig" if args.rig else args.cards, "priority": args.priority,
                    "timeout_s": args.timeout, "model_basename": Path(args.model).name,
                    "decode_tokens": args.decode_tokens, "prompt_override": bool(args.prompt)},
        "steps": results,
        "masked": sorted(MASK_KEYS),
        "artifacts": artifacts_of(out_dir),
    }
    manifest["ok"] = all(row["rc"] == 0 for row in results)
    write_json(out_dir / "manifest.json", manifest)
    if args.json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        print("golden set: %s (%d artifacts, %s)" % (display_path(out_dir), len(manifest["artifacts"]),
                                                     "complete" if manifest["ok"] else "INCOMPLETE"))
    return 0 if manifest["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
