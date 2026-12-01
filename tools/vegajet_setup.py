#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""vegajet setup -- first-run wizard, CPU paths (VJ-218).

Steps, each idempotent and each reporting the stable VJ-E code on failure:
  host    read `vegajet doctor --json` (kernel, amdgpu/KFD, /dev/kfd + render
          access, unsafe kernel command line); nothing here opens a device
  cards   hw_profile.json (schema 1, from `vegajet doctor --calibrate`) or the
          doctor JSON device ids; the (CU, VRAM) pair is mapped by the advisor
  model   tools/vegajet_fit.py ranks the catalog for those cards
  config  flat TOML subset of core/config.cpp: host, port, log_level
  service packaging/systemd/vegajet.service -> $XDG_CONFIG_HOME/systemd/user/

The API key is never written to the config: the unit reads VEGAJET_API_KEY from
an EnvironmentFile, and core/config.cpp gives the environment precedence.

Dry run by default -- nothing is written without --yes. There are no prompts:
--yes is the non-interactive apply path used by the tests and by CI.

  python3 tools/vegajet_setup.py --doctor-json doctor.json
  python3 tools/vegajet_setup.py --cards mi50-32:3 --catalog catalog.json --yes
  python3 tools/vegajet_setup.py --doctor-json doctor.json --yes --install-unit

Stable diagnostic names: E_USAGE, E_INPUT, E_CONFIG, E_UNIT, E_WRITE, E_EXISTS,
E_VERIFY (filesystem/wizard side) and the VJ-E codes carried by HOST_CODES, the
doctor --fix plan and the signed model pull.
Exit codes: 0 plan/apply OK, 1 model download I/O failure, 2 input or write
failure, 3 a host check failed or a trust/integrity refusal.
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
UNIT_TEMPLATE = ROOT / "packaging" / "systemd" / "vegajet.service"
SCHEMA = "vegajet-setup/1"
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_HOST_FAIL = 3

# gfx906 device ids -> CU count. 0x66a0/0x66a1 are MI50 (60 CU, 16/32 GiB),
# 0x66a3 is MI60 (64 CU), 0x66af is Radeon VII (60 CU, 16 GiB).
DEVICE_CU = {"0x66a0": 60, "0x66a1": 60, "0x66a3": 64, "0x66af": 60}

HOST_STEPS = (
    ("kernel", "host.kernel", "VJ-E0032",
     "use a kernel with CONFIG_HSA_AMD (the reference rig runs the 7.0 series)"),
    ("amdgpu_kfd", "host.amdgpu_kfd", "VJ-E0030",
     "sudo modprobe amdgpu; confirm CONFIG_HSA_AMD is set (VJ-E0031)"),
    ("kfd_access", "kfd.access", "VJ-E0001",
     'if /dev/kfd is missing load amdgpu (VJ-E0002); if it is present: '
     'sudo usermod -aG render,video "$USER" and log in again'),
    ("render_access", "dri.render_access", "VJ-E0001",
     'sudo usermod -aG render,video "$USER", then log out and back in'),
    ("cmdline", "kernel.cmdline.unsafe_vm", "VJ-E0033",
     "remove amdgpu.vm_block_size / amdgpu.vm_size; keep amdgpu.vm_fragment_size=9"),
)

STATUS_RANK = {"pass": 0, "warn": 1, "fail": 2}


class SetupError(Exception):
    """A wizard failure with one stable diagnostic name."""

    def __init__(self, name, message, rc=EXIT_USAGE):
        super().__init__(message)
        self.name = name
        self.message = message
        self.rc = rc

    def __str__(self):
        return "%s: %s" % (self.name, self.message)


def _load_fit():
    path = TOOLS / "vegajet_fit.py"
    spec = importlib.util.spec_from_file_location("vegajet_fit", str(path))
    if spec is None or spec.loader is None:
        raise SetupError("E_INPUT", "cannot load the advisor from %s" % path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fit = _load_fit()


def _load_models():
    path = TOOLS / "vegajet_models.py"
    spec = importlib.util.spec_from_file_location("vegajet_models", str(path))
    if spec is None or spec.loader is None:
        raise SetupError("E_INPUT", "cannot load the model downloader from %s" % path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_vegajet(args, env):
    return args.vegajet_bin or shutil.which("vegajet", path=env.get("PATH"))


def doctor_fix_plan(args, env):
    """Dry-run `vegajet doctor --fix --json`: the wizard never applies root fixes."""
    if not args.doctor_fix:
        return {"status": "disabled"}
    binary = resolve_vegajet(args, env)
    if not binary:
        return {"status": "skipped", "reason": "vegajet binary not found; pass --vegajet-bin"}
    cmd = [binary, "doctor", "--fix", "--json"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        return {"status": "error", "command": cmd, "error": str(e)}
    if proc.returncode not in (0, 1):
        return {"status": "error", "command": cmd, "exit": proc.returncode,
                "error": (proc.stderr or "").strip()[:400]}
    try:
        doc = json.loads(proc.stdout)
    except ValueError:
        return {"status": "error", "command": cmd, "exit": proc.returncode,
                "error": "doctor --fix did not print JSON"}
    return {"status": "ok", "command": cmd, "exit": proc.returncode, "plan": doc}


def pull_summary(args, model):
    """Plan one catalog model download; --yes performs it in apply_plan()."""
    if not args.pull_model:
        return {"status": "disabled"}
    models = _load_models()
    try:
        plan = models.plan_pull(model["id"], args.pull_quant, args.models_dir or models.default_models_dir(),
                                args.catalog, args.pull_sig, args.keys, resume=True)
    except models.ModelsError as e:
        raise SetupError(e.code, e.message, e.rc)
    return {"status": "present" if plan["present"] else "planned",
            "model": plan["model"].get("id"), "quant": plan["artifact"].get("quant"),
            "file": plan["file"], "bytes": plan["bytes"], "sha256": plan["sha256"],
            "resume_from": plan["resume_from"], "download": not plan["present"]}


# ---- inputs -------------------------------------------------------------------------------------
def load_json(path, what):
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except OSError as e:
        raise SetupError("E_INPUT", "cannot read %s %s: %s" % (what, path, e.strerror or e))
    except ValueError as e:
        raise SetupError("E_INPUT", "%s %s is not valid JSON: %s" % (what, path, e))
    if not isinstance(doc, dict):
        raise SetupError("E_INPUT", "%s %s is not a JSON object" % (what, path))
    return doc


def _device_id(raw):
    if isinstance(raw, int):
        return "0x%04x" % raw
    text = str(raw).strip().lower()
    try:
        return "0x%04x" % int(text, 16)
    except ValueError:
        return text


def cards_from_doctor(doc):
    """Map doctor JSON gpus[] (device id + BAR0 size) onto advisor card keys."""
    gpus = doc.get("gpus")
    if not isinstance(gpus, list) or not gpus:
        raise SetupError("E_INPUT", "doctor JSON has no \"gpus\" array (VJ-E0003)", EXIT_HOST_FAIL)
    cards = []
    for i, g in enumerate(gpus):
        if not isinstance(g, dict):
            raise SetupError("E_INPUT", "doctor gpu %d is not an object" % i)
        did = _device_id(g.get("device_id", ""))
        cu = DEVICE_CU.get(did)
        if cu is None:
            raise SetupError("E_INPUT", "unsupported gfx906 device id %s on gpu %d (VJ-E0036)"
                             % (did, i))
        vram = g.get("bar0_bytes")
        if not isinstance(vram, int) or vram <= 0:
            raise SetupError("E_INPUT", "doctor gpu %d has no positive \"bar0_bytes\" (VJ-E0029)" % i)
        cards.append(fit.card_key(cu, vram))
    return cards


def cards_from_profile(doc):
    try:
        return fit.cards_from_profile(doc)
    except fit.FitError as e:
        raise SetupError("E_INPUT", "%s: %s" % (e.code, e.message))


def cards_from_flag(text):
    try:
        cards = fit.plan_mod.parse_gpus(text)
    except (ValueError, KeyError) as e:
        raise SetupError("E_INPUT", "cannot parse --cards %r: %s" % (text, e))
    if not cards:
        raise SetupError("E_INPUT", "--cards selected no cards (VJ-E0036)")
    return cards


def resolve_cards(args):
    """Precedence: --cards, then hw_profile.json, then doctor JSON."""
    if args.cards:
        return cards_from_flag(args.cards), "cli"
    if args.hw_profile and Path(args.hw_profile).is_file():
        return cards_from_profile(load_json(args.hw_profile, "hardware profile")), "hw_profile"
    if args.doctor_json:
        return cards_from_doctor(load_json(args.doctor_json, "doctor JSON")), "doctor"
    raise SetupError("E_INPUT", "no cards: pass --cards, --hw-profile or --doctor-json (VJ-E0003)",
                     EXIT_HOST_FAIL)


# ---- host checks --------------------------------------------------------------------------------
def host_steps(doctor):
    """Select the wizard-relevant doctor checks; missing checks stay 'unknown'."""
    by_name = {}
    checks = doctor.get("checks") if isinstance(doctor, dict) else None
    for c in checks or []:
        if isinstance(c, dict) and isinstance(c.get("name"), str):
            by_name[c["name"]] = c
    steps = []
    for step, check, code, fix in HOST_STEPS:
        c = by_name.get(check)
        if c is None:
            status, detail = "unknown", "not reported by this doctor JSON (check %s)" % check
        else:
            status = str(c.get("status", "")).lower() or "unknown"
            if status not in STATUS_RANK:
                status = "unknown"
            detail = str(c.get("detail", ""))
        steps.append({"step": step, "check": check, "status": status,
                      "detail": detail, "code": code,
                      "fix": fix if status in ("warn", "fail") else ""})
    return steps


def worst_status(steps):
    worst = "pass"
    for s in steps:
        if STATUS_RANK.get(s["status"], 0) > STATUS_RANK.get(worst, 0):
            worst = s["status"]
    return worst


# ---- model --------------------------------------------------------------------------------------
def choose_model(args, cards):
    catalog = fit.load_catalog(args.catalog)
    try:
        info = fit.verify_catalog(args.catalog, None, None, args.require_signature,
                                  sig_path=args.pull_sig, keys_path=args.keys)
    except fit.FitError as e:
        raise SetupError("E_INPUT", "%s: %s" % (e.code, e.message))
    ctx = args.ctx if args.ctx is not None else (131072 if args.goal == "long-context" else 32768)
    try:
        rows = fit.build_rows(catalog, cards, args.ram_gb, args.ram_bw, ctx, args.goal,
                              args.speed_floor, args.quality)
    except fit.FitError as e:
        raise SetupError("E_INPUT", "%s: %s" % (e.code, e.message))
    if args.model_id:
        row = next((r for r in rows if r["id"] == args.model_id), None)
        if row is None:
            raise SetupError("E_INPUT", "model %r is not in catalog %s (VJ-E0040)"
                             % (args.model_id, args.catalog))
        if not row["fits"]:
            raise SetupError("E_INPUT", "model %r does not fit: %s (VJ-E0021)"
                             % (args.model_id, row["reason"]), EXIT_HOST_FAIL)
    else:
        row = next((r for r in rows if r["fits"]), None)
        if row is None:
            raise SetupError("E_INPUT", "no catalog model fits these cards (VJ-E0021)", EXIT_HOST_FAIL)
    return {"selected": row, "rows": rows, "catalog": info, "context_tokens": ctx}


# ---- config file (core/config.cpp subset) -------------------------------------------------------
def render_config(host, port, log_level):
    return (
        "# VegaJet config: flat TOML subset parsed by core/config.cpp.\n"
        "# Precedence: VEGAJET_* environment > CLI flags > this file > defaults.\n"
        "# The API key is deliberately absent: export VEGAJET_API_KEY in\n"
        "# $XDG_CONFIG_HOME/vegajet/vegajet.env (the user unit's EnvironmentFile).\n"
        'host = "%s"\n'
        "port = %d\n"
        'log_level = "%s"\n' % (host, int(port), log_level)
    )


def parse_config(text):
    """Mirror of the loader's flat subset: reject what core/config.cpp rejects."""
    doc = {}
    for line_no, raw in enumerate(text.splitlines(), 1):
        # Strip a comment only outside double quotes, exactly like core/config.cpp.
        line, quoted, escaped = [], False, False
        for ch in raw:
            if ch == "#" and not quoted:
                break
            if ch == '"' and not escaped:
                quoted = not quoted
            escaped = ch == "\\" and not escaped
            line.append(ch)
        line = "".join(line).strip()
        if not line:
            continue
        if "=" not in line:
            raise SetupError("E_VERIFY", "line %d: expected key = value" % line_no)
        key, value = (part.strip() for part in line.split("=", 1))
        if key == "port":
            if not value.isdigit() or int(value) > 65535:
                raise SetupError("E_VERIFY", "line %d: port must be 0..65535" % line_no)
            doc[key] = int(value)
        elif key in ("host", "api_key", "log_level"):
            if len(value) < 2 or value[0] != '"' or value[-1] != '"':
                raise SetupError("E_VERIFY", "line %d: %s must be double quoted" % (line_no, key))
            doc[key] = value[1:-1]
        else:
            raise SetupError("E_VERIFY", "line %d: unknown config field %r" % (line_no, key))
    if doc.get("host") not in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
        raise SetupError("E_VERIFY", "config host %r is not an accepted bind address"
                         % doc.get("host"))
    if doc.get("log_level") not in ("debug", "info", "warn", "error", "off"):
        raise SetupError("E_VERIFY", "config log_level %r is not debug/info/warn/error/off"
                         % doc.get("log_level"))
    return doc


def atomic_write(path, text, force):
    path = Path(path)
    if path.exists() and not force:
        raise SetupError("E_EXISTS", "%s already exists; pass --force to replace it" % path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(str(tmp), str(path))
    except OSError as e:
        raise SetupError("E_WRITE", "cannot write %s: %s" % (path, e.strerror or e))


def render_unit(binary=None):
    try:
        text = UNIT_TEMPLATE.read_text(encoding="utf-8")
    except OSError as e:
        raise SetupError("E_UNIT", "cannot read %s: %s" % (UNIT_TEMPLATE, e.strerror or e))
    if binary:
        out = []
        for line in text.splitlines(True):
            if line.startswith("ExecStart=") and "%h" in line:
                line = re.sub(r"^ExecStart=\S+", "ExecStart=" + binary, line)
            out.append(line)
        text = "".join(out)
    return text


# ---- CLI ----------------------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="First-run setup: host checks, cards, model, config, user unit (VJ-218).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_argument_group("discovery")
    src.add_argument("--doctor-json", help="output of `vegajet doctor --json`")
    src.add_argument("--hw-profile", help="hw_profile.json (schema 1); default: next to the config")
    src.add_argument("--cards", help="card shorthand instead of detection, e.g. mi50-32:3")
    m = ap.add_argument_group("model")
    m.add_argument("--catalog", default=str(ROOT / "docs" / "specs" / "catalog.example.json"))
    m.add_argument("--model-id", help="force one catalog model (must fit)")
    m.add_argument("--goal", default="coding",
                   choices=["coding", "chat", "reasoning", "long-context", "overall"])
    m.add_argument("--ctx", type=int, default=None)
    m.add_argument("--speed-floor", type=float, default=20.0)
    m.add_argument("--quality", type=float, default=0.98)
    m.add_argument("--ram-gb", type=float, default=128.0)
    m.add_argument("--ram-bw", type=float, default=40.0)
    m.add_argument("--require-signature", action="store_true")
    m.add_argument("--pull-model", action="store_true",
                   help="also plan (and with --yes download) the selected model from the signed catalog")
    m.add_argument("--pull-quant", help="artifact quant for --pull-model (default: the catalog's first)")
    m.add_argument("--pull-sig", help="detached catalog signature for --pull-model (default: <catalog>.sig)")
    m.add_argument("--models-dir", help="download directory (default: $XDG_DATA_HOME/vegajet/models)")
    m.add_argument("--keys", help="catalog keyring for --pull-model (default: the pinned keyring)")
    h = ap.add_argument_group("doctor fix")
    h.add_argument("--doctor-fix", action=argparse.BooleanOptionalAction, default=True,
                   help="plan `vegajet doctor --fix` (dry run) before the wizard's own steps")
    h.add_argument("--vegajet-bin", help="vegajet binary for `doctor --fix` (default: found on PATH)")
    w = ap.add_argument_group("output")
    w.add_argument("--config", help="config path; default: $XDG_CONFIG_HOME/vegajet/vegajet.toml")
    w.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    w.add_argument("--port", type=int, default=8080)
    w.add_argument("--log-level", default="info", choices=["debug", "info", "warn", "error", "off"])
    w.add_argument("--install-unit", action="store_true",
                   help="also install the systemd user unit (needs --yes to write)")
    w.add_argument("--unit-dir", help="unit directory; default: $XDG_CONFIG_HOME/systemd/user")
    w.add_argument("--binary", help="vegajet path to put in ExecStart (default: the template's)")
    w.add_argument("--yes", action="store_true", help="apply the plan (default: dry run)")
    w.add_argument("--force", action="store_true", help="overwrite an existing config")
    w.add_argument("--json", action="store_true", help="machine-readable plan/result")
    return ap.parse_args(argv)


def default_config_dir(env):
    base = env.get("XDG_CONFIG_HOME") or str(Path(env.get("HOME") or ".") / ".config")
    return Path(base) / "vegajet"


def build_plan(args, env):
    cards, source = resolve_cards(args)
    doctor = load_json(args.doctor_json, "doctor JSON") if args.doctor_json else {}
    steps = host_steps(doctor) if doctor else []
    model = choose_model(args, cards)
    config_path = Path(args.config) if args.config else default_config_dir(env) / "vegajet.toml"
    unit_dir = Path(args.unit_dir) if args.unit_dir else (
        Path(env.get("XDG_CONFIG_HOME") or str(Path(env.get("HOME") or ".") / ".config"))
        / "systemd" / "user")
    return {
        "schema": SCHEMA,
        "dry_run": not args.yes,
        "cards": cards,
        "cards_source": source,
        "card_summary": fit._fmt_gpus(cards),
        "steps": steps,
        "worst_host_status": worst_status(steps) if steps else "unknown",
        "model": {
            "id": model["selected"]["id"],
            "display_name": model["selected"]["display_name"],
            "plan": model["selected"]["plan"],
            "score": model["selected"]["score"],
            "context_tokens": model["context_tokens"],
            "catalog": model["catalog"],
        },
        "config": {"path": str(config_path),
                   "content": render_config(args.host, args.port, args.log_level)},
        "unit": {"path": str(unit_dir / UNIT_TEMPLATE.name),
                 "install": bool(args.install_unit),
                 "content": render_unit(args.binary) if args.install_unit else ""},
        "doctor_fix": doctor_fix_plan(args, env),
        "pull": pull_summary(args, model["selected"]),
        "next_steps": [
            "vegajet --config %s serve" % config_path,
            "systemctl --user daemon-reload && systemctl --user enable --now vegajet",
            "loginctl enable-linger $USER   # start at boot without a login session",
            "export VEGAJET_API_KEY=... in %s" % (config_path.with_name("vegajet.env")),
        ],
    }


def apply_plan(plan, args):
    atomic_write(plan["config"]["path"], plan["config"]["content"], args.force)
    doc = parse_config(Path(plan["config"]["path"]).read_text(encoding="utf-8"))
    if doc.get("port") != args.port or doc.get("host") != args.host:
        raise SetupError("E_VERIFY", "config read back with host=%r port=%r"
                         % (doc.get("host"), doc.get("port")))
    applied = [plan["config"]["path"]]
    if plan["unit"]["install"]:
        atomic_write(plan["unit"]["path"], plan["unit"]["content"], args.force)
        applied.append(plan["unit"]["path"])
    if plan["pull"].get("status") == "planned" and plan["pull"].get("download"):
        models = _load_models()
        try:
            task = models.plan_pull(plan["pull"]["model"], args.pull_quant,
                                    args.models_dir or models.default_models_dir(),
                                    args.catalog, args.pull_sig, args.keys, resume=True)
            task = models.execute_pull(task)
        except models.ModelsError as e:
            raise SetupError(e.code, e.message, e.rc)
        plan["pull"].update({"status": "present", "download": False, "file": task["file"],
                             "bytes": task["bytes"], "sha256": task["sha256"]})
        applied.append(task["file"])
    return applied


def render_text(plan, applied):
    out = ["vegajet setup (VJ-218): %s" % ("dry run, nothing written (pass --yes to apply)"
                                           if plan["dry_run"] else "applied")]
    if plan["steps"]:
        out.append("host checks:")
        for s in plan["steps"]:
            out.append("  [%-7s] %-13s %s" % (s["status"].upper(), s["step"], s["detail"]))
            if s["fix"]:
                out.append("            fix: %s (%s)" % (s["fix"], s["code"]))
    else:
        out.append("host checks: skipped (pass --doctor-json to read `vegajet doctor --json`)")
    m = plan["model"]
    p = m["plan"] or {}
    out.append("cards : %s" % plan["card_summary"])
    out.append("model : %s -> %s, %.0f tok/s, quality %.1f%%"
               % (m["display_name"], p.get("quant", "?"), p.get("tok_s", 0.0),
                  p.get("quality_retention", 0.0) * 100.0))
    out.append("config: %s%s" % (plan["config"]["path"],
                                 "" if not plan["dry_run"] else "  (would write)"))
    if plan["unit"]["install"]:
        out.append("unit  : %s%s" % (plan["unit"]["path"],
                                     "" if not plan["dry_run"] else "  (would write)"))
    dfix = plan.get("doctor_fix") or {"status": "disabled"}
    if dfix.get("status") == "ok":
        doc = dfix.get("plan") or {}
        fixes = doc.get("fixes") or []
        out.append("doctor fix (dry run): %d fix(es), %d need root"
                   % (len(fixes), doc.get("pending_root", 0)))
        for fix in fixes:
            if fix.get("scope") == "root":
                action = "run as root: %s" % (fix.get("command") or ("write " + str(fix.get("path"))))
            else:
                action = "user-level: %s" % fix.get("path")
            out.append("  [%s] %-14s %s" % (fix.get("code"), fix.get("check"), action))
    elif dfix.get("status") in ("skipped", "error"):
        out.append("doctor fix: %s (%s)" % (dfix.get("status"), dfix.get("reason") or dfix.get("error")))
    pull = plan.get("pull") or {"status": "disabled"}
    if pull.get("status") != "disabled":
        out.append("pull  : %s %s -> %s%s"
                   % (pull.get("model"), pull.get("quant"), pull.get("file"),
                      "  (present)" if pull.get("status") == "present"
                      else "  (would download)" if plan["dry_run"] else ""))
    if applied:
        out.append("wrote : %s" % ", ".join(applied))
    out.append("next:")
    for s in plan["next_steps"]:
        out.append("  " + s)
    return "\n".join(out)


def main(argv=None):
    args = parse_args(argv)
    env = os.environ
    try:
        plan = build_plan(args, env)
        applied = apply_plan(plan, args) if args.yes else []
        if args.json:
            doc = dict(plan)
            doc["applied"] = applied
            print(json.dumps(doc, indent=2, sort_keys=False))
        else:
            print(render_text(plan, applied))
        if plan["worst_host_status"] == "fail":
            print("vegajet setup: a host check failed; fix it before serving (see above)",
                  file=sys.stderr)
            return EXIT_HOST_FAIL
        return EXIT_OK
    except SetupError as e:
        print("vegajet setup: %s" % e, file=sys.stderr)
        return e.rc


if __name__ == "__main__":
    sys.exit(main())
