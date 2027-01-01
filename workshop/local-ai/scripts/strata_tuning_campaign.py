#!/usr/bin/env python3
# Historical 150 W-era campaign; not current rig policy. See RIG-POLICY.md.
"""Sequential Strata config-trial campaign for session 203a98: workers phase, then options phase.

Every arm runs through the mandatory recorder (scripts/bench_record.py run --kind config-test) with the
isolated trial runner (scripts/strata_tuning_trial.py), one arm at a time, on the dedicated transient unit
strata-trial-203a98 / port 18081. The campaign never modifies the production config
(strata-flash-next-coder.json), never starts the production service, and never clears a guard latch.

Rules implemented here (parent directives 2026-11-11):
- Run ids are minute precision: <UTCyyyymmddThhmmZ>-203a98-<label> (%Y%m%dT%H%MZ, NO seconds); the label
  suffix keeps ids unique within a campaign and the filesystem check prevents any reuse.
- Outer per-arm deadline follows the runner's envelope (runner owner table): default 450 s
  (WORK_S 200 / RuntimeMaxSec 240), --long-context 480 s (360 / 400), --soak-seconds 600 -> 960 s
  (840 / 880); arm_timeout() asserts the deadline still outlasts the runner's exposed constants.
  On timeout the campaign stops only the owned unit/container (strata-trial-203a98), never touches
  latches.
- Coolgate before every arm: all six temperatures (edge, junction, HBM, VR_GFX, VR_SOC, VR_MEM) < 55 C,
  blower > 1000 rpm, power cap unchanged, guard heartbeat fresh; bounded at 120 s, sleep-polled (no busy
  loop). A coolgate failure stops the campaign.
- One knob per arm; composite arms carry explicit dependencies (swizzle+reduce12 requires swizzle;
  batch arms require --batch-mtp; GR_SPLIT requires the current FAST default source).
- Batch is enabled via config "parallel": 2 (the server turns it into --batch 2) plus --batch-mtp; the
  max context must stay 262208 - a shrunk context rejects the arm.
- Verdicts: SMOKE (arm ran, quality passed, hardware healthy), REJECT (candidate quality/config failure
  while hardware stayed healthy; continues, but a baseline REJECT halts the campaign), INCONCLUSIVE
  (clock collapse, thermal stop, telemetry/cleanup failure, timeout, latch, refusal - stops the campaign).
  No gain claims are made here: SMOKE means the arm passed the short smoke gate, not that it is better
  than its control; pairing against a repeated control is the parent's step.
- Quality scope note: the trial's correctness probe is one arithmetic JSON and ~4K-token record prompts.
  These are a short smoke gate only - NOT sufficient promotion evidence for options like prefill 8192 /
  KV streaming / CPU share (a longer ~32K context case and stronger numerical quality are the parent's
  next step). Every summary record carries quality_scope=short-smoke-gate-only.
- Tokens/joule: trapezoid integral of the MI50 power1_input samples over the trial's perf-phase
  telemetry timestamps (the request intervals available in telemetry.jsonl). GPU power only - no CPU
  energy is invented.

CLI:  python3 scripts/strata_tuning_campaign.py --phase workers|options --cap-w 100|125|150
        --out $HOME/local-ai/results/tuning-203a98 [--repeat]

Exit codes: 0 = campaign completed; 2 = campaign stopped early (hardware/cleanup/latch/blocker).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("$HOME/local-ai")
SCRIPTS = ROOT / "scripts"
RUNS = ROOT / "results" / "runs"
PROD_CONFIG = ROOT / "strata-flash-next-coder.json"
SESSION = "203a98"
TRIAL_UNIT = "strata-trial-203a98"
TRIAL_CONTAINER = "strata-trial-203a98"
PORT = 18081
ENGINE_PATH = "$HOME/src/strata-0.2.12/build-gfx906/strata"
CTX_TARGET = 262208                      # production --max-context; batch arms must not shrink it

ARM_TIMEOUT_S = 450.0                    # parent: 450, to outlast the trial's own cleanup
COOLGATE_BUDGET_S = 120.0                # bounded cooldown wait
COOLGATE_POLL_S = 5.0                    # sleep-poll, never a busy loop
TEMP_GATE_C = 55.0                       # all six temps below this
RPM_GATE = 1000.0                        # blower above this
HB_FRESH_S = 5.0                         # must equal the runner's HB_MAX_S (safety_reason refuses >5 s)

KEYS = ("edge", "junction", "hbm", "power", "sclk", "mclk", "busy", "vrgfx", "vrsoc", "vrmem", "rpm")
TEMPS = ("edge", "junction", "hbm", "vrgfx", "vrsoc", "vrmem")
QUALITY_FAIL_REASONS = {
    "correctness output did not match the required JSON exactly",
    "incomplete or failed performance response",
    "work deadline exceeded",
}
WORKERS_DEFAULT = (15, 11, 11, 15, 8, 12)      # repeats of 11 and 15 inline
WORKERS_REPEAT = (15, 11)                       # what --repeat appends
QUALITY_SCOPE = "short-smoke-gate-only"         # not promotion evidence (parent directive)


# ---------------- small helpers ----------------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def sh(args: list[str], timeout: float = 30.0) -> str:
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "").strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def sh_checked(args: list[str], timeout: float = 30.0) -> tuple[int, str, str]:
    """(exit_code, stdout, stderr); -1 exit means the call itself failed. Callers must treat a
    failed inspection as a failure, never as absence."""
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "").strip(), (r.stderr or "").strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, "", str(exc)


def trial_module():
    """Lazy import: tests never need it, and importing it touches no GPU/unit/container."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import strata_tuning_trial as t
    assert t.KEYS == KEYS, "trial KEYS drift: campaign coolgate mapping is stale"
    assert HB_FRESH_S <= t.HB_MAX_S, "campaign heartbeat gate must not be looser than the runner's HB_MAX_S"
    return t


# ---------------- pure config mutation ----------------

def set_arg(args: list, flag: str, value: str) -> list:
    """Replace a flag's value in place, or append flag+value. Never mutates the input list."""
    args = list(args)
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            args[i + 1] = value
            return args
    return args + [flag, value]


def apply_mutation(cfg: dict, m: dict) -> None:
    """One declared mutation on a trial config: arg (replace/append), env, or config key."""
    if "arg" in m:
        if "value" in m:
            cfg["args"] = set_arg(cfg["args"], m["arg"], m["value"])
        else:
            cfg["args"] = [a for a in cfg["args"] if a != m["arg"]] + [m["arg"]]
    elif "env" in m:
        cfg.setdefault("env", {})[m["env"]] = m["value"]
    elif "config" in m:
        key, value = m["config"]
        cfg[key] = value
    else:
        raise ValueError(f"unknown mutation {m!r}")


def build_trial_config(prod: dict, arm: dict, rundir: Path) -> dict:
    """Deep-copy the production config, isolate it (container name, port, log), then apply the arm.

    The production dict and its file are never touched. Batch arms never touch --max-context:
    a silent context shrink is a reject condition checked against the verdict.
    """
    cfg = json.loads(json.dumps(prod))
    cfg["host"] = "127.0.0.1"
    cfg["port"] = PORT
    cfg["log"] = str(Path(rundir) / "engine.log")
    cfg.pop("parallel", None)
    env = dict(cfg.get("env") or {})
    env["STRATA_CONTAINER_NAME"] = TRIAL_CONTAINER
    cfg["env"] = env
    for m in arm.get("requires") or []:
        apply_mutation(cfg, m)
    if arm.get("knob"):
        apply_mutation(cfg, arm["knob"])
    return cfg


# ---------------- arm definitions ----------------

def worker_arms(cap_w: int, repeat: bool = False) -> list[dict]:
    order = list(WORKERS_DEFAULT) + (list(WORKERS_REPEAT) if repeat else [])
    seen: dict[int, int] = {}
    arms = []
    for n in order:
        seen[n] = seen.get(n, 0) + 1
        label = f"w{n}" if seen[n] == 1 else f"w{n}-{seen[n]}"
        arms.append({
            "phase": "workers", "label": label, "batch": False, "check": None,
            "knob": {"arg": "--pool-workers", "value": str(n)}, "requires": [],
            "pairs_with": "w15",
            "purpose": f"One knob: --pool-workers {n} vs the 15-worker control; model unchanged, {cap_w}W cap",
        })
    return arms


def _prod_args(prod: dict) -> list:
    return list(prod.get("args") or [])


def kv_int8_check(prod: dict):
    args = _prod_args(prod)
    for i, a in enumerate(args):
        if a == "--kv" and i + 1 < len(args) and args[i + 1] == "int8":
            return True, None
    return False, "gfx906 query swizzle requires --kv int8 (production has it)"


def gr_split_check(prod: dict):
    """STRATA_GR_SPLIT builds on the FAST default source: FAST must be the current default on gfx906.
    FAST is on by default on HIP (gr_fast() == true unless STRATA_GR_FAST=0) and the split's K-split
    down needs bf16 rows (no STRATA_HC_REQ8)."""
    env = prod.get("env") or {}
    for key in ("STRATA_GR_FAST", "STRATA_HC_REQ8"):
        if key in env and str(env[key]).strip() not in ("", "1"):
            return False, f"{key}={env[key]} overrides the FAST default source (required for GR_SPLIT)"
    return True, "FAST default source active (STRATA_GR_FAST unset on HIP/gfx906)"


def option_arms(cap_w: int) -> list[dict]:
    def mk(label, knob, purpose, pairs="baseline", requires=(), check=None, batch=False):
        return {"phase": "options", "label": label, "knob": knob, "requires": list(requires),
                "pairs_with": pairs, "check": check, "batch": batch, "purpose": purpose}

    return [
        mk("baseline", None,
           f"Options control: unchanged production config ({cap_w}W cap); paired control for every single-knob arm"),
        mk("adapt4", {"arg": "--adapt-every", "value": "4"},
           "One knob: --adapt-every 4 (production 0)"),
        mk("swizzle", {"env": "STRATA_GFX906_ATTN_QUERY_SWIZZLE", "value": "1"},
           "One knob: gfx906 INT8 query swizzle", check=kv_int8_check),
        mk("swizzle-reduce12", {"env": "STRATA_GFX906_ATTN_REDUCE12", "value": "1"},
           "One knob: attention reduce12 on top of query swizzle", pairs="swizzle",
           requires=[{"env": "STRATA_GFX906_ATTN_QUERY_SWIZZLE", "value": "1"}], check=kv_int8_check),
        mk("gr-split", {"env": "STRATA_GR_SPLIT", "value": "1"},
           "One knob: gfx906 GR split (K-split down on the FAST default)", check=gr_split_check),
        mk("cpu-share-auto", {"env": "STRATA_PREFILL_CPU_SHARE", "value": "auto"},
           "One knob: prefill CPU share auto (explicit env; HIP/gfx906 default-off, opt-in arms it)"),
        mk("kv-q4-0", {"arg": "--kv", "value": "q4_0"},
           "One knob: --kv q4_0 (production int8)"),
        mk("kv-resident-32768", {"arg": "--kv-resident", "value": "32768"},
           "One knob: KV streaming --kv-resident 32768; doubles as the streamedKV control"),
        mk("lookup-chain2", {"arg": "--lookup-chain", "value": "2"},
           "One knob: --lookup-chain 2"),
        mk("lookup-max6", {"arg": "--lookup-max-t", "value": "6"},
           "One knob: --lookup-max-t 6 (production 4)"),
        mk("prefill8192", {"arg": "--prefill", "value": "8192"},
           "One knob: --prefill 8192 (production 4096)"),
        mk("batch2-mtp", {"config": ("parallel", 2)},
           "One knob: parallel 2 with required --batch-mtp; same context (--max-context 262208, no silent shrink)",
           requires=[{"arg": "--batch-mtp"}], batch=True),
        mk("streamkv-batch2", {"config": ("parallel", 2)},
           "One knob: parallel 2 on streamedKV; required --batch-mtp and --kv-resident 32768; same context",
           pairs="kv-resident-32768",
           requires=[{"arg": "--batch-mtp"}, {"arg": "--kv-resident", "value": "32768"}], batch=True),
    ]


def arm_definitions(phase: str, cap_w: int, repeat: bool = False) -> list[dict]:
    if phase == "workers":
        return worker_arms(cap_w, repeat)
    if phase == "options":
        return option_arms(cap_w)
    raise ValueError(f"unknown phase {phase!r}")


# ---------------- ids and command construction ----------------

def arm_timeout(trial_mod, long_context: bool = False, soak_seconds: int = 0) -> float:
    """Outer per-arm deadline for the runner's envelope plus cleanup margin, per the runner owner:
    default 450 (200/240), --long-context 480 (360/400), --soak-seconds 600 -> 960 (840/880).
    The runner's mode_budget() (soak > long-context > default) is the single source of truth when
    exposed; otherwise the individual constants are read with the same precedence. The deadline
    must strictly outlast both work_s and runtime_max_s - drift fails loudly, never silently."""
    budget = getattr(trial_mod, "mode_budget", None)
    if callable(budget):
        work, runtime_max = (float(v) for v in budget(bool(long_context), int(soak_seconds)))
    elif soak_seconds:
        work = float(getattr(trial_mod, "SOAK_WORK_S", 840.0))
        runtime_max = float(getattr(trial_mod, "SOAK_RUNTIME_MAX_S", 880.0))
    elif long_context:
        work = float(getattr(trial_mod, "LONG_WORK_S", 360.0))
        runtime_max = float(getattr(trial_mod, "LONG_RUNTIME_MAX_S", 400.0))
    else:
        work = float(getattr(trial_mod, "WORK_S", 200.0))
        runtime_max = float(getattr(trial_mod, "RUNTIME_MAX_S", 0.0) or (work + 40.0))
    table = ARM_TIMEOUT_SOAK_S if soak_seconds else (ARM_TIMEOUT_LONG_CTX_S if long_context else ARM_TIMEOUT_S)
    if table <= max(work, runtime_max):
        raise AssertionError(f"outer deadline {table} s no longer outlasts the runner envelope "
                             f"work_s={work} runtime_max_s={runtime_max}")
    return table


def make_run_id(now_dt: dt.datetime, label: str, used: set, exists) -> str:
    """Minute-precision id <UTCyyyymmddThhmmZ>-203a98-<label>; bump by one minute on any collision."""
    now = now_dt
    for _ in range(120):
        rid = f"{now.strftime('%Y%m%dT%H%MZ')}-{SESSION}-{label}"
        if rid not in used and not exists(rid):
            used.add(rid)
            return rid
        now += dt.timedelta(minutes=1)
    raise RuntimeError(f"no free run id for label {label!r}")


def arm_command(rid: str, cfg_path: Path, rundir: Path, arm: dict, cap_w: int) -> list[str]:
    flags = f"one knob: {arm['purpose']} | pairs_with={arm['pairs_with']} | quality_scope={QUALITY_SCOPE}"
    trial = ["python3", "scripts/strata_tuning_trial.py",
             "--config", str(cfg_path), "--out", str(rundir), "--cap-w", str(cap_w)]
    if arm.get("long_context"):
        trial.append("--long-context")
    if arm.get("soak_seconds"):
        trial += ["--soak-seconds", str(arm["soak_seconds"])]
    return ["python3", "scripts/bench_record.py", "run",
            "--id", rid, "--session", SESSION, "--purpose", arm["purpose"],
            "--kind", "config-test", "--engine", ENGINE_PATH,
            "--config", str(cfg_path), "--flags", flags, "--interval", "1",
            "--"] + trial


# ---------------- coolgate ----------------

def gate_ok(sample: dict, cap_w: int, cap_start: float, hb_age: float) -> tuple[bool, str]:
    for k in TEMPS:
        v = sample.get(k)
        if v is None:
            return False, f"{k} unreadable"
        if v >= TEMP_GATE_C:
            return False, f"{k}={v:.0f}C >= {TEMP_GATE_C:.0f}C"
    rpm = sample.get("rpm")
    if rpm is None or rpm <= RPM_GATE:
        return False, f"blower {rpm} rpm <= {RPM_GATE}"
    cap = sample.get("cap_w")
    if cap is None or abs(cap - cap_w) > 1e-6:
        return False, f"power cap {cap} W != {cap_w} W"
    if abs(cap - cap_start) > 1e-6:
        return False, f"power cap changed from campaign start ({cap_start} -> {cap})"
    if hb_age > HB_FRESH_S:
        return False, f"guard heartbeat stale ({hb_age:.0f}s > {HB_FRESH_S:.0f}s)"
    return True, ""


def coolgate_wait(t, cap_w: int, cap_start: float,
                  budget_s: float = COOLGATE_BUDGET_S, poll_s: float = COOLGATE_POLL_S):
    """Sleep-poll (never a busy loop) until the six temps, blower, cap and heartbeat gate pass."""
    t0 = time.monotonic()
    while True:
        hwmon, devdir = t._guard().find_mi50()
        if not hwmon:
            return False, "MI50 hwmon not found", time.monotonic() - t0
        sample = t._guard().read_sample(hwmon, devdir)
        if sample is None:
            return False, "telemetry read failed", time.monotonic() - t0
        d = dict(zip(KEYS, sample))
        d["cap_w"] = t.read_cap(hwmon)
        ok, why = gate_ok(d, cap_w, cap_start, t.hb_age())
        if ok:
            return True, "", time.monotonic() - t0
        if time.monotonic() - t0 >= budget_s:
            return False, why, budget_s
        time.sleep(poll_s)


# ---------------- classification, metrics, energy ----------------

def classify(verdict: dict, arm: dict, is_baseline: bool, ctx_target: int = CTX_TARGET):
    """(name, reason, stop_campaign) per the campaign rules above."""
    outcome = verdict.get("outcome")
    reason = verdict.get("reason")
    th = verdict.get("telemetry_health") or {}
    qp = verdict.get("quality_pass")
    hw_fail = th.get("fail_reason")
    pin = th.get("pin_max_s") or 0
    if hw_fail or pin > 0 or outcome in (None, "aborted") or \
            (isinstance(reason, str) and reason.startswith("cleanup failed")) or \
            (outcome != "pass" and reason not in QUALITY_FAIL_REASONS and qp is not False):
        return "INCONCLUSIVE", reason or "inconclusive (infrastructure/hardware)", True
    if outcome == "pass" and qp is True:
        if not (th.get("samples") or 0):
            return "INCONCLUSIVE", "no healthy telemetry samples", True
        ctx = ((verdict.get("status") or {}).get("context") or {}).get("native")
        if arm.get("batch") and ctx is not None and ctx != ctx_target:
            return "REJECT", f"context shrunk to {ctx} (expected {ctx_target})", False
        return "SMOKE", reason, False
    if reason in QUALITY_FAIL_REASONS or qp is False:
        return "REJECT", reason or "quality gate failed", is_baseline
    return "INCONCLUSIVE", reason or "inconclusive", True


def metrics_from_verdict(v: dict) -> dict:
    out: dict = {}
    th = v.get("telemetry_health") or {}
    for k in ("samples", "pin_max_s", "edge_max", "junction_max", "hbm_max", "vrgfx_max", "vrsoc_max",
              "vrmem_max", "rpm_min", "rpm_max"):
        if th.get(k) is not None:
            out[k] = th[k]
    perf = [r for r in (v.get("perf") or []) if isinstance(r, dict)]
    lt = [r["log_timings"] for r in perf if isinstance(r.get("log_timings"), dict)]
    pre = [x["prefill"] for x in lt if isinstance(x.get("prefill"), (int, float))]
    dec = [x["decode"] for x in lt if isinstance(x.get("decode"), (int, float))]
    ttft = [r["ttft_s"] for r in perf if isinstance(r.get("ttft_s"), (int, float))]
    wall = [r["wall_s"] for r in perf if isinstance(r.get("wall_s"), (int, float))]
    if pre:
        out["prefill_tps_mean"] = round(sum(pre) / len(pre), 2)
    if dec:
        out["decode_tps_mean"] = round(sum(dec) / len(dec), 2)
    if ttft:
        out["ttft_s_mean"] = round(sum(ttft) / len(ttft), 3)
    if wall:
        out["wall_s_total"] = round(sum(wall), 3)
    pt = sum(int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in perf)
    ct = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in perf)
    out["prompt_tokens"] = pt
    out["completion_tokens"] = ct
    out["quality_pass"] = 1 if v.get("quality_pass") else 0
    return out


def perf_energy(telemetry_path: Path, gap_s: float = 2.0):
    """GPU-only energy: trapezoid integral of MI50 power1_input over the trial's perf-phase samples
    in telemetry.jsonl. None where unavailable. No tokens/joule figure is derived here: the
    perf-phase window does not exactly cover the requests (review blocker)."""
    rows = []
    try:
        with open(telemetry_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if not isinstance(r, dict) or not isinstance(r.get("sample"), dict):
                    continue
                if not str(r.get("phase", "")).startswith("perf"):
                    continue
                ts = r.get("ts")
                p = r["sample"].get("power")
                if isinstance(ts, (int, float)) and isinstance(p, (int, float)):
                    rows.append((float(ts), float(p)))
    except (OSError, ValueError, IndexError, TypeError):
        return None
    if len(rows) < 2:
        return None
    runs, cur = [], [rows[0]]
    for row in rows[1:]:
        if row[0] - cur[-1][0] <= gap_s:
            cur.append(row)
        else:
            runs.append(cur)
            cur = [row]
    runs.append(cur)
    energy, interval = 0.0, 0.0
    for run in runs:
        if len(run) < 2:
            continue
        energy += sum(0.5 * (p0 + p1) * (t1 - t0) for (t0, p0), (t1, p1) in zip(run, run[1:]))
        interval += run[-1][0] - run[0][0]
    out = {"energy_j_gpu": round(energy, 2), "interval_s": round(interval, 2), "n_samples": len(rows)}
    return out


# ---------------- per-arm execution ----------------

def parse_unit_ts(text: str):
    """systemctl ActiveEnterTimestamp like 'Thu 2026-11-11 22:08:18 UTC'; None if unparseable."""
    try:
        return dt.datetime.strptime(text.strip(), "%a %Y-%m-%d %H:%M:%S UTC").replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def parse_container_ts(text: str):
    """docker StartedAt like '2026-11-11T22:08:18.123456789Z'; None if unparseable."""
    try:
        return dt.datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def ownership_decision(unit_ts, container_ts, started_utc, unit_inspect_ok: bool,
                       container_inspect_ok: bool):
    """(cleanup_needed, problem): cleanup only with this arm's own start timestamps. An inspection
    that could not be made is a problem, never absence; preexisting resources are never touched."""
    if not unit_inspect_ok:
        return False, "unit inspection failed"
    if not container_inspect_ok:
        return False, "container inspection failed"
    if unit_ts is None and container_ts is None:
        return False, None
    if unit_ts is not None and unit_ts < started_utc:
        return False, f"unit {TRIAL_UNIT} predates this arm ({unit_ts:%Y-%m-%dT%H:%M:%SZ}); refusing cleanup"
    if container_ts is not None and container_ts < started_utc:
        return False, (f"container {TRIAL_CONTAINER} predates this arm "
                       f"({container_ts:%Y-%m-%dT%H:%M:%SZ}); refusing cleanup")
    return True, None


def ownership(t, started_utc: dt.datetime) -> tuple[bool, str | None]:
    """Inspect the unit and container start times. A failed inspection is reported as a problem,
    never as absence; 'could not be found' / empty listings are absence."""
    code, out, err = sh_checked(["systemctl", "--user", "show", "-p", "ActiveEnterTimestamp",
                                 "--value", TRIAL_UNIT])
    unit_ts, unit_problem = None, None
    if code == 0 and out:
        unit_ts = parse_unit_ts(out)
        if unit_ts is None:
            unit_problem = f"unparseable unit start timestamp: {out!r}"
    elif code != 0 and "not be found" not in (err or ""):
        unit_problem = f"unit inspection failed (exit {code}): {err or out}"
    code, out, err = sh_checked(["sudo", "-n", "docker", "ps", "-a", "--filter",
                                 f"name=^/{TRIAL_CONTAINER}$", "--format", "{{.State.StartedAt}}"])
    container_ts, container_problem = None, None
    if code != 0:
        container_problem = f"container inspection failed (exit {code}): {err or out}"
    elif out:
        container_ts = parse_container_ts(out.splitlines()[0])
        if container_ts is None:
            container_problem = f"unparseable container start timestamp: {out!r}"
    return ownership_decision(unit_ts, container_ts, started_utc,
                              unit_problem is None, container_problem is None)


def cleanup_and_verify(t, started_utc: dt.datetime) -> list[str]:
    """Clean up exactly the unit/container THIS arm started (ownership proven by start timestamps),
    then verify absence with checked inspections. Preexisting resources are never touched and an
    inspection failure is an error, not absence. Never latches."""
    need, why = ownership(t, started_utc)
    if why:
        return [why]
    errors = []
    if need:
        errors = list(t.cleanup())
        time.sleep(1.0)
    code, out, err = sh_checked(["systemctl", "--user", "is-active", TRIAL_UNIT])
    if code in (0, 3) and out in ("active", "inactive", "failed", "unknown"):
        if out == "active":
            errors.append(f"unit {TRIAL_UNIT} still active after cleanup")
    else:
        errors.append(f"unit verification failed (exit {code}: {out or err})")
    code, out, err = sh_checked(["sudo", "-n", "docker", "ps", "-a", "--filter",
                                 f"name=^/{TRIAL_CONTAINER}$", "--format", "{{.Names}}"])
    if code != 0:
        errors.append(f"container verification failed (exit {code}): {err or out}")
    elif out:
        errors.append(f"container {out} still present after cleanup")
    return errors


def find_trial_pid(cfg_path: Path, proc_root: Path = Path("/proc")) -> int | None:
    """Exact argv match (never a regex) for THIS arm's trial process."""
    target = str(cfg_path).encode()
    for proc in proc_root.glob("[0-9]*"):
        try:
            argv = (proc / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if b"strata_tuning_trial.py" not in argv:
            continue
        try:
            i = argv.index(b"--config")
        except ValueError:
            continue
        if i + 1 < len(argv) and argv[i + 1] == target:
            return int(proc.name)
    return None


def reap_trial_child(cfg_path: Path, budget_s: float = 15.0) -> bool:
    """Terminate exactly this arm's trial process GROUP (the trial is its own session leader), then
    verify it is gone within a bounded budget. False only when it could not be reaped."""
    pid = find_trial_pid(cfg_path)
    if pid is None:
        return True
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    deadline = time.monotonic() + budget_s
    while time.monotonic() < deadline:
        if find_trial_pid(cfg_path) is None:
            return True
        time.sleep(0.5)
    return False


def recorder_closed(manifest_path: Path) -> bool:
    """True only when the recorder finished (a final status), never while missing or still running."""
    try:
        status = json.loads(manifest_path.read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError):
        return False
    return status in ("done", "failed", "aborted", "tripped")


def capture_engine_log(rundir: Path, since_utc: str) -> None:
    """The server writes engine output to config.log; append the unit's journal for anything it missed
    (server stdout, refusal lines). Bounded to this arm via --since."""
    out = sh(["journalctl", "--user", "-u", TRIAL_UNIT, "--no-pager", "-o", "cat", "--since", since_utc])
    if not out:
        return
    p = rundir / "engine.log"
    try:
        if p.exists():
            with open(p, "a", encoding="utf-8") as f:
                f.write("\n---- journal ----\n" + out + "\n")
        else:
            p.write_text(out + "\n", encoding="utf-8")
    except OSError:
        pass


def run_one_arm(t, arm, cap_w, cap_start, prod_hash0, out_root, state) -> tuple[dict, bool]:
    """Run one arm end to end; returns (summary_record, stop_campaign)."""
    started = dt.datetime.now(dt.timezone.utc)
    rec = {"phase": arm["phase"], "label": arm["label"], "purpose": arm["purpose"],
           "knob": arm["knob"], "requires": arm["requires"] or None, "pairs_with": arm["pairs_with"],
           "cap_w": cap_w, "quality_scope": QUALITY_SCOPE, "verdict": None, "quality_pass": None,
           "reason": None, "metrics": {}, "energy": None, "run_id": None, "coolgate_s": None,
           "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"), "finished_utc": None,
           "prod_sha256": prod_hash0}
    stop = False

    def finish(name, reason, why_stop):
        rec["verdict"] = name
        rec["reason"] = reason
        rec["finished_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        print(json.dumps(rec), flush=True)
        return why_stop

    if t.latch_present():
        rec["reason"] = "guard latch present (TRIPPED/NO-GPU-STOP): refusing; never cleared"
        return rec, finish("INCONCLUSIVE", rec["reason"], True)
    if sha256(PROD_CONFIG) != prod_hash0:
        rec["reason"] = "production config changed mid-campaign; halting"
        return rec, finish("INCONCLUSIVE", rec["reason"], True)
    if arm.get("check"):
        ok, why = arm["check"](json.loads(PROD_CONFIG.read_text()))
        if not ok:
            rec["reason"] = f"blocked: {why}"
            return rec, finish("blocked", rec["reason"], False)

    ok, why, waited = coolgate_wait(t, cap_w, cap_start)
    rec["coolgate_s"] = round(waited, 1)
    if not ok:
        rec["reason"] = f"coolgate failed after {waited:.0f}s: {why}"
        return rec, finish("INCONCLUSIVE", rec["reason"], True)

    rid = make_run_id(dt.datetime.now(dt.timezone.utc), arm["label"], state["used"],
                      lambda r: (RUNS / r).exists())
    rundir = RUNS / rid
    cfg_path = out_root / f"{rid}.json"
    rec["run_id"] = rid
    rec["run_dir"] = str(rundir)
    rec["trial_config"] = str(cfg_path)
    cfg = build_trial_config(json.loads(PROD_CONFIG.read_text()), arm, rundir)
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    outer = arm_timeout(t, bool(arm.get("long_context")), int(arm.get("soak_seconds") or 0))
    rec["outer_timeout_s"] = outer
    cmd = arm_command(rid, cfg_path, rundir, arm, cap_w)
    timed_out = False
    interrupted = False
    reap_failed = False
    code = None
    p = None
    try:
        p = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True)
        code = p.wait(timeout=outer)
    except OSError as exc:
        rec["reason"] = f"failed to start bench_record: {type(exc).__name__}: {exc}"
        return rec, finish("INCONCLUSIVE", rec["reason"], True)
    except subprocess.TimeoutExpired:
        timed_out = True
        p.terminate()                      # SIGTERM: bench_record aborts its child, then closes the run
        try:
            code = p.wait(60)
        except subprocess.TimeoutExpired:
            p.kill()
            code = p.wait()
            # reap exactly this arm's trial process group (exact argv, never a regex, never latches)
            reap_failed = not reap_trial_child(cfg_path)
    except KeyboardInterrupt:
        interrupted = True
        try:
            if p is not None:
                p.terminate()
                code = p.wait(60)
        except Exception:
            if p is not None:
                p.kill()
                code = p.wait()
    since = started.strftime("%Y-%m-%d %H:%M:%S")

    cleanup_errors = cleanup_and_verify(t, started)
    if reap_failed:
        cleanup_errors.append("failed to reap this arm's trial process group")
    capture_engine_log(rundir, since)
    if interrupted:
        rec["reason"] = "campaign interrupted by signal; owned unit/container cleaned"
        return rec, finish("INCONCLUSIVE", rec["reason"], True)
    if cleanup_errors:
        rec["reason"] = "cleanup failure: " + "; ".join(cleanup_errors)
        return rec, finish("INCONCLUSIVE", rec["reason"], True)
    if timed_out:
        rec["reason"] = f"arm timed out at {outer:.0f}s; owned unit/container cleaned"
        return rec, finish("INCONCLUSIVE", rec["reason"], True)

    if not recorder_closed(rundir / "manifest.json"):
        rec["reason"] = f"recorder did not close the run (exit {code}); artifacts preserved in {rundir}"
        return rec, finish("INCONCLUSIVE", rec["reason"], True)
    vpath = rundir / "verdict.json"
    if not vpath.exists():
        rec["reason"] = f"no trial verdict (bench_record exit {code}); artifacts preserved in {rundir}"
        return rec, finish("INCONCLUSIVE", rec["reason"], True)
    verdict = json.loads(vpath.read_text(encoding="utf-8"))
    rec["quality_pass"] = verdict.get("quality_pass")
    rec["metrics"] = metrics_from_verdict(verdict)
    rec["energy"] = perf_energy(rundir / "telemetry.jsonl")

    name, reason, stop = classify(verdict, arm, arm["label"] == "baseline")
    if reason:
        rec["reason"] = reason

    # record the arm in the mandatory recorder with measured values (no gain claims here)
    kv = ["quality_pass=1" if rec["quality_pass"] else "quality_pass=0"]
    for k, v in rec["metrics"].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "quality_pass":
            kv.append(f"{k}={v}")
    if rec["energy"] and rec["energy"].get("energy_j_gpu") is not None:
        kv.append(f"energy_j_gpu={rec['energy']['energy_j_gpu']}")
    note = f"campaign 203a98 {arm['phase']} arm {arm['label']}; pairs_with={arm['pairs_with']}; " \
           f"{QUALITY_SCOPE}; no gain claim"
    try:
        res = subprocess.run(["python3", "scripts/bench_record.py", "result", "--id", rid,
                              "--verdict", name, "--note", note] + kv, cwd=ROOT, timeout=120, check=False)
    except subprocess.TimeoutExpired:
        rec["reason"] = "recorder result write timed out; artifacts preserved"
        return rec, finish("INCONCLUSIVE", rec["reason"], True)
    if res.returncode != 0:
        rec["reason"] = f"recorder result write failed (exit {res.returncode}); artifacts preserved"
        return rec, finish("INCONCLUSIVE", rec["reason"], True)
    return rec, finish(name, rec["reason"], stop)


# ---------------- campaign driver ----------------

def run_campaign(phase: str, cap_w: int, out_root: Path, repeat: bool) -> int:
    t = trial_module()
    out_root.mkdir(parents=True, exist_ok=True)
    summary = out_root / "summary.jsonl"
    prod_hash0 = sha256(PROD_CONFIG)
    hwmon, devdir = t._guard().find_mi50()
    if not hwmon:
        print("campaign start: MI50 hwmon not found; stopping", flush=True)
        return 2
    cap_start = t.read_cap(hwmon)
    if cap_start is None:
        print("campaign start: power cap unreadable; stopping", flush=True)
        return 2
    if t.latch_present():
        print("campaign start: guard latch present; refusing (never cleared)", flush=True)
        return 2
    arms = arm_definitions(phase, cap_w, repeat)
    state = {"used": set()}
    stopped, reason = False, None
    for arm in arms:
        try:
            rec, stop = run_one_arm(t, arm, cap_w, cap_start, prod_hash0, out_root, state)
        except KeyboardInterrupt:
            rec = {"phase": arm["phase"], "label": arm["label"], "verdict": "INCONCLUSIVE",
                   "reason": "campaign interrupted by signal", "run_id": None,
                   "started_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "finished_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "quality_scope": QUALITY_SCOPE, "cap_w": cap_w}
            stop = True
        with open(summary, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if stop:
            stopped, reason = True, rec["reason"]
            break
    final_hash = sha256(PROD_CONFIG)
    same = final_hash == prod_hash0
    print(json.dumps({"campaign": "stopped" if stopped else "completed",
                      "phase": phase, "cap_w": cap_w,
                      "production_config_unchanged": same,
                      "prod_sha256": final_hash,
                      "stop_reason": reason, "summary": str(summary)}), flush=True)
    if not same:
        print("HARD STOP: production config hash changed during the campaign!", flush=True)
        return 2
    return 2 if stopped else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", required=True, choices=("workers", "options"))
    ap.add_argument("--cap-w", required=True, type=int, choices=(100, 125, 150))
    ap.add_argument("--out", required=True, help="campaign root (e.g. $HOME/local-ai/results/tuning-203a98)")
    ap.add_argument("--repeat", action="store_true",
                    help="workers phase only: append the repeat pair (15, 11) after the default order 15,11,11,15,8,12")
    a = ap.parse_args(argv)
    if a.repeat and a.phase != "workers":
        ap.error("--repeat applies to the workers phase only")
    return run_campaign(a.phase, a.cap_w, Path(a.out), a.repeat)


if __name__ == "__main__":
    sys.exit(main())
