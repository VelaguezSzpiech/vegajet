#!/usr/bin/env python3
"""warm_arms.py: single-load batched multi-arm runner and fast_lab dispatcher.

Example:
  python3 warm_arms.py --engine ds41 --fast-lab --dry-run \
      --arms "base:VAR=0;cand1:VAR=1;cand2:VAR=2" --cmd /path/to/prog --args

* Every arm is validated on the CPU with check.command() before any silicon is touched.
* --dry-run prints the exact single-load gpuq batched execution plan and env sweep string.
* --fast-lab prints and exports VJ_REPO / VJ_FAST_LAB for the selected engine.
* Timing output from a paired base -> cand -> base sweep is parsed into JSON and a Markdown table.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import check  # noqa: E402

ENGINE_PATHS = {
    "nano": {
        "repo": "/srv/dev/projects/m5n-fast",
        "fast_lab": "/srv/dev-bulk/vj-ds41-swarm/fast_lab",
    },
    "hy41": {
        "repo": "/srv/dev/projects/hy41-flash",
        "fast_lab": "/srv/dev-bulk/vj-ds41-swarm/fast_lab",
    },
    "ds41": {
        "repo": "/srv/dev-bulk/vj-ds41-swarm/repo",
        "fast_lab": "/srv/dev-bulk/vj-ds41-swarm/fast_lab",
    },
    "qwen4": {
        "repo": "/srv/dev/projects/qwen4-race",
        "fast_lab": "/srv/dev-bulk/vj-ds41-swarm/fast_lab",
    },
}


def engine_paths(engine: str) -> dict:
    """Return the fast_lab / repo paths for a registered engine."""
    if engine not in ENGINE_PATHS:
        raise ValueError(f"unknown engine {engine!r}; choose one of {', '.join(ENGINE_PATHS)}")
    d = ENGINE_PATHS[engine]
    # Optional per-engine overrides without disturbing VJ_REPO/VJ_FAST_LAB for another engine.
    repo = os.environ.get(f"VJ_{engine.upper()}_REPO", d["repo"])
    fast_lab = os.environ.get(f"VJ_{engine.upper()}_FAST_LAB", d["fast_lab"])
    return {"repo": repo, "fast_lab": fast_lab}


def parse_arms(spec: str) -> list[dict]:
    """Parse 'base:VAR=0;cand1:VAR=1;cand2:VAR=2' into ordered arm records."""
    if not spec or not spec.strip():
        raise ValueError("empty --arms specification")
    arms = []
    seen = set()
    for raw in re.split(r"[;\n]+", spec):
        raw = raw.strip()
        if not raw:
            continue
        if ":" in raw:
            name, rest = raw.split(":", 1)
        else:
            name, rest = raw, ""
        name = name.strip()
        if not name or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError(f"bad arm name in {raw!r}")
        if name in seen:
            raise ValueError(f"duplicate arm name {name!r}")
        seen.add(name)
        env = {}
        # Allow either space or comma separated KEY=VALUE assignments.
        rest = re.sub(r"\s*,\s*(?=[A-Za-z_]\w*=)", " ", rest.strip())
        try:
            toks = shlex.split(rest)
        except ValueError as e:
            raise ValueError(f"bad env assignment in arm {name!r}: {e}") from e
        for tok in toks:
            if "=" not in tok:
                raise ValueError(f"arm {name!r}: expected KEY=VALUE, got {tok!r}")
            k, v = tok.split("=", 1)
            if not re.fullmatch(r"[A-Za-z_]\w*", k):
                raise ValueError(f"arm {name!r}: bad env name {k!r}")
            env[k] = v
        arms.append({
            "name": name,
            "env": env,
            "env_items": sorted(env.items()),
            "env_str": " ".join(f"{k}={v}" for k, v in sorted(env.items())),
        })
    if not arms:
        raise ValueError("empty --arms specification")
    return arms


def _baseline_and_candidates(arms: list[dict]):
    base_idx = next((i for i, a in enumerate(arms) if a["name"] == "base"), 0)
    base = arms[base_idx]
    cands = [a for i, a in enumerate(arms) if i != base_idx]
    return base, cands


def build_sequence(arms: list[dict]) -> list[dict]:
    """Order arms as paired base -> cand1 -> base -> cand2 -> base in one batched execution."""
    base, cands = _baseline_and_candidates(arms)
    if not cands:
        return [base]
    seq = [base]
    for cand in cands:
        seq.extend([cand, base])
    return seq


def build_runner_script(sequence: list[dict], cmd: list[str]) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
    ]
    for idx, arm in enumerate(sequence):
        env_items = " ".join(f"{k}={shlex.quote(v)}" for k, v in arm["env_items"])
        marker = f"[warm-arms] arm {idx} label={arm['name']}"
        lines.append(f"echo {shlex.quote(marker)}")
        command = " ".join(shlex.quote(x) for x in cmd)
        if env_items:
            lines.append(f"env {env_items} {command}")
        else:
            lines.append(command)
    return "\n".join(lines) + "\n"


def nano_sequence(plan_path: str, arms: list[dict]) -> list[dict]:
    """The Nano engine consumes a native interleaved file in one process."""
    if not plan_path or any(a["env"] for a in arms):
        raise ValueError("Nano requires --nano-plan and plain arm names. Set flags inside the native plan.")
    by_name = {a["name"]: a for a in arms}
    names = []
    for line in Path(plan_path).read_text().splitlines():
        words = line.split()
        if words and words[0] == "variant":
            if len(words) < 3 or words[2] not in by_name:
                raise ValueError(f"unlisted or malformed Nano variant: {line}")
            names.append(words[2])
    if not names or set(names) != set(by_name):
        raise ValueError("Nano variants and declared arms differ")
    return [by_name[n] for n in names]


def build_plan(engine: str, arms: list[dict], cmd: list[str], *, cards: str = "0,1,2",
               purpose: str | None = None, desc: str | None = None,
               max_sec: int = 300, nano_plan: str | None = None, wait: int = 30) -> dict:
    paths = engine_paths(engine)
    if engine == "nano":
        if cards != "0,1,2" or not 1 <= max_sec <= 1800 or not 0 <= wait <= 3800:
            raise ValueError("Nano native waves require cards 0,1,2 and bounded lease and wait")
        sequence = nano_sequence(nano_plan, arms)
    else:
        if nano_plan:
            raise ValueError("--nano-plan needs --engine nano")
        sequence = build_sequence(arms)
    labels = [a["name"] for a in sequence]
    env_sweep_items = []
    for a in sequence:
        bits = " ".join(f"{k}={v}" for k, v in a["env_items"])
        env_sweep_items.append(bits or f"{a['name']}:<none>")
    env_sweep = " -> ".join(env_sweep_items)
    base, cands = _baseline_and_candidates(arms)
    pairs = [f"{base['name']} -> {c['name']} -> {base['name']}" for c in cands]
    if engine == "nano":
        # The benchmark reads M5N_FAST_PLAN and switches between arms internally.
        # Pass it after gpuq admission, which restricts the inherited environment.
        pairs = []
        invocation = ["env", f"M5N_FAST_PLAN={Path(nano_plan).absolute()}", *cmd]
        script = "set -eu\nexec " + shlex.join(invocation) + "\n"
    else:
        script = build_runner_script(sequence, cmd)
    gpuq_cmd = [
        "gpuq", "run", "--cards", str(cards),
        "--max-sec", str(max_sec),
        "--purpose", purpose or f"{engine}-warm-arms",
        "--desc", desc or "Single-load paired warm-arms A/B/C sweep with CPU-validated arms",
        "--", "bash", "-c", script,
    ]
    if engine == "nano":
        gpuq_cmd[4:4] = ["--power-cap", "175", "--wait", str(wait), "--stop-on-disconnect"]
    return {
        "engine": engine,
        "VJ_REPO": paths["repo"],
        "VJ_FAST_LAB": paths["fast_lab"],
        "cards": str(cards),
        "arms": [{"name": a["name"], "env": a["env"]} for a in arms],
        "sequence": [{"name": a["name"], "env": a["env"]} for a in sequence],
        "arm_sequence": " -> ".join(labels),
        "warm_arms_arg": ",".join(labels),
        "env_sweep": env_sweep,
        "pairs": pairs,
        "command": cmd,
        "runner_script": script,
        "gpuq_command": gpuq_cmd,
        "single_load": True,
    }


def validate_arms(arms: list[dict], cmd: list[str], *, cwd: str | None = None,
                  ram_gib: int = 8) -> tuple[list[str], list[str]]:
    """Run check.command() on the CPU for every arm before touching silicon."""
    bad, notes = [], []
    if not cmd:
        return ["no --cmd program given"], notes
    # Preserve any leading env assignments in cmd while overlaying each arm's variables.
    base_env, argv = check.split(list(cmd))
    if not argv:
        return ["no program in --cmd"], notes
    for arm in arms:
        env = dict(base_env)
        env.update(arm["env"])
        merged = ["env"] + [f"{k}={v}" for k, v in env.items()] + list(argv)
        b, n = check.command(merged, ram_gib=ram_gib, cwd=cwd)
        for err in b:
            msg = f"arm {arm['name']}: {err}"
            if msg not in bad:
                bad.append(msg)
        for note in n:
            msg = f"arm {arm['name']}: {note}"
            if msg not in notes:
                notes.append(msg)
    return bad, notes


# ---------------------------------------------------------------------------
# Paired timing parsing and comparison
# ---------------------------------------------------------------------------
_MARKER_RE = re.compile(
    r"^\s*\[(?:warm-arms|vegajet)\]\s+(?:arm\s+(\d+)\s*(?:label=([^\s:]+))?|warm arm\s+(\d+)\s*:?)(.*)$",
    re.I,
)
_TIMING_RE = re.compile(
    r"(?:(?:timing_us|latency_us|time_us|us)\s*=\s*([0-9]+(?:\.[0-9]+)?))"
    r"|(?:\b([0-9]+(?:\.[0-9]+)?)[ \t]*(us|µs|ms|s)\b)",
    re.I,
)


def _to_us(value: float, unit: str) -> float:
    u = unit.lower()
    if u in ("s",):
        return value * 1_000_000.0
    if u in ("ms",):
        return value * 1_000.0
    return value


def _find_timing_us(text: str):
    best = None
    for m in _TIMING_RE.finditer(text):
        if m.group(1) is not None:
            best = float(m.group(1))
        else:
            best = _to_us(float(m.group(2)), m.group(3))
    return best


def _labels_from_arms(arms):
    if not arms:
        return []
    if isinstance(arms, str):
        return [a["name"] for a in parse_arms(arms)]
    if isinstance(arms, dict):
        return list(arms.keys())
    out = []
    for a in arms:
        if isinstance(a, dict):
            out.append(str(a.get("name") or a.get("label")))
        else:
            out.append(str(a))
    return out


def parse_timing_output(output: str, arms=None) -> dict:
    """Parse timed output into per-record measurements and paired comparisons.

    Accepts warm-arm markers (`[warm-arms] arm N label=...` or `[vegajet] warm arm N:`)
    followed by a timing (`us=12.3`, `12.3 us`, `0.123 ms`, ...), or plain lines such as
    `base 100 us`, `cand1=95.0us`.
    Returns a dict with `records`, `pairs`, `base_drift_pct`, `markdown` and `json`.
    """
    labels = _labels_from_arms(arms)
    text = output or ""
    records = []
    lines = text.splitlines()
    markers = []
    for lineno, line in enumerate(lines):
        m = _MARKER_RE.match(line)
        if m:
            markers.append((lineno, m))
    if markers:
        for idx, (lineno, m) in enumerate(markers):
            num = m.group(1) if m.group(1) is not None else m.group(3)
            lab = m.group(2)
            if not lab and num is not None and int(num) < len(labels):
                lab = labels[int(num)]
            if not lab:
                lab = f"arm{num if num is not None else idx}"
            end = markers[idx + 1][0] if idx + 1 < len(markers) else len(lines)
            chunk_lines = lines[lineno + 1:end]
            if m.group(4).strip():
                chunk_lines = [m.group(4)] + chunk_lines
            chunk = "\n".join(chunk_lines)
            us = _find_timing_us(chunk)
            records.append({
                "index": idx,
                "label": lab,
                "us": us,
                "raw": chunk.strip(),
            })
    else:
        # No markers: scan label-specific timings in order of appearance.
        if labels:
            label_re = re.compile(
                r"(?<![A-Za-z0-9_.-])(" + "|".join(re.escape(x) for x in
                                                  sorted(set(labels), key=len, reverse=True)) + r")"
                r"(?:[ \t]*[:=][ \t]*|[ \t]+)([0-9]+(?:\.[0-9]+)?)[ \t]*(us|µs|ms|s)\b",
                re.I,
            )
            for idx, m in enumerate(label_re.finditer(text)):
                records.append({
                    "index": idx,
                    "label": m.group(1),
                    "us": _to_us(float(m.group(2)), m.group(3)),
                    "raw": m.group(0),
                })
        if not records:
            for idx, m in enumerate(_TIMING_RE.finditer(text)):
                if m.group(1) is not None:
                    us = float(m.group(1))
                else:
                    us = _to_us(float(m.group(2)), m.group(3))
                lab = labels[idx] if idx < len(labels) else f"arm{idx}"
                records.append({
                    "index": idx,
                    "label": lab,
                    "us": us,
                    "raw": m.group(0),
                })

    # If the first base has no timing but markers exist, still keep record with us=None.
    pairs = []
    drift = None
    n = len(records)
    if n >= 3:
        i = 0
        while i + 2 < n:
            b0, cand, b1 = records[i], records[i + 1], records[i + 2]
            if b0["us"] is not None and cand["us"] is not None and b1["us"] is not None:
                base_before = float(b0["us"])
                cand_us = float(cand["us"])
                base_after = float(b1["us"])
                base_mean = (base_before + base_after) / 2.0
                speedup = (base_mean / cand_us) if cand_us > 0 else None
                delta_pct = ((cand_us / base_mean) - 1.0) * 100.0 if base_mean > 0 else None
                if delta_pct is None:
                    verdict = "unknown"
                elif abs(delta_pct) < 0.5:
                    verdict = "tie"
                elif delta_pct < 0:
                    verdict = "faster"
                else:
                    verdict = "slower"
                pair_drift = abs(base_after - base_before) / base_mean * 100.0 if base_mean > 0 else None
                if pair_drift is not None:
                    drift = max(drift or 0.0, pair_drift)
                pairs.append({
                    "label": cand["label"],
                    "base_before_us": base_before,
                    "cand_us": cand_us,
                    "base_after_us": base_after,
                    "base_mean_us": base_mean,
                    "speedup": speedup,
                    "delta_pct": delta_pct,
                    "verdict": verdict,
                    "base_drift_pct": pair_drift,
                })
            i += 2
    result = {
        "records": records,
        "pairs": pairs,
        "base_drift_pct": drift,
        "parsed": bool(records) and all(r.get("us") is not None for r in records),
    }
    result["markdown"] = render_markdown(result)
    result["json"] = json.dumps(result, indent=2, sort_keys=True)
    return result


# Friendly aliases for callers that use alternate names.
parse_paired_timings = parse_timing_output
compare_timings = parse_timing_output
parse_timings = parse_timing_output


def render_markdown(result: dict) -> str:
    pairs = result.get("pairs") or []
    lines = [
        "| Arm | Base before (us) | Candidate (us) | Base after (us) | Base mean (us) | Speedup | Delta % | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for p in pairs:
        lines.append(
            f"| {p['label']} | {p['base_before_us']:.4f} | {p['cand_us']:.4f} | "
            f"{p['base_after_us']:.4f} | {p['base_mean_us']:.4f} | "
            f"{p['speedup']:.4f}x | {p['delta_pct']:+.2f}% | {p['verdict']} |"
            if p.get("speedup") is not None and p.get("delta_pct") is not None else
            f"| {p['label']} | {p['base_before_us']:.4f} | {p['cand_us']:.4f} | "
            f"{p['base_after_us']:.4f} | {p['base_mean_us']:.4f} | n/a | n/a | {p['verdict']} |"
        )
    if not pairs:
        lines.append("| (no paired base -> cand -> base measurements found) | | | | | | | |")
    if result.get("base_drift_pct") is not None:
        lines.append("")
        lines.append(f"Max base drift: {result['base_drift_pct']:.2f}%")
    return "\n".join(lines)


def format_plan(plan: dict) -> str:
    lines = [
        f"Engine: {plan['engine']}",
        f"VJ_REPO={plan['VJ_REPO']}",
        f"VJ_FAST_LAB={plan['VJ_FAST_LAB']}",
        "Mode: single-load batched warm-arms (one gpuq job; CPU validation before silicon)",
        f"Arm sequence: {plan['arm_sequence']}",
        f"warm-arms arg: --warm-arms {plan['warm_arms_arg']}",
        f"Env sweep: {plan['env_sweep']}",
        f"Pairs: {' | '.join(plan['pairs']) if plan['pairs'] else '(single arm)'}",
        f"Command: {' '.join(shlex.quote(x) for x in plan['command'])}",
        f"gpuq: {' '.join(shlex.quote(x) for x in plan['gpuq_command'][:8])} -- bash -c <runner>",
        "Runner script:",
        plan["runner_script"].rstrip("\n"),
    ]
    return "\n".join(lines)


def _parse_cmd(cmd):
    if cmd is None or cmd == []:
        return []
    if len(cmd) == 1 and " " in cmd[0]:
        try:
            return shlex.split(cmd[0])
        except ValueError:
            return cmd
    return list(cmd)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=sorted(ENGINE_PATHS), default=None)
    ap.add_argument("--arms", default="", help='"base:VAR=0;cand1:VAR=1;cand2:VAR=2"')
    ap.add_argument("--cmd", nargs=argparse.REMAINDER, default=None,
                    help="command to run for each arm (place last)")
    ap.add_argument("--cards", default="0,1,2")
    ap.add_argument("--nano-plan", help="Native M5N_FAST_PLAN with one variant per measured role")
    ap.add_argument("--wait", type=int, default=30, help="Nano queue wait in seconds")
    ap.add_argument("--purpose", default=None)
    ap.add_argument("--desc", default=None)
    ap.add_argument("--max-sec", type=int, default=300)
    ap.add_argument("--ram-gib", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the exact single-load plan and env sweep without touching GPU")
    ap.add_argument("--fast-lab", action="store_true",
                    help="print and set VJ_REPO / VJ_FAST_LAB for the chosen engine")
    ap.add_argument("--json", action="store_true", help="print dry-run plan as JSON")
    ap.add_argument("--parse-timings", default=None,
                    help="parse an existing timing output file ('-' = stdin) into JSON + Markdown")
    ap.add_argument("--timings", dest="parse_timings", default=None,
                    help=argparse.SUPPRESS)

    argv = list(sys.argv[1:] if argv is None else argv)
    tail_cmd = None
    if "--" in argv and ("--cmd" not in argv or argv.index("--") < argv.index("--cmd")):
        i = argv.index("--")
        tail_cmd = argv[i + 1:]
        argv = argv[:i]
    # Allow --dry-run / --fast-lab / --json to be appended after --cmd for convenience,
    # unless a literal '--' protected them as target-command arguments.
    tail = []
    if "--cmd" in argv:
        ci = argv.index("--cmd")
        pre, rest = argv[:ci], list(argv[ci + 1:])
        if "--" in rest:
            j = rest.index("--")
            scan_part, tail = rest[:j], rest[j:]
        else:
            scan_part, tail = rest, []
        keep = []
        for tok in scan_part:
            if tok in ("--dry-run", "--fast-lab", "--json"):
                pre.append(tok)
            else:
                keep.append(tok)
        argv = pre + ["--cmd"] + keep
    a = ap.parse_args(argv)
    if tail:
        a.cmd.extend(tail)

    if a.engine:
        paths = engine_paths(a.engine)
        if a.fast_lab:
            os.environ["VJ_REPO"] = paths["repo"]
            os.environ["VJ_FAST_LAB"] = paths["fast_lab"]
            print(f"export VJ_REPO={shlex.quote(paths['repo'])}")
            print(f"export VJ_FAST_LAB={shlex.quote(paths['fast_lab'])}")

    if a.fast_lab and not a.engine:
        print("warm_arms.py: --fast-lab needs --engine nano|hy41|ds41|qwen4", file=sys.stderr)
        return 2

    if a.parse_timings is not None:
        try:
            if a.parse_timings == "-":
                text = sys.stdin.read()
            else:
                text = Path(a.parse_timings).read_text(errors="replace")
            res = parse_timing_output(text, arms=a.arms or None)
        except (OSError, ValueError) as e:
            print(f"warm_arms.py: cannot parse timings: {e}", file=sys.stderr)
            return 2
        print(res["json"])
        print(res["markdown"])
        return 0 if res["parsed"] else 1

    if a.fast_lab and not a.arms and not a.cmd and not tail_cmd:
        return 0

    if not a.engine:
        ap.error("--engine is required")
    if not a.arms:
        ap.error("--arms is required")
    cmd = _parse_cmd(a.cmd if a.cmd is not None else tail_cmd)
    if not cmd:
        ap.error("--cmd is required")

    try:
        arms = parse_arms(a.arms)
    except ValueError as e:
        ap.error(str(e))

    bad, notes = validate_arms(arms, cmd, ram_gib=a.ram_gib)
    for n in notes:
        print(f"note: {n}")
    if bad:
        print("\n".join("REFUSED: " + b for b in bad), file=sys.stderr)
        return 6

    try:
        plan = build_plan(a.engine, arms, cmd, cards=a.cards, purpose=a.purpose,
                          desc=a.desc, max_sec=a.max_sec, nano_plan=a.nano_plan, wait=a.wait)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    if a.dry_run:
        if a.json:
            print(json.dumps(plan, indent=2, sort_keys=True))
        else:
            print(format_plan(plan))
        return 0

    is_held, why = check.check_hold_stop(a.cards)
    if is_held:
        print(f"QUEUE HELD: {why}\nHalt now (exit 75); do not retry in a loop.", file=sys.stderr)
        return 75

    import shutil
    if a.engine == "nano":
        if not shutil.which("gpuq"):
            print("gpuq required for Nano", file=sys.stderr)
            return 75
        # Stream native telemetry to the caller. Forward the real queue exit status.
        env = dict(os.environ, VJ_REPO=plan["VJ_REPO"], VJ_FAST_LAB=plan["VJ_FAST_LAB"])
        os.execvpe("gpuq", plan["gpuq_command"], env)
    if shutil.which("gpuq"):
        run_cmd = plan["gpuq_command"]
    else:
        run_cmd = ["bash", "-c", plan["runner_script"]]
    env = dict(os.environ)
    env.update({"VJ_REPO": plan["VJ_REPO"], "VJ_FAST_LAB": plan["VJ_FAST_LAB"]})
    r = subprocess.run(run_cmd, capture_output=True, text=True, env=env)
    out = (r.stdout or "") + ("\n" + r.stderr if r.stderr else "")
    if r.returncode:
        print(out, file=sys.stderr)
        return r.returncode
    result = parse_timing_output(out, arms=arms)
    print(result["json"])
    print(result["markdown"])
    return 0 if result["parsed"] else 0


if __name__ == "__main__":
    sys.exit(main())
