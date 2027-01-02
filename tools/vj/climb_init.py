#!/usr/bin/env python3
"""climb_init.py: one-file model onboarding for VegaJet hillclimb flows.

Generates a self-contained hillclimb flow directory from an engine profile
(.json or simple .yaml), wiring shell-safe check.sh (vj heat-guard + repo/spec
validation), screen.sh (irongate/sim fail-closed wrapper), score.sh (fail-closed
vj suite runner honoring profile corpus/concurrency), and seeding notes.md with
unapplied fleet playbooks.

CLI:
  vj climb-init ENGINE [--profile PATH] [--flow DIR] [--regime single|swarm|both]
                       [--runner CMD] [--force] [--reset-ledger]
  vj climb-init --template NEW_ENGINE [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import stat
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import playbook  # noqa: E402

PROFILES_DIR = HERE / "profiles"
CLIMB_PY = Path(__import__('os').path.expandvars("$HOME/.agents/skills/hillclimb/scripts/climb.py"))
DEFAULT_FLOW_ROOT = Path("/srv/dev-bulk/hillclimb")


def _strip_yaml_comment(raw: str) -> str:
    """Strip '#' comments only when outside single/double quotes."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(raw):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return raw[:idx].rstrip()
    return raw.rstrip()


def _parse_simple_yaml(text: str) -> dict:
    """Minimal dependency-free parser for flat/nested indentation YAML profiles."""
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]
    for raw in text.splitlines():
        line = _strip_yaml_comment(raw)
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if ":" not in stripped:
            continue
        k, v = stripped.split(":", 1)
        k = k.strip()
        v = v.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if not v:
            child: dict = {}
            parent[k] = child
            stack.append((indent, child))
        else:
            parent[k] = _coerce(v)
    return root


def _coerce(val: str):
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.lower() in ("true", "false"):
        return val.lower() == "true"
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def load_profile(engine: str | None, profile_path: str | None) -> dict:
    if profile_path:
        p = Path(profile_path)
    elif engine:
        p = PROFILES_DIR / f"{engine}.json"
        if not p.is_file():
            p = PROFILES_DIR / f"{engine}.yaml"
    else:
        raise ValueError("specify ENGINE or --profile PATH")
    if not p.is_file():
        raise FileNotFoundError(f"profile not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        data = _parse_simple_yaml(text)
    else:
        data = json.loads(text)
    if engine and "engine" not in data:
        data["engine"] = engine
    for req in ("engine", "repo_dir", "base_spec"):
        if not data.get(req):
            raise ValueError(f"profile {p} missing required field: {req}")
    return data


def _write_exec(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def init_flow(
    profile: dict,
    flow_dir: Path,
    regime: str = "both",
    force: bool = False,
    reset_ledger: bool = False,
    runner: str | None = None,
    climb_bin: Path = CLIMB_PY,
    vj_bin: Path = HERE / "vj",
    registry_path: Path = playbook.DEFAULT_REGISTRY,
) -> Path:
    engine = str(profile["engine"])
    state_file = flow_dir / "_state.json"
    if state_file.exists() and not force:
        raise FileExistsError(f"flow already initialized: {flow_dir} (pass --force to update wrappers)")

    flow_dir.mkdir(parents=True, exist_ok=True)
    (flow_dir / "engine_profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

    cards = str(profile.get("cards", "0,1,2"))
    repo_dir = str(profile["repo_dir"])
    fast_lab_dir = str(profile.get("fast_lab_dir", "/srv/dev-bulk/vj-ds41-swarm/fast_lab"))
    sim_forecast = str(profile.get("sim_forecast", "/srv/dev/projects/irongate/sim/forecast"))
    direction = str(profile.get("direction", "higher"))
    reps = int(profile.get("reps", 3))
    min_gain = float(profile.get("min_gain", 0.5))
    timeout_sec = int(profile.get("timeout_sec", 900))
    base_spec = str(profile["base_spec"])

    regimes_cfg = profile.get("regimes") if isinstance(profile.get("regimes"), dict) else {}
    single_cfg = regimes_cfg.get("single") if isinstance(regimes_cfg.get("single"), dict) else {}
    swarm_cfg = regimes_cfg.get("swarm") if isinstance(regimes_cfg.get("swarm"), dict) else {}
    single_corpus = str(single_cfg.get("corpus") or "")
    swarm_corpus = str(swarm_cfg.get("corpus") or "")
    swarm_conc = str(swarm_cfg.get("concurrency") or "")

    q = shlex.quote

    # 1. check.sh — shell-safe offline CPU validation + thermal guard
    check_sh = flow_dir / "check.sh"
    _write_exec(
        check_sh,
        f"""#!/usr/bin/env bash
set -euo pipefail
SPEC="${{1:?usage: check.sh SPEC}}"
export VJ_REPO={q(repo_dir)}
export VJ_FAST_LAB={q(fast_lab_dir)}
# Validate spec tokens safely without word-splitting shell injection
python3 - "$SPEC" <<'PY'
import shlex, sys
toks = shlex.split(sys.argv[1])
if not toks:
    sys.exit("empty spec")
for tok in toks:
    if "=" not in tok or tok.startswith("="):
        sys.exit(f"invalid spec token: {{tok}}")
PY
[[ -d "$VJ_REPO" ]] || {{ echo "missing VJ_REPO: $VJ_REPO" >&2; exit 6; }}
if [[ "${{VJ_SKIP_HEAT_CHECK:-0}}" != "1" && -d /sys/class/drm ]]; then
  {q(str(vj_bin))} heat-guard --check-cool >/dev/null || {{ echo "heat-guard not cool" >&2; exit 75; }}
fi
printf 'CPU CHECK OK (%s)\\n' "$SPEC"
""",
    )

    # 2. screen.sh — fail-closed simulator hook (never fabricates fake scores)
    screen_sh = flow_dir / "screen.sh"
    _write_exec(
        screen_sh,
        f"""#!/usr/bin/env bash
set -euo pipefail
export VJ_REPO={q(repo_dir)}
export VJ_FAST_LAB={q(fast_lab_dir)}
SIM_BIN={q(sim_forecast)}
if [[ -z "${{VJ_SIM_PROGRAM:-}}" ]]; then
  echo "screen.sh: set VJ_SIM_PROGRAM to run $SIM_BIN (refusing to fabricate screen scores)" >&2
  exit 6
fi
exec "$SIM_BIN" "$VJ_SIM_PROGRAM" "$@"
""",
    )

    # 3. score.sh — fail-closed single-load multi-arm replay scorer honoring profile corpus/concurrency
    extra_suite_flags: list[str] = []
    if single_corpus:
        extra_suite_flags.extend(["--single-corpus", single_corpus])
    if swarm_corpus:
        extra_suite_flags.extend(["--swarm-corpus", swarm_corpus])
    if swarm_conc:
        extra_suite_flags.extend(["--swarm-concurrency", swarm_conc])
    extra_str = " ".join(q(x) for x in extra_suite_flags)

    score_sh = flow_dir / "score.sh"
    _write_exec(
        score_sh,
        f"""#!/usr/bin/env bash
set -euo pipefail
export VJ_REPO={q(repo_dir)}
export VJ_FAST_LAB={q(fast_lab_dir)}
DEFAULT_RUNNER={q(runner or '')}
RUNNER="${{VJ_SCORE_RUNNER:-$DEFAULT_RUNNER}}"
if [[ -z "$RUNNER" ]]; then
  echo "score.sh: VJ_SCORE_RUNNER is not set (refusing to fabricate measurements)" >&2
  exit 75
fi
ARMS=()
for spec in "$@"; do
  ARMS+=(--arm "$spec")
done
exec {q(str(vj_bin))} suite score {q(engine)} --profile {q(regime)} {extra_str} "${{ARMS[@]}}" --runner "$RUNNER"
""",
    )

    # 4. Seed notes.md with unapplied fleet playbooks (preserve existing notes on --force)
    pending = playbook.pending_for_engine(engine, "all" if regime == "both" else regime, registry_path)
    notes_lines = [
        f"# {profile.get('name', engine)} ({engine}) hillclimb flow (regime={regime})",
        f"Profile: {flow_dir / 'engine_profile.json'}",
        f"Cards: {cards} | Direction: {direction} | Base: {base_spec}",
        "Unapplied fleet playbooks to port before inventing new kernels:",
    ]
    for w in pending[:5]:
        notes_lines.append(
            f"- {w['id']} (~{w['expected_gain_ms']:.1f} ms): {w['title']} [{w['module']} / {w['switch_hint']}]"
        )
    notes_path = flow_dir / "notes.md"
    if not notes_path.exists():
        notes_path.write_text("\n".join(notes_lines) + "\n", encoding="utf-8")

    # 5. Initialize climb.py ledger ONLY when a real runner is provided (never fabricate baseline!)
    if reset_ledger and state_file.exists():
        state_file.unlink()
    effective_runner = runner or os.environ.get("VJ_SCORE_RUNNER", "")
    if effective_runner and not state_file.exists() and climb_bin.is_file():
        cmd = [
            sys.executable,
            "-B",
            str(climb_bin),
            "init",
            str(flow_dir),
            "--score",
            q(str(score_sh)),
            "--check",
            q(str(check_sh)),
            "--base",
            base_spec,
            "--direction",
            direction,
            "--reps",
            str(reps),
            "--min-gain",
            str(min_gain),
            "--timeout",
            str(timeout_sec),
        ]
        env = dict(os.environ, VJ_SCORE_RUNNER=effective_runner)
        res = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if res.returncode != 0:
            raise RuntimeError(f"climb.py init failed (rc={res.returncode}): {res.stderr or res.stdout}")
    return flow_dir


def emit_template(name: str, out_path: Path | None) -> int:
    tpl = {
        "engine": name,
        "name": f"VegaJet {name}",
        "repo_dir": f"/srv/dev/projects/{name}",
        "fast_lab_dir": "/srv/dev-bulk/vj-ds41-swarm/fast_lab",
        "cards": "0,1,2",
        "switch_prefix": f"{name.upper()}_",
        "base_spec": f"{name.upper()}_BASE=1",
        "direction": "higher",
        "reps": 3,
        "min_gain": 0.5,
        "timeout_sec": 900,
        "regimes": {
            "single": {"concurrency": 1, "corpus": "/srv/dev-bulk/replays/real_single.jsonl"},
            "swarm": {"concurrency": 10, "corpus": "/srv/dev-bulk/replays/real_swarm.jsonl"},
        },
        "sim_forecast": "/srv/dev/projects/irongate/sim/forecast",
    }
    text = json.dumps(tpl, indent=2) + "\n"
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"wrote profile template: {out_path}")
    else:
        print(text, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("engine", nargs="?", help="Engine key (hy41|ds41|qwen4|nano or custom)")
    p.add_argument("--profile", help="Path to custom engine.json or engine.yaml")
    p.add_argument("--flow", help="Target flow directory (default /srv/dev-bulk/hillclimb/<engine>-<regime>)")
    p.add_argument("--regime", choices=["single", "swarm", "both"], default="both")
    p.add_argument("--runner", help="Real benchmark runner command (required to measure baseline & init _state.json)")
    p.add_argument("--force", action="store_true", help="Overwrite wrapper scripts if flow exists (preserves notes.md)")
    p.add_argument("--reset-ledger", action="store_true", help="Remove existing _state.json before re-initializing")
    p.add_argument("--template", help="Emit a starter engine profile JSON for a new model")
    p.add_argument("--out", help="Output path for --template")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.template:
        return emit_template(args.template, Path(args.out) if args.out else None)
    profile = load_profile(args.engine, args.profile)
    flow_dir = Path(args.flow) if args.flow else (DEFAULT_FLOW_ROOT / f"{profile['engine']}-{args.regime}")
    init_flow(
        profile,
        flow_dir,
        regime=args.regime,
        force=args.force,
        reset_ledger=args.reset_ledger,
        runner=args.runner,
    )
    print(f"initialized hillclimb flow: {flow_dir}")
    if not (flow_dir / "_state.json").exists():
        print(f"  ledger pending (no runner provided): pass --runner CMD or set VJ_SCORE_RUNNER and re-run with --force")
    print(f"  next: vj factory enqueue {shlex.quote(str(flow_dir))} \"<SPEC>\" --why \"...\" --check {shlex.quote(str(flow_dir / 'check.sh'))}")
    print(f"  drain: vj factory drain {shlex.quote(str(flow_dir))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
