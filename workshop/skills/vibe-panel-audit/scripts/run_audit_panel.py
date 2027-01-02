#!/usr/bin/env python3
"""Universal, repo-agnostic 5-lens parallel adversarial audit runner for Mistral Vibe.

Zero external dependencies (Python 3 stdlib only). Launches 5 strictly read-only
headless `vibe` workers concurrently, enforces time/token/cost limits, and writes
a consolidated `summary.json` index for parent-session verification.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pwd
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]


SKILL_DIR = Path(__file__).resolve().parent.parent
REFERENCES_DIR = SKILL_DIR / "references"
LENSES_MD = REFERENCES_DIR / "lenses.md"
DOMAINS_MD = REFERENCES_DIR / "domains.md"

# Strict read-only built-in tools verified against `vibe config schema`
READ_ONLY_TOOLS = ["read_file", "grep"]
DISABLED_MUTATING_TOOLS = [
    "bash",
    "git_bash",
    "powershell",
    "edit",
    "write_file",
]

LENSES: list[dict[str, str]] = [
    {
        "id": "state-concurrency",
        "code": "L1",
        "tier": "deep",
        "focus": "State integrity, memory/resource bounds, races, locking, caching, lifecycle leaks.",
    },
    {
        "id": "logic-correctness",
        "code": "L2",
        "tier": "deep",
        "focus": "Algorithmic edge cases, invariants, overflow/precision, control flow, ABI/types, error paths.",
    },
    {
        "id": "interfaces-contracts",
        "code": "L3",
        "tier": "sweep",
        "focus": "API/OS/DB/protocol contracts, runtime-context safety, input boundaries, repo/PR hygiene.",
    },
    {
        "id": "test-honesty",
        "code": "L4",
        "tier": "sweep",
        "focus": "Weak assertions, mocks hiding missing wiring, stubs vs. real implementations, doc-vs-code drift.",
    },
    {
        "id": "blast-radius-ops",
        "code": "L5",
        "tier": "sweep",
        "focus": "Irreversible writes, rollback/bypass safety, performance/cost cliffs, failure recovery.",
    },
]

VALID_DOMAINS = [
    "web-frontend",
    "backend-api",
    "infra-devops",
    "data-ml",
    "systems-embedded",
    "cli-library",
]

HIGH_STAKES_DOMAINS = {"infra-devops", "systems-embedded"}

SKIP_DIRS = {
    ".git",
    "node_modules",
    "target",
    "dist",
    "build",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    ".nuxt",
    "vendor",
    "backups",
}

DEFAULT_NANO_ALIAS = "mistral-5-0-nano"
DEFAULT_FLASH_ALIAS = "mistral-5-0-flash"


def find_vibe_home() -> Path | None:
    """Locate ~/.vibe safely across standard and sandboxed HOME environments."""
    candidates: list[Path] = []
    if os.environ.get("VIBE_HOME"):
        candidates.append(Path(os.environ["VIBE_HOME"]))
    candidates.append(Path.home() / ".vibe")
    try:
        real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        if real_home / ".vibe" not in candidates:
            candidates.append(real_home / ".vibe")
    except Exception:
        pass
    for c in candidates:
        if (c / "config.toml").is_file() or (c / "model_catalog_cache.json").is_file():
            return c
    return None


def resolve_model_aliases(vibe_home: Path | None) -> dict[str, Any]:
    """Read configured and cached model aliases without touching any secrets."""
    discovered: list[str] = []
    active_model: str | None = None
    sources: list[str] = []

    if vibe_home is not None:
        cfg_path = vibe_home / "config.toml"
        if cfg_path.is_file() and tomllib is not None:
            try:
                data = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(data.get("active_model"), str) and data["active_model"]:
                    active_model = data["active_model"]
                    discovered.append(active_model)
                for m in data.get("models", []):
                    if isinstance(m, dict):
                        alias = m.get("alias") or m.get("name")
                        if isinstance(alias, str) and alias:
                            discovered.append(alias)
                sources.append(str(cfg_path))
            except Exception:
                pass

        cat_path = vibe_home / "model_catalog_cache.json"
        if cat_path.is_file():
            try:
                cat = json.loads(cat_path.read_text(encoding="utf-8"))
                if isinstance(cat, dict):
                    for bucket in cat.values():
                        if isinstance(bucket, dict):
                            payload = bucket.get("payload", {})
                            models = payload.get("models", []) if isinstance(payload, dict) else []
                            for m in models:
                                if isinstance(m, dict):
                                    mid = m.get("alias") or m.get("id") or m.get("name")
                                    if isinstance(mid, str) and mid:
                                        discovered.append(mid)
                sources.append(str(cat_path))
            except Exception:
                pass

    # Deduplicate preserving order
    unique_aliases = list(dict.fromkeys(discovered))

    def pick_alias(preferred: list[str], needle: str, fallback: str) -> tuple[str, bool]:
        for p in preferred:
            if p in unique_aliases:
                return p, True
        for a in unique_aliases:
            if needle in a.lower() and "mistral" in a.lower():
                return a, True
        for a in unique_aliases:
            if needle in a.lower():
                return a, True
        return fallback, False

    nano_alias, nano_found = pick_alias(
        ["mistral-5-0-nano", "mistral-5-nano", "mistral-nano"],
        "nano",
        DEFAULT_NANO_ALIAS,
    )
    flash_alias, flash_found = pick_alias(
        ["mistral-5-0-flash", "mistral-5-flash", "mistral-flash"],
        "flash",
        DEFAULT_FLASH_ALIAS,
    )

    return {
        "vibe_home": str(vibe_home) if vibe_home else None,
        "active_model": active_model,
        "nano": nano_alias,
        "nano_verified": nano_found,
        "flash": flash_alias,
        "flash_verified": flash_found,
        "discovered_aliases": unique_aliases,
        "sources": sources,
    }


def detect_domains_and_risk(targets: list[Path]) -> tuple[list[str], list[str]]:
    """Auto-detect applicable domain overlays and high-stakes risk signals."""
    domains: set[str] = set()
    high_stakes_reasons: list[str] = []

    high_stakes_path_re = re.compile(
        r"(^|/)(auth|oauth|jwt|crypto|cryptography|payment|billing|checkout|stripe|"
        r"migrations?|alembic|prisma/migrations|terraform|k8s|helm|firmware|kernel|bootloader)(/|$)",
        re.IGNORECASE,
    )

    for target in targets:
        if not target.exists():
            continue
        files_seen = 0
        for root, dirs, files in os.walk(target):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".git")]
            rel_root = os.path.relpath(root, target)
            depth = 0 if rel_root == "." else rel_root.count(os.sep) + 1
            if depth > 4:
                dirs[:] = []
                continue

            if high_stakes_path_re.search(rel_root):
                high_stakes_reasons.append(f"sensitive path: {rel_root}")

            for fname in files:
                files_seen += 1
                if files_seen > 2000:
                    dirs[:] = []
                    break
                lower = fname.lower()
                fpath = Path(root) / fname

                if lower.endswith((".tsx", ".jsx", ".vue", ".svelte")):
                    domains.add("web-frontend")
                elif lower == "package.json":
                    try:
                        pkg = json.loads(fpath.read_text(encoding="utf-8", errors="ignore"))
                        deps = {
                            **pkg.get("dependencies", {}),
                            **pkg.get("devDependencies", {}),
                        }
                        if any(k in deps for k in ("react", "vue", "svelte", "next", "nuxt", "vite", "@angular/core")):
                            domains.add("web-frontend")
                        if any(k in deps for k in ("express", "fastify", "koa", "@nestjs/core", "hono", "prisma", "drizzle-orm")):
                            domains.add("backend-api")
                        if "bin" in pkg or "exports" in pkg:
                            domains.add("cli-library")
                    except Exception:
                        pass
                elif lower.endswith((".tf", ".tfvars")) or lower in (
                    "dockerfile",
                    "chart.yaml",
                    "docker-compose.yml",
                    "docker-compose.yaml",
                    "compose.yml",
                    "compose.yaml",
                ):
                    domains.add("infra-devops")
                elif ".github/workflows" in rel_root.replace("\\", "/") and lower.endswith((".yml", ".yaml")):
                    domains.add("infra-devops")
                elif lower.endswith((".ipynb",)) or lower in ("dbt_project.yml",):
                    domains.add("data-ml")
                elif lower.endswith((".s", ".ld", ".lds", ".dts", ".dtsi")) or fname.endswith(".S"):
                    domains.add("systems-embedded")
                elif lower in ("openapi.yaml", "openapi.yml", "openapi.json", "swagger.json", "schema.prisma", "alembic.ini"):
                    domains.add("backend-api")
                elif lower in ("pyproject.toml", "setup.py", "cargo.toml", "go.mod"):
                    domains.add("cli-library")
                    try:
                        txt = fpath.read_text(encoding="utf-8", errors="ignore")[:8192].lower()
                        if any(k in txt for k in ("fastapi", "django", "flask", "actix-web", "axum", "gin-gonic", "sqlalchemy")):
                            domains.add("backend-api")
                        if any(k in txt for k in ("torch", "tensorflow", "jax", "scikit-learn", "pandas", "polars", "duckdb")):
                            domains.add("data-ml")
                        if any(k in txt for k in ("no_std", "cortex-m", "cortex-a", "embedded-hal", "arm-none-eabi")):
                            domains.add("systems-embedded")
                    except Exception:
                        pass

                if high_stakes_path_re.search(fname):
                    high_stakes_reasons.append(f"sensitive file: {fname}")

    if not domains:
        domains.add("cli-library")

    if domains & HIGH_STAKES_DOMAINS:
        high_stakes_reasons.append(f"high-stakes domain: {', '.join(sorted(domains & HIGH_STAKES_DOMAINS))}")

    # Deduplicate reasons
    unique_reasons = list(dict.fromkeys(high_stakes_reasons))[:5]
    return sorted(domains), unique_reasons


def extract_markdown_section(path: Path, heading: str) -> str:
    """Extract a ## section from a markdown reference file."""
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    capture = False
    target_h = f"## {heading}"
    for line in lines:
        if line.startswith("## "):
            if capture:
                break
            if line.strip() == target_h or line.strip().startswith(f"## {heading}"):
                capture = True
        if capture:
            out.append(line)
    return "\n".join(out).strip()


def gather_git_diff_context(workdir: Path, diff_range: str | None) -> str:
    """Return a concise git diff stat + changed file list when --diff is provided."""
    if not diff_range:
        return ""
    try:
        stat = subprocess.run(
            ["git", "-C", str(workdir), "diff", "--stat", diff_range],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        names = subprocess.run(
            ["git", "-C", str(workdir), "diff", "--name-only", diff_range],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if stat.returncode == 0 and (stat.stdout.strip() or names.stdout.strip()):
            return (
                f"## Git Diff Scope (`{diff_range}`)\n"
                f"Changed files:\n```\n{names.stdout.strip()[:4000]}\n```\n\n"
                f"Diff stat:\n```\n{stat.stdout.strip()[:4000]}\n```\n"
                "Prioritize inspecting the changed files and their direct callers/callees/tests."
            )
    except Exception:
        pass
    return f"## Git Diff Scope\nRequested range `{diff_range}` (git diff unavailable; inspect target files directly)."


def resolve_profile(requested: str, high_stakes_reasons: list[str]) -> tuple[str, str]:
    """Resolve effective profile (nano|hybrid|flash) and explanation."""
    if requested in ("nano", "hybrid", "flash"):
        return requested, f"explicit --profile {requested}"
    if high_stakes_reasons:
        return "flash", f"auto-escalated to flash ({'; '.join(high_stakes_reasons[:2])})"
    return "hybrid", "auto default for standard repository (2x Flash deep + 3x Nano sweep)"


def select_lens_model(profile: str, lens: dict[str, str], aliases: dict[str, Any]) -> str:
    if profile == "nano":
        return str(aliases["nano"])
    if profile == "flash":
        return str(aliases["flash"])
    # hybrid: Flash on deep reasoning lenses, Nano on wide-sweep lenses
    return str(aliases["flash"] if lens["tier"] == "deep" else aliases["nano"])


def build_prompt(
    lens: dict[str, str],
    targets: list[Path],
    domains: list[str],
    diff_context: str,
    focus: str | None,
) -> str:
    schema_section = extract_markdown_section(LENSES_MD, "Required Finding Schema")
    lens_section = extract_markdown_section(LENSES_MD, f"Lens {lens['code'][1:]}: `{lens['id']}`")
    domain_sections = [
        extract_markdown_section(DOMAINS_MD, f"`{d}`")
        for d in domains
    ]
    domain_blob = "\n\n".join(s for s in domain_sections if s)

    target_lines = "\n".join(f"- `{t}`" for t in targets)
    focus_block = f"\n## Additional Focus Instructions\n{focus.strip()}\n" if focus else ""

    return f"""# Adversarial Audit Assignment — Lens `{lens['id']}` ({lens['code']})

You are an independent, strictly READ-ONLY adversarial code auditor.
Your ONLY job is to find real, concrete, evidence-backed defects within your assigned lens.

## Hard Rules
1. You have ONLY `read_file` and `grep`. Do NOT attempt to edit files or run shell commands.
2. NEVER fabricate file paths, line numbers, symbols, or behavior. Cite ONLY code you directly observed with `read_file` or `grep`.
3. Prefer fewer, high-signal, verified findings over noisy speculation. If a check is clean, do not invent issues.
4. Return ONLY a single valid JSON object matching the Required Finding Schema below.

## Audit Targets
{target_lines}

{diff_context}
{focus_block}
## Assigned Lens Rubric
{lens_section}

## Detected Domain Checklists ({', '.join(domains)})
{domain_blob}

{schema_section}
"""


def build_vibe_command(
    vibe_bin: str,
    prompt_file: Path,
    workdir: Path,
    extra_dirs: list[Path],
    lens_out_dir: Path,
    model: str,
    thinking: str,
    max_turns: int,
    max_tokens: int,
    max_price: float,
    timeout_sec: int,
) -> list[str]:
    cmd = [
        vibe_bin,
        "--prompt-file", str(prompt_file),
        "--workdir", str(workdir),
        "--model", model,
        "--thinking", thinking,
        "--output", "json",
        "--output-dir", str(lens_out_dir),
        "--max-turns", str(max_turns),
        "--max-tokens", str(max_tokens),
        "--max-price", f"{max_price:.2f}",
        "--time-limit", str(timeout_sec),
        "--approval-policy", "auto-approve",
        "--trust",
    ]
    for tool in READ_ONLY_TOOLS:
        cmd.extend(["--enabled-tools", tool])
    for tool in DISABLED_MUTATING_TOOLS:
        cmd.extend(["--disabled-tools", tool])
    for d in extra_dirs:
        cmd.extend(["--add-dir", str(d)])
    return cmd


def extract_json_payload(raw_text: str) -> dict[str, Any] | None:
    """Best-effort extraction of the worker's JSON findings object from stdout."""
    text = raw_text.strip()
    if not text:
        return None
    # Direct JSON (either Vibe --output json envelope or direct finding JSON)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "findings" in parsed:
            return parsed
        # If Vibe wrapped assistant response inside a JSON envelope, extract content
        if isinstance(parsed, dict):
            for key in ("response", "output", "content", "message", "text"):
                val = parsed.get(key)
                if isinstance(val, str):
                    inner = extract_json_payload(val)
                    if inner is not None:
                        return inner
        if isinstance(parsed, list):
            for item in reversed(parsed):
                if isinstance(item, dict) and item.get("role") == "assistant":
                    val = item.get("content")
                    if isinstance(val, str):
                        inner = extract_json_payload(val)
                        if inner is not None:
                            return inner
    except Exception:
        pass

    # Fenced ```json ... ``` block
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    # Last brace-delimited object containing "findings"
    idx = text.rfind('"findings"')
    if idx != -1:
        start = text.rfind("{", 0, idx)
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Universal 5-lens parallel read-only adversarial audit runner for Mistral Vibe."
    )
    p.add_argument(
        "--target",
        action="append",
        dest="targets",
        help="Target directory or file to audit (repeatable; defaults to current directory).",
    )
    p.add_argument(
        "--diff",
        dest="diff_range",
        default=None,
        help="Optional git diff range (e.g. main...HEAD or HEAD~1..HEAD).",
    )
    p.add_argument(
        "--profile",
        choices=["auto", "nano", "hybrid", "flash"],
        default="auto",
        help="Model routing profile (default: auto).",
    )
    p.add_argument(
        "--thinking",
        choices=["off", "low", "medium", "high", "xhigh", "max"],
        default=None,
        help="Reasoning effort level (default: high; max when --thorough is set).",
    )
    p.add_argument(
        "--thorough",
        action="store_true",
        help="High-rigor preset: defaults to --profile flash --thinking max unless overridden.",
    )
    p.add_argument(
        "--domain",
        action="append",
        dest="domains",
        help=f"Domain checklist override (auto or any of: {', '.join(VALID_DOMAINS)}; repeatable).",
    )
    p.add_argument("--focus", default=None, help="Optional extra scrutiny instructions for all 5 lenses.")
    p.add_argument("--max-turns", type=int, default=25, help="Max assistant turns per worker (default: 25).")
    p.add_argument("--max-tokens", type=int, default=120000, help="Max cumulative tokens per worker (default: 120000).")
    p.add_argument("--max-price", type=float, default=1.00, help="Max USD cost per worker (default: 1.00).")
    p.add_argument("--timeout", type=int, default=300, help="Per-worker timeout in seconds (default: 300).")
    p.add_argument("--output-dir", default=None, help="Output directory (default: /tmp/vibe-audit-<timestamp>).")
    p.add_argument("--dry-run", action="store_true", help="Generate prompts and print exact commands without running vibe.")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)

    raw_targets = args.targets if args.targets else ["."]
    targets = [Path(t).resolve() for t in raw_targets]
    for t in targets:
        if not t.exists():
            print(f"ERROR: target path does not exist: {t}", file=sys.stderr)
            return 2

    workdir = targets[0] if targets[0].is_dir() else targets[0].parent
    extra_dirs = [t if t.is_dir() else t.parent for t in targets[1:]]

    vibe_bin = shutil.which("vibe") or "vibe"
    vibe_home = find_vibe_home()
    aliases = resolve_model_aliases(vibe_home)

    detected_domains, high_stakes_reasons = detect_domains_and_risk(targets)
    if args.domains and "auto" not in args.domains:
        expanded: list[str] = []
        for item in args.domains:
            for part in item.split(","):
                part = part.strip()
                if part and part not in VALID_DOMAINS:
                    print(f"ERROR: unknown domain '{part}'. Valid: {', '.join(VALID_DOMAINS)}", file=sys.stderr)
                    return 2
                if part:
                    expanded.append(part)
        domains = list(dict.fromkeys(expanded))
    else:
        domains = detected_domains

    requested_profile = args.profile
    if args.thorough and requested_profile == "auto":
        requested_profile = "flash"
    effective_profile, profile_reason = resolve_profile(requested_profile, high_stakes_reasons)
    thinking = args.thinking or ("max" if args.thorough else "high")

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.output_dir).resolve() if args.output_dir else Path(f"/tmp/vibe-audit-{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    diff_context = gather_git_diff_context(workdir, args.diff_range)

    plan: list[dict[str, Any]] = []
    for lens in LENSES:
        lens_dir = out_dir / lens["id"]
        lens_dir.mkdir(parents=True, exist_ok=True)
        prompt_file = lens_dir / "prompt.md"
        prompt_text = build_prompt(lens, targets, domains, diff_context, args.focus)
        prompt_file.write_text(prompt_text, encoding="utf-8")

        model = select_lens_model(effective_profile, lens, aliases)
        cmd = build_vibe_command(
            vibe_bin=vibe_bin,
            prompt_file=prompt_file,
            workdir=workdir,
            extra_dirs=extra_dirs,
            lens_out_dir=lens_dir,
            model=model,
            thinking=thinking,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            max_price=args.max_price,
            timeout_sec=args.timeout,
        )
        plan.append({
            "lens": lens["id"],
            "code": lens["code"],
            "tier": lens["tier"],
            "model": model,
            "thinking": thinking,
            "prompt_file": str(prompt_file),
            "lens_dir": str(lens_dir),
            "command": cmd,
        })

    if args.dry_run:
        summary = {
            "mode": "dry-run",
            "output_dir": str(out_dir),
            "workdir": str(workdir),
            "targets": [str(t) for t in targets],
            "diff_range": args.diff_range,
            "detected_domains": detected_domains,
            "active_domains": domains,
            "high_stakes_reasons": high_stakes_reasons,
            "profile": effective_profile,
            "profile_reason": profile_reason,
            "thinking": thinking,
            "model_resolution": {
                "nano": aliases["nano"],
                "nano_verified": aliases["nano_verified"],
                "flash": aliases["flash"],
                "flash_verified": aliases["flash_verified"],
                "active_model": aliases["active_model"],
                "vibe_home": aliases["vibe_home"],
            },
            "read_only_tools": READ_ONLY_TOOLS,
            "disabled_tools": DISABLED_MUTATING_TOOLS,
            "workers": plan,
        }
        summary_path = out_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0

    if not shutil.which("vibe"):
        print("ERROR: `vibe` binary not found in PATH.", file=sys.stderr)
        return 127

    env = os.environ.copy()
    if vibe_home is not None and not (Path.home() / ".vibe" / "config.toml").is_file():
        env.setdefault("VIBE_HOME", str(vibe_home))
        # Also align HOME if ~/.vibe lives under real user home and current HOME has no .vibe
        if vibe_home.name == ".vibe":
            env["HOME"] = str(vibe_home.parent)

    start_all = time.monotonic()
    procs: list[tuple[dict[str, Any], subprocess.Popen[str], Path, Path, float]] = []
    for item in plan:
        lens_dir = Path(item["lens_dir"])
        stdout_path = lens_dir / "stdout.json"
        stderr_path = lens_dir / "stderr.log"
        stdout_f = stdout_path.open("w", encoding="utf-8")
        stderr_f = stderr_path.open("w", encoding="utf-8")
        p = subprocess.Popen(
            item["command"],
            stdout=stdout_f,
            stderr=stderr_f,
            text=True,
            env=env,
        )
        # Keep file handles attached so we can close them after wait
        p._audit_files = (stdout_f, stderr_f)  # type: ignore[attr-defined]
        procs.append((item, p, stdout_path, stderr_path, time.monotonic()))

    results: list[dict[str, Any]] = []
    hard_timeout = args.timeout + 30

    for item, p, stdout_path, stderr_path, t0 in procs:
        timed_out = False
        remaining = max(1.0, hard_timeout - (time.monotonic() - t0))
        try:
            rc = p.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            timed_out = True
            p.terminate()
            try:
                rc = p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                rc = p.wait()
        finally:
            for fh in getattr(p, "_audit_files", ()):
                try:
                    fh.close()
                except Exception:
                    pass

        elapsed = round(time.monotonic() - t0, 2)
        raw_out = stdout_path.read_text(encoding="utf-8", errors="ignore") if stdout_path.is_file() else ""
        parsed = extract_json_payload(raw_out)
        parsed_path = Path(item["lens_dir"]) / "findings.json"
        if parsed is not None:
            parsed_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")

        export_path = Path(item["lens_dir"]) / "export.json"
        telemetry: dict[str, Any] = {}
        if export_path.is_file():
            try:
                exp = json.loads(export_path.read_text(encoding="utf-8"))
                for k in ("stop_reason", "outcome", "cost", "total_cost", "usage", "token_usage"):
                    if k in exp:
                        telemetry[k] = exp[k]
            except Exception:
                pass

        results.append({
            "lens": item["lens"],
            "code": item["code"],
            "model": item["model"],
            "thinking": item["thinking"],
            "exit_code": rc,
            "timed_out": timed_out,
            "elapsed_sec": elapsed,
            "findings_count": len(parsed.get("findings", [])) if isinstance(parsed, dict) and isinstance(parsed.get("findings"), list) else None,
            "findings_file": str(parsed_path) if parsed is not None else None,
            "stdout_file": str(stdout_path),
            "stderr_file": str(stderr_path),
            "export_file": str(export_path) if export_path.is_file() else None,
            "telemetry": telemetry,
        })

    summary = {
        "mode": "run",
        "output_dir": str(out_dir),
        "workdir": str(workdir),
        "targets": [str(t) for t in targets],
        "diff_range": args.diff_range,
        "active_domains": domains,
        "profile": effective_profile,
        "profile_reason": profile_reason,
        "thinking": thinking,
        "elapsed_total_sec": round(time.monotonic() - start_all, 2),
        "workers": results,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(str(summary_path))
    return 0 if all(r["exit_code"] == 0 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
