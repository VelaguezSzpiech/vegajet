#!/usr/bin/env python3
"""Real legacy regression driver for unchanged vs staged nano-delegate (127.0.0.1:8137).

Designed to be run by the coordinator inside an EXISTING lease.
- Never starts, stops, or probes servers outside invoking the configured nano-delegate scripts.
- Never touches gpuq unless --gpuq-verify is explicitly passed.
- Uses strictly isolated HOME, cwd, XDG dirs, and TMPDIR under a caller-provided private --work-dir.
- Standard library only.
"""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import stat
import subprocess
import sys
import time
from typing import Any

DEFAULT_UNCHANGED = "/srv/dev-bulk/builds/m5n/release/src/tools/m5n/nano_delegate.py"
DEFAULT_STAGED = "/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/nano_delegate.py"
EXPECTED_MODEL = "mistral-5-nano"
EXPECTED_LANES = 10
EXPECTED_CONTEXT_LENGTH = 250880
LEGACY_PROFILES = ("q8", "turbo")
ALL_CHECKS = ("status", "batches", "lease", "slot_isolation", "failures")
DEFAULT_CHECKS = ALL_CHECKS
DEFAULT_SIZES = (8, 9, 10)
DEFAULT_SEED = 20261228
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TIMEOUT = 1800

READONLY_ROOTS = (
    Path("/srv/dev/projects/m5n-fast"),
    Path("/srv/dev-bulk/builds/m5n/release"),
    Path("/srv/dev-bulk/builds/m5n/fast/integration"),
)
FORBIDDEN_EXACT_DIRS = (Path("/"), Path("/tmp"), Path("/var/tmp"))

ADJECTIVES = (
    "amber", "brisk", "cedar", "cobalt", "crisp", "delta", "faint", "flint",
    "frost", "ivory", "lunar", "maple", "moss", "nickel", "ochre", "olive",
    "opal", "pearl", "pine", "plaid", "quartz", "russet", "sable", "satin",
    "slate", "solar", "spruce", "steel", "tawny", "terra", "umber", "vivid",
)
NOUNS = (
    "anchor", "anvil", "arch", "badge", "basin", "beacon", "bridge", "cairn",
    "canal", "chord", "comet", "crest", "crane", "drift", "flume", "forge",
    "grove", "harbor", "heron", "latch", "ledge", "linen", "plume", "prism",
    "quiver", "ridge", "sieve", "spire", "stern", "torch", "valve", "wharf",
)
CITIES = (
    "Aberdeen", "Anchorage", "Antwerp", "Baku", "Belfast", "Bilbao", "Bremen", "Cardiff",
    "Cebu", "Dakar", "Dunedin", "Gdansk", "Halifax", "Innsbruck", "Krakow", "Kyoto",
    "Lagos", "Lisbon", "Ljubljana", "Marseille", "Nagoya", "Oslo", "Palermo", "Perth",
    "Reykjavik", "Rotterdam", "Sapporo", "Tallinn", "Tbilisi", "Trieste", "Ushuaia", "Valletta",
)
CODE_ALPHA = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
EXPECTED_REPLY_KEYS = frozenset({"lane", "text", "finish_reason", "usage", "timings"})
PROXY_AND_PYTHON_ENV = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE",
)


@dataclasses.dataclass(frozen=True)
class LaneFact:
    size: int
    lane: int
    code: str
    codename: str
    number: str
    city: str

    def tokens(self) -> dict[str, str]:
        return {
            "code": self.code,
            "codename": self.codename,
            "number": self.number,
            "city": self.city,
        }

    def first_prompt(self) -> str:
        return (
            f"Store this private record for lane {self.lane} in this session: "
            f"CODE={self.code}, CODENAME={self.codename}, NUMBER={self.number}, CITY={self.city}. "
            f"Do not mention any other lane. Reply with exactly: STORED {self.code} {self.codename}"
        )

    def recall_prompt(self) -> str:
        return (
            "From our earlier message in this session, recall your assigned private record verbatim. "
            "Output only a single line in this exact format: "
            "CODE=<value> CODENAME=<value> NUMBER=<value> CITY=<value>"
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def session_key(cwd: str, profile: str, session_name: str) -> str:
    return hashlib.sha256(json.dumps([cwd, profile, session_name]).encode()).hexdigest()


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_private_work_dir(raw_path: str) -> Path:
    """Validate and prepare a caller-provided private work directory.

    Refuses symlinks, shared roots, read-only repo/release/integration trees,
    the real HOME itself or its state/pi/bin directories, foreign ownership,
    and group/world-accessible existing directories.
    """
    if not raw_path or not raw_path.strip():
        raise ValueError("--work-dir must be a nonempty path")
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        raise ValueError(f"--work-dir must be an absolute path: {raw_path!r}")
    if candidate.is_symlink():
        raise ValueError(f"--work-dir must not be a symlink: {candidate}")
    # Refuse symlink components inside the path before resolving? Only check leaf strictly,
    # and resolve for containment checks.
    resolved = candidate.resolve()
    real_home = Path.home().resolve()
    if resolved in {d.resolve() for d in FORBIDDEN_EXACT_DIRS} or candidate in FORBIDDEN_EXACT_DIRS:
        raise ValueError(f"--work-dir cannot be a shared system root: {resolved}")
    if resolved == real_home or candidate == Path.home():
        raise ValueError("--work-dir cannot be your real HOME directory")
    for sub in (".local/state/nano-delegate", ".local/bin", ".pi"):
        protected_raw = Path.home() / sub
        protected_res = protected_raw.resolve()
        for p in (protected_raw, protected_res):
            for c in (candidate, resolved):
                if is_within(c, p) or (is_within(p, c) and c not in (real_home, Path.home())):
                    raise ValueError(f"--work-dir overlaps protected HOME path: {p}")
    for root in READONLY_ROOTS:
        for r in (root, root.resolve()):
            for c in (candidate, resolved):
                if is_within(c, r) or is_within(r, c):
                    raise ValueError(f"--work-dir overlaps read-only tree: {root}")
    if candidate.exists():
        st = os.lstat(candidate)
        if not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"--work-dir exists and is not a directory: {candidate}")
        if st.st_uid != os.getuid():
            raise ValueError(f"--work-dir is not owned by current uid ({os.getuid()}): {candidate}")
        if st.st_mode & 0o077:
            raise ValueError(
                f"--work-dir must be private (mode 0700, no group/other access); "
                f"got {oct(st.st_mode & 0o777)}: {candidate}"
            )
    else:
        if not candidate.parent.exists():
            raise ValueError(f"--work-dir parent does not exist: {candidate.parent}")
        prev_umask = os.umask(0o077)
        try:
            candidate.mkdir(mode=0o700, exist_ok=False)
        finally:
            os.umask(prev_umask)
        st = os.lstat(candidate)
        if st.st_mode & 0o077:
            raise ValueError(f"Created --work-dir is not private: {oct(st.st_mode & 0o777)}")
    return resolved


def read_lease_env(env: dict[str, str] | os._Environ[str] | None = None,
                   now_ms: int | None = None) -> dict[str, Any]:
    source = os.environ if env is None else env
    raw = source.get("NANO_LEASE_END_MS")
    if raw is None:
        return {"present": False, "valid": None, "raw": None, "end_ms": None, "remaining_ms": None}
    stripped = raw.strip()
    if not stripped or not re.fullmatch(r"-?\d+", stripped):
        return {"present": True, "valid": False, "raw": raw[:80], "end_ms": None, "remaining_ms": None}
    end_ms = int(stripped)
    current_ms = int(time.monotonic() * 1000) if now_ms is None else now_ms
    return {
        "present": True,
        "valid": True,
        "raw": stripped,
        "end_ms": end_ms,
        "remaining_ms": end_ms - current_ms,
    }


def check_lease_gate(lease: dict[str, Any], require_lease_env: bool,
                     min_lease_sec: float | None) -> tuple[bool, str]:
    if require_lease_env and not lease["present"]:
        return False, "NANO_LEASE_END_MS is required (--require-lease-env) but unset"
    if lease["present"] and not lease["valid"]:
        return False, f"NANO_LEASE_END_MS is invalid: {lease['raw']!r}"
    if min_lease_sec is not None:
        if not lease["present"]:
            return False, "--min-lease-sec requires NANO_LEASE_END_MS to be set"
        rem_sec = lease["remaining_ms"] / 1000.0
        if rem_sec < min_lease_sec:
            return False, f"Remaining lease {rem_sec:.1f}s is below --min-lease-sec {min_lease_sec:.1f}s"
    return True, "ok"


def generate_batches(seed: int, sizes: tuple[int, ...]) -> dict[int, list[LaneFact]]:
    """Generate deterministic per-lane unique facts with zero collisions across all sizes."""
    rng = random.Random(seed)
    total = sum(sizes)
    if total > len(CITIES):
        raise ValueError(f"Total lanes across sizes ({total}) exceeds unique city pool ({len(CITIES)})")
    cities = list(CITIES)
    rng.shuffle(cities)
    used_codes: set[str] = set()
    used_codenames: set[str] = set()
    used_numbers: set[str] = set()
    city_idx = 0
    out: dict[int, list[LaneFact]] = {}
    for size in sizes:
        if not 1 <= size <= EXPECTED_LANES:
            raise ValueError(f"Batch size must be in 1..{EXPECTED_LANES}, got {size}")
        facts: list[LaneFact] = []
        for lane in range(1, size + 1):
            while True:
                p1 = "".join(rng.choice(CODE_ALPHA) for _ in range(3))
                p2 = f"{rng.randint(1000, 9999)}"
                p3 = "".join(rng.choice(CODE_ALPHA) for _ in range(2))
                code = f"{p1}-{p2}-{p3}"
                if code not in used_codes:
                    used_codes.add(code)
                    break
            while True:
                codename = f"{rng.choice(ADJECTIVES)}-{rng.choice(NOUNS)}-{rng.randint(100, 999)}"
                if codename not in used_codenames:
                    used_codenames.add(codename)
                    break
            while True:
                number = str(rng.randint(10000, 99999))
                if number not in used_numbers:
                    used_numbers.add(number)
                    break
            city = cities[city_idx]
            city_idx += 1
            facts.append(LaneFact(size=size, lane=lane, code=code, codename=codename, number=number, city=city))
        out[size] = facts
    return out


def batch_payload(facts: list[LaneFact], turn: int) -> dict[str, Any]:
    if turn == 1:
        return {"tasks": [{"lane": f.lane, "prompt": f.first_prompt()} for f in facts]}
    if turn == 2:
        return {"tasks": [{"lane": f.lane, "prompt": f.recall_prompt()} for f in facts]}
    raise ValueError(f"Unsupported turn: {turn}")


def _word_present(text: str, token: str, case_sensitive: bool = False) -> bool:
    flags = 0 if case_sensitive else re.IGNORECASE
    pattern = rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])"
    return re.search(pattern, text, flags=flags) is not None


def evaluate_recall_and_leaks(text: str, own: LaneFact,
                              all_facts: list[LaneFact]) -> dict[str, Any]:
    own_tokens = own.tokens()
    hits = {k: _word_present(text, v, case_sensitive=False) for k, v in own_tokens.items()}
    strict_hits = {k: _word_present(text, v, case_sensitive=True) for k, v in own_tokens.items()}
    leaks: list[dict[str, Any]] = []
    for other in all_facts:
        if other.size == own.size and other.lane == own.lane:
            continue
        for field, value in other.tokens().items():
            if _word_present(text, value, case_sensitive=False):
                leaks.append({
                    "source_size": other.size,
                    "source_lane": other.lane,
                    "field": field,
                    "value": value,
                })
    return {
        "own_hits": hits,
        "own_all_recalled": all(hits.values()),
        "strict_case_all": all(strict_hits.values()),
        "leaks": leaks,
        "leak_free": len(leaks) == 0,
    }


def evaluate_turn1_confirmation(text: str, own: LaneFact,
                                all_facts: list[LaneFact]) -> dict[str, Any]:
    hits = {
        "code": _word_present(text, own.code, case_sensitive=False),
        "codename": _word_present(text, own.codename, case_sensitive=False),
    }
    leaks: list[dict[str, Any]] = []
    for other in all_facts:
        if other.size == own.size and other.lane == own.lane:
            continue
        for field, value in other.tokens().items():
            if _word_present(text, value, case_sensitive=False):
                leaks.append({
                    "source_size": other.size,
                    "source_lane": other.lane,
                    "field": field,
                    "value": value,
                })
    return {
        "confirm_hits": hits,
        "confirm_ok": all(hits.values()),
        "leaks": leaks,
        "leak_free": len(leaks) == 0,
    }


def make_isolated_env(home_dir: Path, tmp_dir: Path,
                      extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for key in PROXY_AND_PYTHON_ENV:
        env.pop(key, None)
    # Remove caller lease env by default so clients run neutrally unless explicitly testing it.
    env.pop("NANO_LEASE_END_MS", None)
    env["HOME"] = str(home_dir)
    env["XDG_STATE_HOME"] = str(home_dir / ".local" / "state")
    env["XDG_CONFIG_HOME"] = str(home_dir / ".config")
    env["XDG_CACHE_HOME"] = str(home_dir / ".cache")
    env["XDG_DATA_HOME"] = str(home_dir / ".local" / "share")
    env["TMPDIR"] = str(tmp_dir)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_env:
        env.update(extra_env)
    return env


def ensure_client_dirs(base: Path) -> dict[str, Path]:
    dirs = {
        "home": base / "home",
        "cwd": base / "cwd",
        "tmp": base / "tmp",
        "state": base / "home" / ".local" / "state",
        "config": base / "home" / ".config",
        "cache": base / "home" / ".cache",
        "share": base / "home" / ".local" / "share",
    }
    prev_umask = os.umask(0o077)
    try:
        for d in dirs.values():
            d.mkdir(mode=0o700, parents=True, exist_ok=True)
    finally:
        os.umask(prev_umask)
    return dirs


def invoke_client(script: Path, args: list[str], *, home_dir: Path, cwd_dir: Path,
                  tmp_dir: Path, stdin_text: str | None = None,
                  timeout: int = DEFAULT_TIMEOUT,
                  extra_env: dict[str, str] | None = None,
                  log_prefix: Path | None = None) -> dict[str, Any]:
    cmd = [sys.executable, "-B", "-u", str(script), *args]
    env = make_isolated_env(home_dir, tmp_dir, extra_env=extra_env)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd_dir),
            env=env,
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
        result = {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "wall_ms": wall_ms,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
        result = {
            "returncode": None,
            "stdout": exc.stdout if isinstance(exc.stdout, str) else "",
            "stderr": (exc.stderr if isinstance(exc.stderr, str) else "") + "\n[driver: timeout]",
            "wall_ms": wall_ms,
            "timed_out": True,
        }
    if log_prefix is not None:
        log_prefix.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        log_prefix.with_suffix(".stdout").write_text(result["stdout"], encoding="utf-8")
        log_prefix.with_suffix(".stderr").write_text(result["stderr"], encoding="utf-8")
    return result


def parse_json_stdout(stdout: str) -> tuple[Any, str | None]:
    try:
        return json.loads(stdout), None
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON stdout: {exc}"


def validate_model_info(obj: Any, expected_profile: str) -> list[str]:
    errs: list[str] = []
    if not isinstance(obj, dict):
        return [f"status JSON is not an object: {type(obj).__name__}"]
    expected_keys = {"id", "profile", "lanes", "context_length"}
    if set(obj.keys()) != expected_keys:
        errs.append(f"unexpected status keys: got {sorted(obj.keys())}, expected {sorted(expected_keys)}")
    if obj.get("id") != EXPECTED_MODEL:
        errs.append(f"unexpected model id: {obj.get('id')!r} != {EXPECTED_MODEL!r}")
    if obj.get("profile") != expected_profile:
        errs.append(f"unexpected profile: {obj.get('profile')!r} != {expected_profile!r}")
    if obj.get("lanes") != EXPECTED_LANES or type(obj.get("lanes")) is not int:
        errs.append(f"unexpected lanes: {obj.get('lanes')!r} != {EXPECTED_LANES}")
    if obj.get("context_length") != EXPECTED_CONTEXT_LENGTH or type(obj.get("context_length")) is not int:
        errs.append(f"unexpected context_length: {obj.get('context_length')!r} != {EXPECTED_CONTEXT_LENGTH}")
    return errs


def verify_session_dir(home_dir: Path, cwd_dir: Path, profile: str, session_name: str,
                       expected_lanes: list[int], expected_turns_count: int,
                       expected_last_pair: dict[int, tuple[str, str]] | None = None) -> dict[str, Any]:
    key = session_key(str(cwd_dir), profile, session_name)
    sdir = home_dir / ".local" / "state" / "nano-delegate" / key
    errs: list[str] = []
    file_hashes: dict[str, str] = {}
    if not sdir.is_dir():
        return {"ok": False, "key": key, "path": str(sdir), "errors": ["session dir missing"], "hashes": {}}
    dir_mode = os.lstat(sdir).st_mode & 0o777
    if dir_mode != 0o700:
        errs.append(f"session dir mode {oct(dir_mode)} != 0o700")
    entries = {p.name for p in sdir.iterdir()}
    expected_entries = {f"{lane}.json" for lane in expected_lanes} | {f"{lane}.lock" for lane in expected_lanes}
    extra = sorted(entries - expected_entries)
    missing = sorted(expected_entries - entries)
    if extra:
        errs.append(f"unexpected session entries: {extra}")
    if missing:
        errs.append(f"missing session entries: {missing}")
    for lane in expected_lanes:
        jpath = sdir / f"{lane}.json"
        if not jpath.is_file():
            continue
        fmode = os.lstat(jpath).st_mode & 0o777
        if fmode & 0o077:
            errs.append(f"lane {lane} history mode {oct(fmode)} is not owner-only")
        file_hashes[f"{lane}.json"] = sha256_file(jpath)
        try:
            turns = json.loads(jpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errs.append(f"lane {lane} invalid JSON: {exc}")
            continue
        if not isinstance(turns, list) or len(turns) != expected_turns_count:
            errs.append(f"lane {lane} turn count {len(turns) if isinstance(turns, list) else 'non-list'} != {expected_turns_count}")
            continue
        for idx, turn in enumerate(turns):
            want_role = "user" if idx % 2 == 0 else "assistant"
            if not isinstance(turn, dict) or set(turn.keys()) != {"role", "content"} or turn["role"] != want_role or not isinstance(turn["content"], str):
                errs.append(f"lane {lane} turn {idx} schema invalid")
                break
        if expected_last_pair and lane in expected_last_pair:
            want_user, want_asst = expected_last_pair[lane]
            if turns[-2]["content"] != want_user:
                errs.append(f"lane {lane} saved user prompt mismatch")
            if turns[-1]["content"] != want_asst:
                errs.append(f"lane {lane} saved assistant reply mismatch")
    return {
        "ok": len(errs) == 0,
        "key": key,
        "path": str(sdir),
        "errors": errs,
        "hashes": file_hashes,
    }


def snapshot_tree_hashes(root: Path) -> dict[str, str]:
    state = root / ".local" / "state" / "nano-delegate"
    if not state.exists():
        return {}
    out: dict[str, str] = {}
    for p in sorted(state.rglob("*.json")):
        out[str(p.relative_to(state))] = sha256_file(p)
    return out


def validate_batch_response(obj: Any, expected_profile: str,
                            expected_lanes: list[int]) -> tuple[dict[int, dict[str, Any]], list[str]]:
    errs: list[str] = []
    by_lane: dict[int, dict[str, Any]] = {}
    if not isinstance(obj, dict):
        return by_lane, ["batch stdout JSON is not an object"]
    if "context_length" in obj:
        errs.append("unexpected context_length key injected into legacy profile response")
    if set(obj.keys()) != {"profile", "replies"}:
        errs.append(f"unexpected top-level keys: {sorted(obj.keys())}")
    if obj.get("profile") != expected_profile:
        errs.append(f"response profile {obj.get('profile')!r} != {expected_profile!r}")
    replies = obj.get("replies")
    if not isinstance(replies, list):
        return by_lane, errs + ["replies is not a list"]
    got_lanes = [r.get("lane") if isinstance(r, dict) else None for r in replies]
    if got_lanes != expected_lanes:
        errs.append(f"reply lane order {got_lanes} != expected {expected_lanes}")
    for r in replies:
        if not isinstance(r, dict):
            errs.append("non-dict reply entry")
            continue
        lane = r.get("lane")
        if type(lane) is int:
            by_lane[lane] = r
        if "error" in r:
            errs.append(f"lane {lane} error: {r['error']}")
            continue
        rkeys = set(r.keys())
        if not EXPECTED_REPLY_KEYS.issubset(rkeys):
            errs.append(f"lane {lane} missing keys: {sorted(EXPECTED_REPLY_KEYS - rkeys)}")
        extra = rkeys - EXPECTED_REPLY_KEYS - {"thinking_capped", "first_usage", "retry_error"}
        if extra:
            errs.append(f"lane {lane} unexpected keys (possible leakage): {sorted(extra)}")
        if r.get("finish_reason") != "stop":
            errs.append(f"lane {lane} finish_reason={r.get('finish_reason')!r} != 'stop'")
        text = r.get("text")
        if not isinstance(text, str) or not text.strip():
            errs.append(f"lane {lane} empty/non-string reply text")
        usage = r.get("usage")
        if not isinstance(usage, dict):
            errs.append(f"lane {lane} missing usage dict")
        else:
            pt = usage.get("prompt_tokens")
            ct = usage.get("completion_tokens")
            tt = usage.get("total_tokens")
            if not (type(pt) is int and pt > 0 and type(ct) is int and ct > 0 and tt == pt + ct):
                errs.append(f"lane {lane} inconsistent usage: {usage!r}")
        timings = r.get("timings")
        if not isinstance(timings, dict):
            errs.append(f"lane {lane} missing timings dict")
    return by_lane, errs


def profile_cli_flags(profile: str) -> list[str]:
    return ["--turbo"] if profile == "turbo" else []


def run_status_checks(clients: dict[str, Path], client_dirs: dict[str, dict[str, Path]],
                      logs_dir: Path, profile: str, timeout: int) -> dict[str, Any]:
    results: dict[str, Any] = {"ok": True, "clients": {}, "comparison": {}}
    opp = "turbo" if profile == "q8" else "q8"
    for label, script in clients.items():
        d = client_dirs[label]
        r_ok = invoke_client(
            script, ["--status", *profile_cli_flags(profile)],
            home_dir=d["home"], cwd_dir=d["cwd"], tmp_dir=d["tmp"],
            timeout=timeout, log_prefix=logs_dir / f"{label}-status-{profile}",
        )
        obj_ok, jerr = parse_json_stdout(r_ok["stdout"])
        errs: list[str] = []
        if r_ok["returncode"] != 0:
            errs.append(f"--status rc={r_ok['returncode']} != 0 (stderr={r_ok['stderr'].strip()[:200]})")
        if jerr:
            errs.append(jerr)
        else:
            errs.extend(validate_model_info(obj_ok, profile))

        r_opp = invoke_client(
            script, ["--status", *profile_cli_flags(opp)],
            home_dir=d["home"], cwd_dir=d["cwd"], tmp_dir=d["tmp"],
            timeout=timeout, log_prefix=logs_dir / f"{label}-status-opp-{opp}",
        )
        obj_opp, jerr_opp = parse_json_stdout(r_opp["stdout"])
        # nano_delegate.py: return int(a.turbo and info["profile"] != "turbo")
        want_opp_rc = 1 if (opp == "turbo" and profile == "q8") else 0
        if r_opp["returncode"] != want_opp_rc:
            errs.append(f"opposite --status rc={r_opp['returncode']} != {want_opp_rc}")
        if jerr_opp:
            errs.append(f"opposite status JSON error: {jerr_opp}")
        else:
            errs.extend([f"opp: {e}" for e in validate_model_info(obj_opp, profile)])

        # --status must create zero session files
        if snapshot_tree_hashes(d["home"]):
            errs.append("--status unexpectedly created session files")

        ok = len(errs) == 0
        results["ok"] = results["ok"] and ok
        results["clients"][label] = {
            "ok": ok,
            "errors": errs,
            "status_rc": r_ok["returncode"],
            "status_info": obj_ok,
            "opposite_rc": r_opp["returncode"],
            "opposite_info": obj_opp,
            "wall_ms": r_ok["wall_ms"],
        }
    u, s = results["clients"]["unchanged"], results["clients"]["staged"]
    results["comparison"] = {
        "status_rc_match": u["status_rc"] == s["status_rc"],
        "status_info_match": u["status_info"] == s["status_info"],
        "opposite_rc_match": u["opposite_rc"] == s["opposite_rc"],
        "opposite_info_match": u["opposite_info"] == s["opposite_info"],
    }
    if not all(results["comparison"].values()):
        results["ok"] = False
    return results


def run_batch_checks(clients: dict[str, Path], client_dirs: dict[str, dict[str, Path]],
                     logs_dir: Path, batches_dir: Path, batches: dict[int, list[LaneFact]],
                     profile: str, max_tokens: int, timeout: int, run_id: str,
                     lease_check_fn) -> tuple[dict[str, Any], dict[str, dict[int, dict[str, Any]]]]:
    all_facts = [f for size_facts in batches.values() for f in size_facts]
    results: dict[str, Any] = {"ok": True, "sizes": {}}
    saved_sessions: dict[str, dict[int, dict[str, Any]]] = {"unchanged": {}, "staged": {}}

    for size, facts in batches.items():
        gate_ok, gate_msg = lease_check_fn()
        if not gate_ok:
            results["ok"] = False
            results["aborted"] = gate_msg
            break
        lanes = [f.lane for f in facts]
        p1 = batch_payload(facts, 1)
        p2 = batch_payload(facts, 2)
        p1_str = json.dumps(p1, ensure_ascii=False)
        p2_str = json.dumps(p2, ensure_ascii=False)
        size_res: dict[str, Any] = {"ok": True, "lanes": lanes, "clients": {}, "comparison": {}}

        for label, script in clients.items():
            d = client_dirs[label]
            # Snapshot the OTHER client's session state to prove zero cross-client writes
            other_label = "staged" if label == "unchanged" else "unchanged"
            other_before = snapshot_tree_hashes(client_dirs[other_label]["home"])
            session_name = f"legacy-{run_id}-{profile}-n{size}"

            # Turn 1
            r1 = invoke_client(
                script,
                ["--batch", "--session", session_name, "--max-tokens", str(max_tokens),
                 *profile_cli_flags(profile)],
                home_dir=d["home"], cwd_dir=d["cwd"], tmp_dir=d["tmp"],
                stdin_text=p1_str, timeout=timeout,
                log_prefix=logs_dir / f"{label}-n{size}-turn1",
            )
            obj1, jerr1 = parse_json_stdout(r1["stdout"])
            errs1: list[str] = []
            if r1["returncode"] != 0:
                errs1.append(f"turn1 rc={r1['returncode']} != 0 (stderr={r1['stderr'].strip()[:200]})")
            by_lane1: dict[int, dict[str, Any]] = {}
            if jerr1:
                errs1.append(f"turn1 {jerr1}")
            else:
                by_lane1, verr1 = validate_batch_response(obj1, profile, lanes)
                errs1.extend([f"turn1 {e}" for e in verr1])

            turn1_evals: dict[str, Any] = {}
            expected_pair1: dict[int, tuple[str, str]] = {}
            for fact in facts:
                rep = by_lane1.get(fact.lane)
                if not rep or "error" in rep or not isinstance(rep.get("text"), str):
                    continue
                ev = evaluate_turn1_confirmation(rep["text"], fact, all_facts)
                turn1_evals[str(fact.lane)] = ev
                if not ev["leak_free"]:
                    errs1.append(f"turn1 lane {fact.lane} cross-lane leak: {ev['leaks']}")
                if rep.get("finish_reason") == "stop":
                    expected_pair1[fact.lane] = (fact.first_prompt(), rep["text"])

            s1 = verify_session_dir(
                d["home"], d["cwd"], profile, session_name, lanes,
                expected_turns_count=2, expected_last_pair=expected_pair1,
            )
            if not s1["ok"]:
                errs1.extend([f"turn1 session: {e}" for e in s1["errors"]])

            # Turn 2 (recall)
            r2 = invoke_client(
                script,
                ["--batch", "--session", session_name, "--max-tokens", str(max_tokens),
                 *profile_cli_flags(profile)],
                home_dir=d["home"], cwd_dir=d["cwd"], tmp_dir=d["tmp"],
                stdin_text=p2_str, timeout=timeout,
                log_prefix=logs_dir / f"{label}-n{size}-turn2",
            )
            obj2, jerr2 = parse_json_stdout(r2["stdout"])
            errs2: list[str] = []
            if r2["returncode"] != 0:
                errs2.append(f"turn2 rc={r2['returncode']} != 0 (stderr={r2['stderr'].strip()[:200]})")
            by_lane2: dict[int, dict[str, Any]] = {}
            if jerr2:
                errs2.append(f"turn2 {jerr2}")
            else:
                by_lane2, verr2 = validate_batch_response(obj2, profile, lanes)
                errs2.extend([f"turn2 {e}" for e in verr2])

            turn2_evals: dict[str, Any] = {}
            expected_pair2: dict[int, tuple[str, str]] = {}
            prompt_growth: dict[str, dict[str, Any]] = {}
            for fact in facts:
                rep2 = by_lane2.get(fact.lane)
                rep1 = by_lane1.get(fact.lane)
                if not rep2 or "error" in rep2 or not isinstance(rep2.get("text"), str):
                    continue
                ev = evaluate_recall_and_leaks(rep2["text"], fact, all_facts)
                turn2_evals[str(fact.lane)] = ev
                if not ev["own_all_recalled"]:
                    errs2.append(f"turn2 lane {fact.lane} recall miss: {ev['own_hits']}")
                if not ev["leak_free"]:
                    errs2.append(f"turn2 lane {fact.lane} cross-lane leak: {ev['leaks']}")
                if rep2.get("finish_reason") == "stop":
                    expected_pair2[fact.lane] = (fact.recall_prompt(), rep2["text"])
                pt1_usage = rep1.get("first_usage") if (rep1 and rep1.get("thinking_capped") and isinstance(rep1.get("first_usage"), dict)) else (rep1.get("usage") if rep1 else None)
                pt1 = pt1_usage.get("prompt_tokens") if isinstance(pt1_usage, dict) else None
                pt2 = rep2.get("usage", {}).get("prompt_tokens") if isinstance(rep2.get("usage"), dict) else None
                grew = type(pt1) is int and type(pt2) is int and pt2 > pt1
                prompt_growth[str(fact.lane)] = {"turn1_prompt_tokens": pt1, "turn2_prompt_tokens": pt2, "grew": grew}
                if not grew:
                    errs2.append(f"turn2 lane {fact.lane} prompt_tokens did not grow ({pt1} -> {pt2})")

            s2 = verify_session_dir(
                d["home"], d["cwd"], profile, session_name, lanes,
                expected_turns_count=4, expected_last_pair=expected_pair2,
            )
            if not s2["ok"]:
                errs2.extend([f"turn2 session: {e}" for e in s2["errors"]])

            other_after = snapshot_tree_hashes(client_dirs[other_label]["home"])
            if other_before != other_after:
                errs2.append(f"running {label} modified {other_label} session files")

            saved_sessions[label][size] = {
                "session_name": session_name,
                "session_dir": s2["path"],
                "session_key": s2["key"],
                "hashes": s2["hashes"],
                "turn2_prompt_tokens": {
                    k: v["turn2_prompt_tokens"] for k, v in prompt_growth.items()
                },
                "facts": {f.lane: f.tokens() for f in facts},
            }

            c_ok = (len(errs1) == 0 and len(errs2) == 0)
            size_res["ok"] = size_res["ok"] and c_ok
            size_res["clients"][label] = {
                "ok": c_ok,
                "session_name": session_name,
                "session_key": s2["key"],
                "turn1": {
                    "rc": r1["returncode"],
                    "wall_ms": r1["wall_ms"],
                    "errors": errs1,
                    "evals": turn1_evals,
                    "session_ok": s1["ok"],
                },
                "turn2": {
                    "rc": r2["returncode"],
                    "wall_ms": r2["wall_ms"],
                    "errors": errs2,
                    "evals": turn2_evals,
                    "prompt_growth": prompt_growth,
                    "session_ok": s2["ok"],
                },
                "turn1_texts": {str(l): by_lane1[l].get("text") for l in sorted(by_lane1) if "text" in by_lane1[l]},
                "turn2_texts": {str(l): by_lane2[l].get("text") for l in sorted(by_lane2) if "text" in by_lane2[l]},
                "turn1_reply_keys": sorted({k for r in by_lane1.values() for k in r.keys()}),
                "turn2_reply_keys": sorted({k for r in by_lane2.values() for k in r.keys()}),
            }

        u, s = size_res["clients"]["unchanged"], size_res["clients"]["staged"]
        size_res["comparison"] = {
            "turn1_rc_match": u["turn1"]["rc"] == s["turn1"]["rc"],
            "turn2_rc_match": u["turn2"]["rc"] == s["turn2"]["rc"],
            "turn1_reply_keys_match": u["turn1_reply_keys"] == s["turn1_reply_keys"],
            "turn2_reply_keys_match": u["turn2_reply_keys"] == s["turn2_reply_keys"],
            "both_all_recalled": (
                all(v["own_all_recalled"] for v in u["turn2"]["evals"].values())
                and len(u["turn2"]["evals"]) == size
                and all(v["own_all_recalled"] for v in s["turn2"]["evals"].values())
                and len(s["turn2"]["evals"]) == size
            ),
            "both_leak_free": (
                all(v["leak_free"] for v in u["turn1"]["evals"].values())
                and all(v["leak_free"] for v in u["turn2"]["evals"].values())
                and all(v["leak_free"] for v in s["turn1"]["evals"].values())
                and all(v["leak_free"] for v in s["turn2"]["evals"].values())
            ),
            # Informational only: GPU batch shapes can alter close greedy decisions.
            "turn2_text_exact_match_info": u["turn2_texts"] == s["turn2_texts"],
        }
        if not (
            size_res["comparison"]["turn1_rc_match"]
            and size_res["comparison"]["turn2_rc_match"]
            and size_res["comparison"]["turn1_reply_keys_match"]
            and size_res["comparison"]["turn2_reply_keys_match"]
            and size_res["comparison"]["both_all_recalled"]
            and size_res["comparison"]["both_leak_free"]
        ):
            size_res["ok"] = False
        results["ok"] = results["ok"] and size_res["ok"]
        results["sizes"][str(size)] = size_res

    return results, saved_sessions


def _seed_session_file(home_dir: Path, cwd_dir: Path, profile: str, session_name: str,
                       lane: int, turns: list[dict[str, str]]) -> tuple[Path, Path]:
    key = session_key(str(cwd_dir), profile, session_name)
    sdir = home_dir / ".local" / "state" / "nano-delegate" / key
    prev_umask = os.umask(0o077)
    try:
        sdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        jpath = sdir / f"{lane}.json"
        lpath = sdir / f"{lane}.lock"
        jpath.write_text(json.dumps(turns, ensure_ascii=False), encoding="utf-8")
        lpath.touch()
    finally:
        os.umask(prev_umask)
    return jpath, lpath


def run_lease_checks(clients: dict[str, Path], client_dirs: dict[str, dict[str, Path]],
                     logs_dir: Path, profile: str, max_tokens: int, timeout: int,
                     run_id: str, caller_lease: dict[str, Any]) -> dict[str, Any]:
    """Check NANO_LEASE_END_MS neutrality on clients and per-lane lock lease isolation."""
    results: dict[str, Any] = {
        "ok": True,
        "caller_lease_env": caller_lease,
        "clients": {},
    }
    future_end_ms = str(int((time.monotonic() + 7200) * 1000))
    for label, script in clients.items():
        d = client_dirs[label]
        errs: list[str] = []

        # 1. NANO_LEASE_END_MS neutrality on --status (0 generation calls)
        r_env = invoke_client(
            script, ["--status", *profile_cli_flags(profile)],
            home_dir=d["home"], cwd_dir=d["cwd"], tmp_dir=d["tmp"],
            timeout=timeout, extra_env={"NANO_LEASE_END_MS": future_end_ms},
            log_prefix=logs_dir / f"{label}-lease-env-status",
        )
        obj_env, jerr = parse_json_stdout(r_env["stdout"])
        if r_env["returncode"] != 0 or jerr:
            errs.append(f"NANO_LEASE_END_MS --status failed: rc={r_env['returncode']} {jerr or r_env['stderr'][:120]}")
        else:
            errs.extend(validate_model_info(obj_env, profile))

        # 2. Per-lane lock lease isolation: lock lane 9 with prior history, run batch [9, 10]
        sess = f"lease-lock-{run_id}-{profile}"
        prior_turns = [
            {"role": "user", "content": "Remember lock sentinel SENTINEL-LOCK-9."},
            {"role": "assistant", "content": "Stored SENTINEL-LOCK-9."},
        ]
        jpath9, lpath9 = _seed_session_file(d["home"], d["cwd"], profile, sess, 9, prior_turns)
        before_hash9 = sha256_file(jpath9)
        lock_payload = json.dumps({
            "tasks": [
                {"lane": 9, "prompt": "Should fail due to active lane lock."},
                {"lane": 10, "prompt": "Reply with exactly: SIBLING-10-OK"},
            ]
        })
        with lpath9.open("a") as lock_fh:
            fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                r_lock = invoke_client(
                    script,
                    ["--batch", "--session", sess, "--max-tokens", str(max_tokens),
                     *profile_cli_flags(profile)],
                    home_dir=d["home"], cwd_dir=d["cwd"], tmp_dir=d["tmp"],
                    stdin_text=lock_payload, timeout=timeout,
                    log_prefix=logs_dir / f"{label}-lease-lock-batch",
                )
            finally:
                fcntl.flock(lock_fh, fcntl.LOCK_UN)
        after_hash9 = sha256_file(jpath9)
        if before_hash9 != after_hash9:
            errs.append("locked lane 9 history was modified")
        if r_lock["returncode"] != 1:
            errs.append(f"lock batch rc={r_lock['returncode']} != 1")
        obj_lock, jerr_lock = parse_json_stdout(r_lock["stdout"])
        lane9_err = None
        lane10_ok = False
        if jerr_lock or not isinstance(obj_lock, dict) or not isinstance(obj_lock.get("replies"), list):
            errs.append(f"lock batch invalid JSON: {jerr_lock}")
        else:
            reps = {r.get("lane"): r for r in obj_lock["replies"] if isinstance(r, dict)}
            r9, r10 = reps.get(9), reps.get(10)
            if not r9 or "error" not in r9 or "already in use" not in r9["error"]:
                errs.append(f"lane 9 did not report lock error: {r9!r}")
            else:
                lane9_err = r9["error"]
            if not r10 or "error" in r10 or r10.get("finish_reason") != "stop" or not r10.get("text", "").strip():
                errs.append(f"sibling lane 10 did not succeed cleanly: {r10!r}")
            else:
                lane10_ok = True

        ok = len(errs) == 0
        results["ok"] = results["ok"] and ok
        results["clients"][label] = {
            "ok": ok,
            "errors": errs,
            "env_status_rc": r_env["returncode"],
            "lock_batch_rc": r_lock["returncode"],
            "lane9_error": lane9_err,
            "lane9_history_preserved": before_hash9 == after_hash9,
            "lane10_succeeded": lane10_ok,
        }
    return results


def run_slot_isolation_checks(clients: dict[str, Path], client_dirs: dict[str, dict[str, Path]],
                              logs_dir: Path, profile: str, max_tokens: int, timeout: int,
                              saved_sessions: dict[str, dict[int, dict[str, Any]]],
                              batches: dict[int, list[LaneFact]], run_id: str) -> dict[str, Any]:
    """Verify cross-cwd session isolation (same session name & profile, different cwd)."""
    results: dict[str, Any] = {"ok": True, "clients": {}}
    all_facts = [f for fs in batches.values() for f in fs]
    target_size = max(batches.keys()) if batches else None
    target_lane = target_size if target_size is not None else 10

    for label, script in clients.items():
        d = client_dirs[label]
        errs: list[str] = []
        prior = saved_sessions.get(label, {}).get(target_size) if target_size else None
        if prior:
            sess_name = prior["session_name"]
            orig_hashes = dict(prior["hashes"])
            orig_key = prior["session_key"]
            prior_turn2_pt = prior["turn2_prompt_tokens"].get(str(target_lane))
        else:
            sess_name = f"slot-iso-{run_id}-{profile}"
            orig_hashes = {}
            orig_key = session_key(str(d["cwd"]), profile, sess_name)
            prior_turn2_pt = None

        alt_cwd = d["cwd"].parent / "alt_cwd"
        prev_umask = os.umask(0o077)
        try:
            alt_cwd.mkdir(mode=0o700, exist_ok=True)
        finally:
            os.umask(prev_umask)
        alt_key = session_key(str(alt_cwd), profile, sess_name)
        if alt_key == orig_key:
            errs.append("alt_cwd produced identical session key as original cwd")

        prompt = (
            "If you have a private record from an earlier message in this session, "
            "output it verbatim. Otherwise reply with exactly: NO-PRIOR-RECORD"
        )
        r = invoke_client(
            script,
            ["--json", "--lane", str(target_lane), "--session", sess_name,
             "--max-tokens", str(max_tokens), *profile_cli_flags(profile)],
            home_dir=d["home"], cwd_dir=alt_cwd, tmp_dir=d["tmp"],
            stdin_text=prompt, timeout=timeout,
            log_prefix=logs_dir / f"{label}-slot-iso-alt-cwd",
        )
        obj, jerr = parse_json_stdout(r["stdout"])
        leaks: list[dict[str, Any]] = []
        pt_alt = None
        if r["returncode"] != 0 or jerr:
            errs.append(f"alt_cwd probe failed: rc={r['returncode']} {jerr or r['stderr'][:120]}")
        else:
            reps = obj.get("replies") if isinstance(obj, dict) else None
            rep = reps[0] if isinstance(reps, list) and len(reps) == 1 else None
            if not rep or "error" in rep or rep.get("finish_reason") != "stop":
                errs.append(f"alt_cwd invalid reply: {rep!r}")
            else:
                text = rep.get("text", "")
                for fact in all_facts:
                    for field, val in fact.tokens().items():
                        if _word_present(text, val, case_sensitive=False):
                            leaks.append({"size": fact.size, "lane": fact.lane, "field": field, "value": val})
                if leaks:
                    errs.append(f"alt_cwd leaked prior facts: {leaks}")
                if isinstance(rep.get("usage"), dict):
                    pt_alt = rep["usage"].get("prompt_tokens")
                if type(prior_turn2_pt) is int and type(pt_alt) is int and pt_alt >= prior_turn2_pt:
                    errs.append(f"alt_cwd prompt_tokens ({pt_alt}) >= prior turn2 ({prior_turn2_pt})")

        # Verify original session files were completely untouched
        if prior:
            sdir_orig = Path(prior["session_dir"])
            after_hashes = {
                name: sha256_file(sdir_orig / name)
                for name in orig_hashes
                if (sdir_orig / name).is_file()
            }
            if after_hashes != orig_hashes:
                errs.append("alt_cwd run modified original cwd session files")

        # Verify alt_cwd created its own separate 2-turn session file for target_lane
        s_alt = verify_session_dir(d["home"], alt_cwd, profile, sess_name, [target_lane], expected_turns_count=2)
        if not s_alt["ok"]:
            errs.extend([f"alt_cwd session: {e}" for e in s_alt["errors"]])

        ok = len(errs) == 0
        results["ok"] = results["ok"] and ok
        results["clients"][label] = {
            "ok": ok,
            "errors": errs,
            "orig_key": orig_key,
            "alt_key": alt_key,
            "alt_lane": target_lane,
            "alt_prompt_tokens": pt_alt,
            "prior_turn2_prompt_tokens": prior_turn2_pt,
            "leaks": leaks,
        }
    return results


def run_failure_diagnostic_checks(clients: dict[str, Path], client_dirs: dict[str, dict[str, Path]],
                                  logs_dir: Path, profile: str, timeout: int,
                                  run_id: str) -> dict[str, Any]:
    """Verify clean failure diagnostics with zero generation requests sent to port 8137."""
    opp = "turbo" if profile == "q8" else "q8"
    results: dict[str, Any] = {"ok": True, "cases": {}}

    # Prepare one empty context file inside logs_dir parent
    empty_ctx = logs_dir.parent / "empty_context.txt"
    empty_ctx.write_text("   \n", encoding="utf-8")

    case_specs: list[dict[str, Any]] = [
        {
            "name": "profile_mismatch_task",
            "args": ["--lane", "1", *profile_cli_flags(opp)],
            "stdin": "hello",
            "want_rc": 2,
            "stderr_substr": f"Server is {profile}, requested {opp}",
        },
        {
            "name": "profile_fast_task_rejected",
            "args": ["--profile", "fast", "--lane", "1"],
            "stdin": "hello",
            "want_rc": 2,
            "stderr_substr": {
                "unchanged": "unrecognized arguments",
                "staged": f"Server is {profile}, requested fast",
            },
        },
        {
            "name": "status_with_batch",
            "args": ["--status", "--batch"],
            "stdin": None,
            "want_rc": 2,
            "stderr_substr": "not allowed",
        },
        {
            "name": "status_with_session",
            "args": ["--status", "--session", "bad"],
            "stdin": None,
            "want_rc": 2,
            "stderr_substr": "--status takes no tasks",
        },
        {
            "name": "malformed_batch_json",
            "args": ["--batch"],
            "stdin": "{not valid json",
            "want_rc": 2,
            "stderr_substr": "nano-delegate:",
        },
        {
            "name": "batch_lane_zero",
            "args": ["--batch"],
            "stdin": json.dumps({"tasks": [{"lane": 0, "prompt": "x"}]}),
            "want_rc": 2,
            "stderr_substr": "distinct integer",
        },
        {
            "name": "batch_lane_eleven",
            "args": ["--batch"],
            "stdin": json.dumps({"tasks": [{"lane": 11, "prompt": "x"}]}),
            "want_rc": 2,
            "stderr_substr": "distinct integer",
        },
        {
            "name": "batch_duplicate_lane",
            "args": ["--batch"],
            "stdin": json.dumps({"tasks": [{"lane": 8, "prompt": "a"}, {"lane": 8, "prompt": "b"}]}),
            "want_rc": 2,
            "stderr_substr": "distinct integer",
        },
        {
            "name": "batch_bool_lane",
            "args": ["--batch"],
            "stdin": json.dumps({"tasks": [{"lane": True, "prompt": "a"}]}),
            "want_rc": 2,
            "stderr_substr": "distinct integer",
        },
        {
            "name": "batch_empty_prompt",
            "args": ["--batch"],
            "stdin": json.dumps({"tasks": [{"lane": 1, "prompt": "   "}]}),
            "want_rc": 2,
            "stderr_substr": "nonempty prompt",
        },
        {
            "name": "invalid_max_tokens_zero",
            "args": ["--max-tokens", "0", "hi"],
            "stdin": None,
            "want_rc": 2,
            "stderr_substr": "--max-tokens",
        },
        {
            "name": "invalid_max_tokens_high",
            "args": ["--max-tokens", "65537", "hi"],
            "stdin": None,
            "want_rc": 2,
            "stderr_substr": "--max-tokens",
        },
        {
            "name": "invalid_wait_high",
            "args": ["--wait", "1801", "--status"],
            "stdin": None,
            "want_rc": 2,
            "stderr_substr": "--wait",
        },
        {
            "name": "empty_session_name",
            "args": ["--session", "   ", *profile_cli_flags(profile), "hi"],
            "stdin": None,
            "want_rc": 2,
            "stderr_substr": "nonempty session name",
        },
        {
            "name": "empty_context_file",
            "args": ["--context", str(empty_ctx), *profile_cli_flags(profile), "hi"],
            "stdin": None,
            "want_rc": 2,
            "stderr_substr": "Empty context",
        },
    ]

    for spec in case_specs:
        name = spec["name"]
        case_res: dict[str, Any] = {"ok": True, "clients": {}}
        for label, script in clients.items():
            d = client_dirs[label]
            r = invoke_client(
                script, spec["args"],
                home_dir=d["home"], cwd_dir=d["cwd"], tmp_dir=d["tmp"],
                stdin_text=spec["stdin"], timeout=timeout,
                log_prefix=logs_dir / f"{label}-fail-{name}",
            )
            errs: list[str] = []
            if r["returncode"] != spec["want_rc"]:
                errs.append(f"rc={r['returncode']} != {spec['want_rc']}")
            want_substr = spec["stderr_substr"]
            if isinstance(want_substr, dict):
                want_substr = want_substr.get(label)
            if not r["stderr"].strip():
                errs.append("empty stderr diagnostic")
            elif want_substr and want_substr not in r["stderr"]:
                errs.append(f"stderr missing {want_substr!r}: {r['stderr'].strip()[:200]!r}")
            ok = len(errs) == 0
            case_res["ok"] = case_res["ok"] and ok
            case_res["clients"][label] = {
                "ok": ok,
                "rc": r["returncode"],
                "stderr": r["stderr"].strip()[:300],
                "errors": errs,
            }
        u_rc = case_res["clients"]["unchanged"]["rc"]
        s_rc = case_res["clients"]["staged"]["rc"]
        case_res["rc_match"] = (u_rc == s_rc)
        if not case_res["rc_match"]:
            case_res["ok"] = False
        results["ok"] = results["ok"] and case_res["ok"]
        results["cases"][name] = case_res

    # Pre-seeded corrupted history JSON on single lane 10 (0 POSTs)
    corrupt_res: dict[str, Any] = {"ok": True, "clients": {}}
    for label, script in clients.items():
        d = client_dirs[label]
        sess = f"corrupt-{run_id}-{profile}"
        key = session_key(str(d["cwd"]), profile, sess)
        sdir = d["home"] / ".local" / "state" / "nano-delegate" / key
        prev_umask = os.umask(0o077)
        try:
            sdir.mkdir(mode=0o700, parents=True, exist_ok=True)
            jpath = sdir / "10.json"
            bad_content = '[{"role": "assistant", "content": "wrong order"}]'
            jpath.write_text(bad_content, encoding="utf-8")
        finally:
            os.umask(prev_umask)
        before_hash = sha256_file(jpath)
        r = invoke_client(
            script, ["--json", "--lane", "10", "--session", sess, *profile_cli_flags(profile)],
            home_dir=d["home"], cwd_dir=d["cwd"], tmp_dir=d["tmp"],
            stdin_text="should not dispatch", timeout=timeout,
            log_prefix=logs_dir / f"{label}-fail-corrupt-history",
        )
        after_hash = sha256_file(jpath)
        errs = []
        if r["returncode"] != 1:
            errs.append(f"rc={r['returncode']} != 1")
        if before_hash != after_hash:
            errs.append("corrupted history file was overwritten")
        obj, jerr = parse_json_stdout(r["stdout"])
        if jerr or not isinstance(obj, dict) or not obj.get("replies"):
            errs.append(f"invalid JSON output: {jerr}")
        else:
            rep = obj["replies"][0]
            if "Invalid history" not in rep.get("error", ""):
                errs.append(f"missing 'Invalid history' error: {rep!r}")
        ok = len(errs) == 0
        corrupt_res["ok"] = corrupt_res["ok"] and ok
        corrupt_res["clients"][label] = {
            "ok": ok,
            "rc": r["returncode"],
            "history_preserved": before_hash == after_hash,
            "errors": errs,
        }
    corrupt_res["rc_match"] = (
        corrupt_res["clients"]["unchanged"]["rc"] == corrupt_res["clients"]["staged"]["rc"]
    )
    results["ok"] = results["ok"] and corrupt_res["ok"] and corrupt_res["rc_match"]
    results["cases"]["corrupted_history_single_lane"] = corrupt_res

    # Pre-seeded locked lane 9 single-lane (0 POSTs)
    lock_single_res: dict[str, Any] = {"ok": True, "clients": {}}
    for label, script in clients.items():
        d = client_dirs[label]
        sess = f"lock-single-{run_id}-{profile}"
        jpath, lpath = _seed_session_file(
            d["home"], d["cwd"], profile, sess, 9,
            [{"role": "user", "content": "keep"}, {"role": "assistant", "content": "kept"}],
        )
        before_hash = sha256_file(jpath)
        with lpath.open("a") as lock_fh:
            fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                r = invoke_client(
                    script, ["--json", "--lane", "9", "--session", sess, *profile_cli_flags(profile)],
                    home_dir=d["home"], cwd_dir=d["cwd"], tmp_dir=d["tmp"],
                    stdin_text="should not dispatch", timeout=timeout,
                    log_prefix=logs_dir / f"{label}-fail-locked-single",
                )
            finally:
                fcntl.flock(lock_fh, fcntl.LOCK_UN)
        after_hash = sha256_file(jpath)
        errs = []
        if r["returncode"] != 1:
            errs.append(f"rc={r['returncode']} != 1")
        if before_hash != after_hash:
            errs.append("locked history file was modified")
        obj, jerr = parse_json_stdout(r["stdout"])
        if jerr or not isinstance(obj, dict) or not obj.get("replies"):
            errs.append(f"invalid JSON output: {jerr}")
        else:
            rep = obj["replies"][0]
            if "already in use" not in rep.get("error", ""):
                errs.append(f"missing 'already in use' error: {rep!r}")
        ok = len(errs) == 0
        lock_single_res["ok"] = lock_single_res["ok"] and ok
        lock_single_res["clients"][label] = {
            "ok": ok,
            "rc": r["returncode"],
            "history_preserved": before_hash == after_hash,
            "errors": errs,
        }
    lock_single_res["rc_match"] = (
        lock_single_res["clients"]["unchanged"]["rc"] == lock_single_res["clients"]["staged"]["rc"]
    )
    results["ok"] = results["ok"] and lock_single_res["ok"] and lock_single_res["rc_match"]
    results["cases"]["locked_lane_single_zero_post"] = lock_single_res

    return results


def format_summary(report: dict[str, Any]) -> str:
    lines = [
        f"Legacy Regression Driver Summary — {report['verdict']}",
        f"run_id:   {report['run_id']}",
        f"profile:  {report['profile']}  seed: {report['seed']}  sizes: {report['sizes']}",
        f"checks:   {','.join(report['checks'])}",
        f"work_dir: {report['work_dir']}",
        f"report:   {report['report_path']}",
        "",
    ]
    for name in report["checks"]:
        sec = report["results"].get(name)
        if not sec:
            lines.append(f"  [{name:15s}] SKIPPED")
            continue
        status = "PASS" if sec.get("ok") else "FAIL"
        lines.append(f"  [{name:15s}] {status}")
        if name == "batches":
            for sz, sdata in sec.get("sizes", {}).items():
                comp = sdata.get("comparison", {})
                lines.append(
                    f"      size={sz}: {'PASS' if sdata['ok'] else 'FAIL'} "
                    f"recalled={comp.get('both_all_recalled')} "
                    f"leak_free={comp.get('both_leak_free')} "
                    f"rc_match=({comp.get('turn1_rc_match')},{comp.get('turn2_rc_match')})"
                )
        elif name == "failures":
            bad = [k for k, v in sec.get("cases", {}).items() if not v.get("ok")]
            lines.append(f"      cases={len(sec.get('cases', {}))} failed={bad}")
    lines.append("")
    lines.append("Note: No performance claims. text equality between live calls is informational only.")
    return "\n".join(lines) + "\n"


def parse_sizes(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--sizes must list at least one integer in 1..10")
    sizes = []
    seen = set()
    for p in parts:
        if not re.fullmatch(r"\d+", p):
            raise ValueError(f"Invalid size in --sizes: {p!r}")
        v = int(p)
        if not 1 <= v <= EXPECTED_LANES:
            raise ValueError(f"Size must be 1..{EXPECTED_LANES}: {v}")
        if v in seen:
            raise ValueError(f"Duplicate size in --sizes: {v}")
        seen.add(v)
        sizes.append(v)
    return tuple(sizes)


def parse_checks(raw: str) -> tuple[str, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--checks must list at least one check")
    unknown = [p for p in parts if p not in ALL_CHECKS]
    if unknown:
        raise ValueError(f"Unknown checks: {unknown}; valid: {list(ALL_CHECKS)}")
    out = []
    for p in parts:
        if p not in out:
            out.append(p)
    return tuple(out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--work-dir", required=True, help="Caller-provided private (0700) absolute directory")
    p.add_argument("--unchanged", default=DEFAULT_UNCHANGED, help="Path to unchanged/live nano_delegate.py")
    p.add_argument("--staged", default=DEFAULT_STAGED, help="Path to staged nano_delegate.py")
    p.add_argument("--profile", choices=LEGACY_PROFILES, default="q8", help="Legacy server profile (q8 or turbo)")
    p.add_argument("--sizes", default="8,9,10", help="Comma-separated simultaneous chat counts (default: 8,9,10)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed for reproducible lane facts")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Per-call generation budget (1..65536)")
    p.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="Per-CLI invocation timeout in seconds")
    p.add_argument("--checks", default=",".join(DEFAULT_CHECKS),
                   help=f"Comma-separated subset of {','.join(ALL_CHECKS)}")
    p.add_argument("--run-id", help="Optional run label (default: timestamp-pid)")
    p.add_argument("--require-lease-env", action="store_true",
                   help="Fail fast (exit 2) if NANO_LEASE_END_MS is unset")
    p.add_argument("--min-lease-sec", type=float,
                   help="Require at least this many seconds remaining in NANO_LEASE_END_MS")
    p.add_argument("--gpuq-verify", action="store_true",
                   help="Run /usr/local/bin/gpuq verify before invoking clients")
    p.add_argument("--emit-batches-only", action="store_true",
                   help="Write reproducible batch JSON files and exit 0 without running clients")
    p.add_argument("--json-report", help="Override output report.json path (must be inside --work-dir)")
    return p


def main(argv: list[str] | None = None) -> int:
    os.umask(0o077)
    args = build_parser().parse_args(argv)
    try:
        work_dir = validate_private_work_dir(args.work_dir)
        sizes = parse_sizes(args.sizes)
        checks = parse_checks(args.checks)
        if not 1 <= args.max_tokens <= 65536:
            raise ValueError("--max-tokens must be in 1..65536")
        if not 1 <= args.timeout <= 7200:
            raise ValueError("--timeout must be in 1..7200")
        if args.min_lease_sec is not None and args.min_lease_sec < 0:
            raise ValueError("--min-lease-sec must be >= 0")
        unchanged_path = Path(args.unchanged)
        staged_path = Path(args.staged)
        if not args.emit_batches_only:
            for label, path in (("unchanged", unchanged_path), ("staged", staged_path)):
                if not path.is_file():
                    raise ValueError(f"{label} client script not found: {path}")
        run_id = args.run_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
            raise ValueError(f"--run-id contains invalid characters: {run_id!r}")
        batches = generate_batches(args.seed, sizes)
    except ValueError as exc:
        print(f"legacy_regression_driver: {exc}", file=sys.stderr)
        return 2

    run_dir = work_dir / "runs" / run_id
    batches_dir = run_dir / "batches"
    logs_dir = run_dir / "logs"
    prev_umask = os.umask(0o077)
    try:
        run_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
        batches_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        logs_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    except FileExistsError:
        print(f"legacy_regression_driver: run dir already exists: {run_dir}", file=sys.stderr)
        return 2
    finally:
        os.umask(prev_umask)

    # Write reproducible batch payloads and fact manifest
    manifest = {
        "seed": args.seed,
        "sizes": list(sizes),
        "facts": {
            str(size): [dataclasses.asdict(f) for f in facts]
            for size, facts in batches.items()
        },
    }
    (batches_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for size, facts in batches.items():
        for turn in (1, 2):
            bp = batches_dir / f"size-{size}-turn{turn}.json"
            bp.write_text(json.dumps(batch_payload(facts, turn), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.emit_batches_only:
        print(json.dumps({"mode": "emit-batches-only", "run_dir": str(run_dir), "batches_dir": str(batches_dir)}))
        return 0

    report_path = Path(args.json_report).resolve() if args.json_report else (run_dir / "report.json")
    if not is_within(report_path, work_dir) or report_path == work_dir or report_path.is_dir():
        print(f"legacy_regression_driver: --json-report must stay inside --work-dir ({work_dir})", file=sys.stderr)
        return 2

    caller_lease = read_lease_env()
    gate_ok, gate_msg = check_lease_gate(caller_lease, args.require_lease_env, args.min_lease_sec)
    if not gate_ok:
        print(f"legacy_regression_driver: lease gate refused start: {gate_msg}", file=sys.stderr)
        return 2

    gpuq_verify_info: dict[str, Any] | None = None
    if args.gpuq_verify:
        vp = subprocess.run(["/usr/local/bin/gpuq", "verify"], capture_output=True, text=True, timeout=30, check=False)
        gpuq_verify_info = {"rc": vp.returncode, "stdout": vp.stdout[:500], "stderr": vp.stderr[:500]}
        if vp.returncode != 0:
            print(f"legacy_regression_driver: gpuq verify failed (rc={vp.returncode}): {vp.stderr.strip()}", file=sys.stderr)
            return 2

    clients = {"unchanged": unchanged_path, "staged": staged_path}
    client_dirs = {
        label: ensure_client_dirs(run_dir / "clients" / label)
        for label in clients
    }

    report: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version,
        "profile": args.profile,
        "seed": args.seed,
        "sizes": list(sizes),
        "max_tokens": args.max_tokens,
        "timeout": args.timeout,
        "checks": list(checks),
        "work_dir": str(work_dir),
        "run_dir": str(run_dir),
        "report_path": str(report_path),
        "clients": {
            label: {"path": str(path), "sha256": sha256_file(path)}
            for label, path in clients.items()
        },
        "caller_lease_env": caller_lease,
        "gpuq_verify": gpuq_verify_info,
        "results": {},
        "verdict": "FAIL",
    }

    saved_sessions: dict[str, dict[int, dict[str, Any]]] = {"unchanged": {}, "staged": {}}

    def mid_run_lease_gate() -> tuple[bool, str]:
        if args.min_lease_sec is None:
            return True, "ok"
        return check_lease_gate(read_lease_env(), args.require_lease_env, args.min_lease_sec)

    try:
        if "status" in checks:
            report["results"]["status"] = run_status_checks(
                clients, client_dirs, logs_dir, args.profile, args.timeout,
            )
        if "batches" in checks:
            batch_res, saved_sessions = run_batch_checks(
                clients, client_dirs, logs_dir, batches_dir, batches,
                args.profile, args.max_tokens, args.timeout, run_id, mid_run_lease_gate,
            )
            report["results"]["batches"] = batch_res
        if "lease" in checks:
            report["results"]["lease"] = run_lease_checks(
                clients, client_dirs, logs_dir, args.profile, args.max_tokens, args.timeout,
                run_id, caller_lease,
            )
        if "slot_isolation" in checks:
            report["results"]["slot_isolation"] = run_slot_isolation_checks(
                clients, client_dirs, logs_dir, args.profile, args.max_tokens, args.timeout,
                saved_sessions, batches, run_id,
            )
        if "failures" in checks:
            report["results"]["failures"] = run_failure_diagnostic_checks(
                clients, client_dirs, logs_dir, args.profile, args.timeout, run_id,
            )
        all_ok = all(report["results"][c]["ok"] for c in checks if c in report["results"])
        report["verdict"] = "PASS" if all_ok else "FAIL"
    finally:
        report_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary = format_summary(report)
        (run_dir / "summary.txt").write_text(summary, encoding="utf-8")
        sys.stdout.write(summary)

    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
