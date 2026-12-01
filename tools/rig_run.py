#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Poka-Yoke single-command wrapper for GPU rig jobs.

Makes common operator mistakes structurally impossible:
  - Enforces a strict pre-expiry timeout (max_sec - 15s headroom) so a job
    cannot overrun its gpuq window.
  - Verifies --hw-profile is passed via VEGAJET_HW_PROFILE, warns if the
    profile file is writable, and fails if the profile is mutated during a run.
  - Captures RAS ECC UE/DE counters before and after (gracefully skipping when
    sysfs RAS counters are absent) and fails if any UE or DE delta > 0.
  - Writes a self-describing run_meta.json into --out-dir and optionally
    appends a structured JSONL record to --status-log.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import stat
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

HEADROOM_DEFAULT_SEC = 15
RAS_BLOCKS = ("umc", "gfx", "hdp", "mmhub", "pcie_bif", "sdma")
KNOWN_FLAGS = {
    "--cmd",
    "--cards",
    "--tp",
    "--max-sec",
    "--headroom-sec",
    "--out-dir",
    "--hw-profile",
    "--status-log",
    "--dry-run",
    "--self-test",
    "--drm-root",
    "-h",
    "--help",
}
VALUE_FLAGS = {
    "--cards",
    "--tp",
    "--max-sec",
    "--headroom-sec",
    "--out-dir",
    "--hw-profile",
    "--status-log",
    "--drm-root",
}


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_git_sha(cwd: Optional[Path] = None) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            if sha:
                return sha
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def parse_cards(cards_csv: Optional[str]) -> List[int]:
    if cards_csv is None or cards_csv.strip() == "":
        return []
    parts = [p.strip() for p in cards_csv.split(",")]
    cards: List[int] = []
    for p in parts:
        if not re.fullmatch(r"[0-9]+", p):
            raise ValueError(f"invalid card index in --cards: {p!r}")
        cards.append(int(p))
    if len(set(cards)) != len(cards):
        raise ValueError(f"duplicate card index in --cards: {cards_csv!r}")
    return cards


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_path_writable(path: Path) -> bool:
    try:
        mode = path.stat().st_mode
        if bool(mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)):
            return True
    except OSError:
        return False
    return os.access(path, os.W_OK)


def read_ras_counters(drm_root: Path) -> Tuple[int, int, bool]:
    """Return (ue_total, de_total, available) from sysfs DRM RAS counters."""
    if not drm_root.is_dir():
        return 0, 0, False

    ue_total = 0
    de_total = 0
    found_any = False
    ue_re = re.compile(r"\bue:\s*([0-9]+)", re.IGNORECASE)
    de_re = re.compile(r"\bde:\s*([0-9]+)", re.IGNORECASE)

    try:
        card_entries = sorted(drm_root.glob("card*"))
    except OSError:
        return 0, 0, False

    for card_dir in card_entries:
        if not re.fullmatch(r"card[0-9]+", card_dir.name):
            continue
        ras_dir = card_dir / "device" / "ras"
        if not ras_dir.is_dir():
            continue

        seen_files = set()
        candidates: List[Path] = [ras_dir / f"{blk}_err_count" for blk in RAS_BLOCKS]
        try:
            for extra in sorted(ras_dir.glob("*_err_count")):
                if extra not in candidates:
                    candidates.append(extra)
        except OSError:
            pass

        for err_file in candidates:
            if err_file in seen_files or not err_file.is_file():
                continue
            seen_files.add(err_file)
            try:
                text = err_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            found_any = True
            for m in ue_re.finditer(text):
                ue_total += int(m.group(1))
            for m in de_re.finditer(text):
                de_total += int(m.group(1))

    return ue_total, de_total, found_any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rig_run.py",
        description="Poka-Yoke wrapper for GPU rig jobs with timeout headroom, hw-profile protection, and RAS ECC checks.",
    )
    parser.add_argument("--cards", default="", help="Comma-separated GPU card indices (e.g. 0 or 0,1,2).")
    parser.add_argument("--tp", type=int, default=1, help="Requested tensor-parallel degree (default: 1).")
    parser.add_argument(
        "--max-sec",
        type=int,
        default=300,
        help="Total allocated window in seconds; job is killed at max_sec - 15s headroom.",
    )
    parser.add_argument(
        "--headroom-sec",
        type=int,
        default=HEADROOM_DEFAULT_SEC,
        help=f"Pre-expiry safety headroom in seconds (default: {HEADROOM_DEFAULT_SEC}).",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to write run_meta.json.")
    parser.add_argument(
        "--hw-profile",
        type=Path,
        default=None,
        help="Path to hardware profile JSON (propagated via VEGAJET_HW_PROFILE; verified unmodified).",
    )
    parser.add_argument("--status-log", type=Path, default=None, help="Optional JSONL file to append run summary.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and emit metadata without running cmd.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit self-test without touching GPUs.")
    parser.add_argument(
        "--drm-root",
        type=Path,
        default=Path("/sys/class/drm"),
        help=argparse.SUPPRESS,
    )
    return parser


def split_cli_and_cmd(argv: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Separate wrapper flags from the target command.

    Supports:
      rig_run.py --cards 0 --cmd python3 -c "print(1)"
      rig_run.py --cmd "echo hi" --cards 0
      rig_run.py --cards 0 -- python3 -c "print(1)"
    """
    tokens = list(argv)
    if "--" in tokens:
        idx = tokens.index("--")
        return tokens[:idx], tokens[idx + 1 :]

    flag_tokens: List[str] = []
    cmd_tokens: List[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == "--cmd":
            i += 1
            if i >= n:
                break
            # If --cmd is followed by a single quoted command string and then another
            # known wrapper flag, parse that single token and continue parsing flags.
            if i + 1 < n and tokens[i + 1] in KNOWN_FLAGS:
                raw = tokens[i]
                if not Path(raw).exists() and any(ch.isspace() for ch in raw):
                    cmd_tokens = shlex.split(raw)
                else:
                    cmd_tokens = [raw]
                i += 1
            else:
                # Consume the rest of argv as the command.
                rest = tokens[i:]
                if len(rest) == 1 and not Path(rest[0]).exists() and any(ch.isspace() for ch in rest[0]):
                    cmd_tokens = shlex.split(rest[0])
                else:
                    cmd_tokens = rest
                break
        elif tok in VALUE_FLAGS:
            flag_tokens.append(tok)
            if i + 1 < n:
                flag_tokens.append(tokens[i + 1])
                i += 2
            else:
                i += 1
        else:
            flag_tokens.append(tok)
            i += 1

    return flag_tokens, cmd_tokens


def check_cmd_does_not_mutate_hw_profile(cmd: Sequence[str], hw_profile: Optional[Path]) -> None:
    """Reject commands that explicitly attempt to calibrate/overwrite a shared hw_profile."""
    if hw_profile is None:
        return
    resolved = str(hw_profile.resolve())
    for tok in cmd:
        if tok == "--calibrate":
            raise ValueError("refusing to run --calibrate while a shared --hw-profile is attached")
        if resolved in tok and any(op in tok for op in (">", "tee")):
            raise ValueError(f"refusing command that appears to overwrite hw_profile: {resolved}")


def run_subprocess_with_timeout(
    cmd: Sequence[str],
    env: Dict[str, str],
    timeout_sec: float,
) -> Tuple[int, bool]:
    """Execute cmd in its own process group and enforce a strict timeout."""
    proc = subprocess.Popen(
        list(cmd),
        env=env,
        start_new_session=True,
    )
    try:
        rc = proc.wait(timeout=timeout_sec)
        return rc, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        return 124, True


def execute_run(argv: Sequence[str]) -> Tuple[int, Dict[str, object]]:
    flag_tokens, cmd_tokens = split_cli_and_cmd(argv)
    parser = build_parser()
    args = parser.parse_args(flag_tokens)

    if args.self_test:
        return run_self_test()

    if not cmd_tokens:
        raise ValueError("missing command: provide --cmd <command...> or -- <command...>")

    if args.tp < 1:
        raise ValueError(f"--tp must be >= 1, got {args.tp}")

    cards = parse_cards(args.cards)
    if cards and args.tp > len(cards):
        raise ValueError(f"requested --tp {args.tp} exceeds number of --cards ({len(cards)})")

    if args.headroom_sec < 0:
        raise ValueError(f"--headroom-sec must be >= 0, got {args.headroom_sec}")
    effective_timeout = args.max_sec - args.headroom_sec
    if effective_timeout <= 0:
        raise ValueError(
            f"--max-sec ({args.max_sec}s) must exceed pre-expiry headroom ({args.headroom_sec}s)"
        )

    hw_profile: Optional[Path] = args.hw_profile
    if hw_profile is None and os.environ.get("VEGAJET_HW_PROFILE"):
        hw_profile = Path(os.environ["VEGAJET_HW_PROFILE"])

    hw_profile_str: Optional[str] = None
    hw_profile_before_sha: Optional[str] = None
    hw_profile_writable_warning = False
    hw_profile_mutated = False

    if hw_profile is not None:
        hw_profile_str = str(hw_profile)
        if not hw_profile.is_file():
            raise ValueError(f"--hw-profile does not exist or is not a file: {hw_profile}")
        check_cmd_does_not_mutate_hw_profile(cmd_tokens, hw_profile)
        if is_path_writable(hw_profile):
            hw_profile_writable_warning = True
            print(
                f"rig_run: WARNING: hw_profile is writable ({hw_profile}); "
                "consider chmod a-w to protect shared hardware profiles.",
                file=sys.stderr,
            )
        hw_profile_before_sha = sha256_file(hw_profile)

    ras_ue_before, ras_de_before, ras_available = read_ras_counters(args.drm_root)

    child_env = os.environ.copy()
    if cards:
        child_env["VEGAJET_CARD_MASK"] = ",".join(str(c) for c in cards)
    child_env["VEGAJET_TP"] = str(args.tp)
    if hw_profile is not None:
        child_env["VEGAJET_HW_PROFILE"] = str(hw_profile.resolve())

    t0 = time.monotonic()
    timed_out = False
    if args.dry_run:
        exit_code = 0
    else:
        exit_code, timed_out = run_subprocess_with_timeout(cmd_tokens, child_env, float(effective_timeout))
    elapsed_sec = round(time.monotonic() - t0, 4)

    ras_ue_after, ras_de_after, ras_available_after = read_ras_counters(args.drm_root)
    ras_available = ras_available or ras_available_after
    ras_ue_delta = max(0, ras_ue_after - ras_ue_before) if ras_available else 0
    ras_de_delta = max(0, ras_de_after - ras_de_before) if ras_available else 0

    if hw_profile is not None and hw_profile_before_sha is not None:
        if not hw_profile.is_file() or sha256_file(hw_profile) != hw_profile_before_sha:
            hw_profile_mutated = True
            print(
                f"rig_run: ERROR: hw_profile was mutated during job execution: {hw_profile}",
                file=sys.stderr,
            )

    final_rc = exit_code
    if hw_profile_mutated and final_rc == 0:
        final_rc = 4
    if (ras_ue_delta > 0 or ras_de_delta > 0) and final_rc == 0:
        print(
            f"rig_run: ERROR: non-zero RAS ECC delta detected (UE={ras_ue_delta}, DE={ras_de_delta})",
            file=sys.stderr,
        )
        final_rc = 3

    meta: Dict[str, object] = {
        "git_sha": get_git_sha(),
        "requested_tp": args.tp,
        "requested_cards": cards,
        "hw_profile": hw_profile_str,
        "command": list(cmd_tokens),
        "exit_code": final_rc,
        "command_exit_code": exit_code,
        "elapsed_sec": elapsed_sec,
        "max_sec": args.max_sec,
        "effective_timeout_sec": effective_timeout,
        "timed_out": timed_out,
        "ras_available": ras_available,
        "ras_ue_delta": ras_ue_delta,
        "ras_de_delta": ras_de_delta,
        "hw_profile_writable_warning": hw_profile_writable_warning,
        "hw_profile_mutated": hw_profile_mutated,
        "timestamp_utc": utc_now_iso(),
        "dry_run": bool(args.dry_run),
    }

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        meta_path = args.out_dir / "run_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.status_log is not None:
        args.status_log.parent.mkdir(parents=True, exist_ok=True)
        with args.status_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(meta, sort_keys=True) + "\n")

    return final_rc, meta


def run_self_test() -> Tuple[int, Dict[str, object]]:
    """Validate timeout, hw-profile protection, RAS delta check, dry-run, and metadata."""
    with tempfile.TemporaryDirectory(prefix="rig_run_selftest_") as td:
        tmp = Path(td)
        out_dir = tmp / "out"
        status_log = tmp / "status.jsonl"
        hw_prof = tmp / "hw_profile.json"
        hw_prof.write_text('{"schema": 1, "gpus": []}\n', encoding="utf-8")
        hw_prof.chmod(0o444)

        mock_drm = tmp / "drm"
        ras_dir = mock_drm / "card0" / "device" / "ras"
        ras_dir.mkdir(parents=True)
        (ras_dir / "umc_err_count").write_text("ue: 0\nde: 0\n", encoding="utf-8")

        # 1. Dry-run + metadata + status log
        rc, meta = execute_run(
            [
                "--cards", "0,1",
                "--tp", "2",
                "--max-sec", "60",
                "--out-dir", str(out_dir),
                "--hw-profile", str(hw_prof),
                "--status-log", str(status_log),
                "--drm-root", str(mock_drm),
                "--dry-run",
                "--cmd", sys.executable, "-c", "print('ok')",
            ]
        )
        assert rc == 0, f"dry-run failed: {rc}"
        assert (out_dir / "run_meta.json").is_file()
        assert status_log.is_file()
        assert meta["dry_run"] is True
        assert meta["effective_timeout_sec"] == 45

        # 2. Pre-expiry headroom rejection
        try:
            execute_run(["--max-sec", "15", "--cmd", "true"])
            raise AssertionError("expected ValueError for max_sec <= headroom")
        except ValueError:
            pass

        # 3. Live command + RAS ECC delta detection
        bump_script = (
            f"from pathlib import Path; "
            f"Path({str(ras_dir / 'umc_err_count')!r}).write_text('ue: 1\\nde: 0\\n')"
        )
        rc_ras, meta_ras = execute_run(
            [
                "--cards", "0",
                "--tp", "1",
                "--max-sec", "30",
                "--drm-root", str(mock_drm),
                "--cmd", sys.executable, "-c", bump_script,
            ]
        )
        assert rc_ras != 0 and meta_ras["ras_ue_delta"] == 1

        # 4. Timeout enforcement
        rc_to, meta_to = execute_run(
            [
                "--max-sec", "2",
                "--headroom-sec", "1",
                "--drm-root", str(tmp / "no_drm"),
                "--cmd", sys.executable, "-c", "import time; time.sleep(10)",
            ]
        )
        assert rc_to == 124 and meta_to["timed_out"] is True

    result: Dict[str, object] = {"tool": "rig_run", "status": "SELF_TEST_PASS"}
    print(json.dumps(result))
    return 0, result


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        rc, _ = execute_run(sys.argv[1:] if argv is None else argv)
        return rc
    except ValueError as err:
        print(f"rig_run: ERROR: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
