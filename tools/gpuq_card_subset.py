#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""gpuq_card_subset -- card-subset-aware lease coordinator compatible with gpuq.

Drop-in upgrade for gpuq that replaces the single scalar `holder` with a
`holders` list of per-card / card-set leases:

  * `--cards 0` or `--cards 0,2` acquires only those card indices, exports
    `ROCR_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` for the child process,
    and allows concurrent non-overlapping leases (e.g. `--cards 0` alongside
    `--cards 1,2`).
  * Overlapping card requests and default whole-rig `--exclusive` requests
    (when `--cards` is omitted) queue cleanly in FIFO order (with priority
    tie-breaking) until all requested cards are free and drained.
  * VRAM preflight, KFD ownership, and RAS monitoring are scoped to the
    requested card subset.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid


# ------------------------------------------------------------------ paths/config
def state_dir() -> str:
    return os.path.expanduser(os.environ.get("GPUQ_STATE_DIR", "~/.omp/run/gpuq"))


def state_file() -> str:
    return os.path.join(state_dir(), "state.json")


def lock_file() -> str:
    return os.path.join(state_dir(), "state.lock")


def policy_file() -> str:
    return os.path.join(state_dir(), "policy.json")


def lease_file() -> str:
    return os.path.expanduser(
        os.environ.get("GPUQ_LEASE_FILE", "~/.omp/run/leases/gpu.json")
    )


def gpuq_root() -> str:
    return os.path.expanduser(os.environ.get("GPUQ_ROOT", "~/local-ai"))


def sysfs_root() -> str:
    return os.path.expanduser(os.environ.get("GPUQ_SYSFS_ROOT", "/sys"))


def expected_mi50() -> int:
    return int(os.environ.get("GPUQ_EXPECTED_MI50", "3"))


def poll_sec() -> float:
    return max(0.02, float(os.environ.get("GPUQ_POLL_SEC", "1.0")))


def waste_sec() -> float:
    return float(os.environ.get("GPUQ_WASTE_SEC", "60"))


DEFAULT_MAX_SEC = 600
DEFAULT_LOADS = 1
LEDGER_MAX = 500
GRACE_MS = 60_000
HEARTBEAT_SEC = 30.0
MAX_WAIT_DEFAULT = 3600
VRAM_FREE_MB = 512

def policy_cap_default(n_cards: int | None = None) -> int:
    """Per-card cap of the reference rig (docs/RIG_POLICY.md): 1200 W PSU -> 200 W for up to 3 MI50s, 150 W from 4."""
    n = expected_mi50() if n_cards is None else n_cards
    return 200 if n <= 3 else 150


DEFAULT_POLICY = {
    "hard_max_sec": 1800,
    "hard_loads": 4,
    "burst_sec": 180,
    "burst_over_w": None,   # None: policy_cap_default() for the expected card count (resolved in policy())
    "policy_cap_w": None,
    "campaign_max_sec": 21600,
    "campaign_loads": 16,
    "ras_watch": True,
    "ras_poll_sec": 2.0,
    "ras_grace_sec": 60.0,
}
POLICY_ENV = {
    "hard_max_sec": "GPUQ_HARD_MAX_SEC",
    "hard_loads": "GPUQ_HARD_LOADS",
    "burst_sec": "GPUQ_BURST_SEC",
    "burst_over_w": "GPUQ_BURST_OVER_W",
    "policy_cap_w": "GPUQ_POLICY_CAP_W",
    "campaign_max_sec": "GPUQ_CAMPAIGN_MAX_SEC",
    "campaign_loads": "GPUQ_CAMPAIGN_LOADS",
    "ras_watch": "GPUQ_RAS_WATCH",
    "ras_poll_sec": "GPUQ_RAS_POLL_SEC",
    "ras_grace_sec": "GPUQ_RAS_GRACE_SEC",
}


# ------------------------------------------------------------------ small utils
def now_ms() -> int:
    return int(time.time() * 1000)


def pid_start(pid: int) -> str | None:
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    try:
        rest = data.rsplit(b")", 1)[1].split()
        return rest[19].decode()
    except (IndexError, UnicodeDecodeError):
        return None


def _pid_ppid(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    try:
        rest = data.rsplit(b")", 1)[1].split()
        if rest[0] in (b"Z", b"X"):
            return None
        return int(rest[1])
    except (IndexError, ValueError):
        return None


def alive(pid: int | None, start: str | None) -> bool:
    if not pid:
        return False
    cur = pid_start(int(pid))
    if cur is None:
        return False
    if start:
        return cur == start
    return True


def read_json(path: str) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            obj = json.load(fh)
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, separators=(",", ":"))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _iso(ms) -> str:
    if not ms:
        return "?"
    return time.strftime("%H:%M:%SZ", time.gmtime(int(ms) / 1000))


def _sanitize(text, limit: int = 60) -> str:
    flat = " ".join(str(text or "").split())
    for ch in ("`", '"', "'"):
        flat = flat.replace(ch, "")
    return flat[:limit] + ("..." if len(flat) > limit else "")


# ------------------------------------------------------------------ policy
def _coerce(key: str, value, where: str):
    try:
        if key == "ras_watch":
            if isinstance(value, bool):
                return value
            text = str(value).strip().lower()
            if text in ("1", "true", "yes", "on"):
                return True
            if text in ("0", "false", "no", "off"):
                return False
            raise ValueError(text)
        if key in ("ras_poll_sec", "ras_grace_sec"):
            num = float(value)
            if num <= 0:
                raise ValueError(value)
            return num
        num = int(str(value).strip())
        if num < 1:
            raise ValueError(value)
        return num
    except (TypeError, ValueError):
        print(
            f"gpuq: warning: ignoring policy {key}={value!r} from {where} (bad value)",
            file=sys.stderr,
        )
        return None


def policy() -> dict:
    pol = dict(DEFAULT_POLICY)
    pfile = policy_file()
    raw = read_json(pfile)
    if raw:
        for key in list(pol):
            for candidate in (key, key.upper()):
                if candidate in raw:
                    got = _coerce(key, raw[candidate], pfile)
                    if got is not None:
                        pol[key] = got
                    break
    for key, env in POLICY_ENV.items():
        if env in os.environ:
            got = _coerce(key, os.environ[env], env)
            if got is not None:
                pol[key] = got
    for key in ("policy_cap_w", "burst_over_w"):
        if pol[key] is None:
            pol[key] = policy_cap_default()
    return pol


# ------------------------------------------------------------------ sysfs + cards
def sysfs(*parts: str) -> str:
    return os.path.join(sysfs_root(), *parts)


def ras_cards() -> list[str]:
    """Sorted device directory names of MI50 GPUs under $GPUQ_SYSFS_ROOT."""
    out: list[str] = []
    try:
        devs = sorted(os.listdir(sysfs("bus", "pci", "devices")))
    except OSError:
        return out
    for dev in devs:
        base = sysfs("bus", "pci", "devices", dev)
        try:
            with open(f"{base}/vendor", encoding="utf-8") as fh:
                if fh.read().strip() != "0x1002":
                    continue
            with open(f"{base}/device", encoding="utf-8") as fh:
                if fh.read().strip() != "0x66a1":
                    continue
        except OSError:
            continue
        out.append(dev)
    return out


def total_card_count() -> int:
    devs = ras_cards()
    return len(devs) if devs else expected_mi50()


def all_card_indices() -> list[int]:
    return list(range(total_card_count()))


def resolve_card_selection(
    cards_arg: str | None, exclusive_flag: bool
) -> tuple[list[int], bool]:
    """Resolve (--cards, --exclusive) into (sorted card indices, exclusive bool)."""
    total = total_card_count()
    if cards_arg is None:
        return list(range(total)), True

    raw = cards_arg.strip()
    if not raw:
        raise ValueError("--cards requires at least one card index (e.g. 0 or 0,2)")
    if raw.lower() == "all":
        return list(range(total)), bool(exclusive_flag)

    parsed: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok or not tok.isdigit():
            raise ValueError(f"invalid card index {part!r} in --cards {cards_arg!r}")
        idx = int(tok)
        if idx >= total:
            raise ValueError(
                f"card index {idx} out of range (only {total} card(s) configured/detected)"
            )
        if idx not in seen:
            seen.add(idx)
            parsed.append(idx)
    if not parsed:
        raise ValueError("--cards cannot be empty")
    return sorted(parsed), bool(exclusive_flag)


def _selected_devs(cards: list[int] | None) -> list[tuple[int, str]]:
    """Return [(card_index, sysfs_dev_name)] for the requested card indices."""
    devs = ras_cards()
    if cards is None:
        return list(enumerate(devs))
    out: list[tuple[int, str]] = []
    for idx in cards:
        if 0 <= idx < len(devs):
            out.append((idx, devs[idx]))
    return out


RAS_BAD = ("ue", "de", "bad_pages")
RAS_RE = re.compile(r"(ue|ce|de):\s*(\d+)")


def ras_snapshot(cards: list[int] | None = None) -> dict:
    """(dev, block, kind) -> counter, scoped to `cards` when provided."""
    snap: dict = {}
    for _idx, dev in _selected_devs(cards):
        base = sysfs("bus", "pci", "devices", dev)
        ras = f"{base}/ras"
        try:
            names = os.listdir(ras)
        except OSError:
            names = []
        for name in names:
            if not name.endswith("_err_count"):
                continue
            block = name[: -len("_err_count")]
            try:
                with open(f"{ras}/{name}", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            for kind, num in RAS_RE.findall(text):
                snap[(dev, block, kind)] = int(num)
        try:
            with open(f"{ras}/gpu_vram_bad_pages", encoding="utf-8", errors="replace") as fh:
                snap[(dev, "vram", "bad_pages")] = sum(1 for line in fh if line.strip())
        except OSError:
            pass
    return snap


def group_alive(pgid: int) -> bool:
    if not pgid:
        return False
    try:
        entries = os.listdir("/proc")
    except OSError:
        return False
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        try:
            rest = data.rsplit(b")", 1)[1].split()
            if int(rest[2]) != pgid:
                continue
            if rest[0] not in (b"Z", b"X"):
                return True
        except (IndexError, ValueError):
            continue
    return False


class RasWatch(threading.Thread):
    """Per-window RAS watcher scoped to the leased card subset."""

    def __init__(
        self,
        pgid: int,
        interval: float,
        grace: float,
        session: str = "",
        cards: list[int] | None = None,
    ):
        super().__init__(name="gpuq-ras", daemon=True)
        self.pgid = pgid
        self.interval = max(0.2, float(interval))
        self.grace = max(0.0, float(grace))
        self.session = session
        self.cards = list(cards) if cards is not None else None
        self.stop_reason: str | None = None
        self.ce_delta: dict[str, int] = {}
        self.polls = 0
        self._halt = threading.Event()

    def halt(self) -> None:
        self._halt.set()

    def summary(self) -> dict:
        return {
            "stop": self.stop_reason,
            "ce_delta": dict(self.ce_delta),
            "polls": self.polls,
            "intervalSec": self.interval,
            "cards": self.cards,
        }

    def _note(self, msg: str) -> None:
        print(f"gpuq: ras {msg}", file=sys.stderr, flush=True)

    def _stop_job(self, reason: str) -> None:
        self.stop_reason = reason
        self._note(f"STOP {reason} -- SIGINT to pgid {self.pgid}")
        for sig, wait in (
            (signal.SIGINT, self.grace),
            (signal.SIGTERM, 10.0),
            (signal.SIGKILL, 5.0),
        ):
            try:
                os.killpg(self.pgid, sig)
            except OSError:
                break
            deadline = time.time() + wait
            while time.time() < deadline:
                if not group_alive(self.pgid):
                    return
                time.sleep(0.2)
            if not group_alive(self.pgid):
                return

    def run(self) -> None:
        prev = ras_snapshot(self.cards)
        base = dict(prev)
        if not prev:
            self._note(
                f"no RAS counters visible under {sysfs_root()} for cards={self.cards} -- watch is a no-op"
            )
        while not self._halt.wait(self.interval):
            if not group_alive(self.pgid):
                break
            self.polls += 1
            cur = ras_snapshot(self.cards)
            for key, value in cur.items():
                delta = value - prev.get(key, 0)
                if delta <= 0:
                    continue
                label = "/".join(key)
                if key[2] in RAS_BAD:
                    self._stop_job(f"{label} +{delta} (now {value})")
                    self.ce_delta[label] = self.ce_delta.get(label, 0)
                    self._halt.set()
                    return
                self.ce_delta[label] = self.ce_delta.get(label, 0) + delta
                self._note(f"CE {label} +{delta} (now {value})")
            prev = cur
        cur = ras_snapshot(self.cards)
        for key, value in cur.items():
            delta = value - base.get(key, 0)
            if delta > 0 and key[2] in RAS_BAD and self.stop_reason is None:
                self.stop_reason = "/".join(key) + f" +{delta} (final poll)"
                self._note(f"STOP {self.stop_reason} (job had already exited)")


# ------------------------------------------------------------------ state + locks
class StateLock:
    """Exclusive, short-lived lock around read-modify-write of state.json."""

    def __enter__(self):
        sdir = state_dir()
        os.makedirs(sdir, exist_ok=True)
        self.fd = os.open(lock_file(), os.O_RDWR | os.O_CREAT, 0o644)
        deadline = time.time() + 10.0
        while True:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError:
                if time.time() >= deadline:
                    os.close(self.fd)
                    raise TimeoutError("StateLock: could not acquire state.lock within 10s")
                time.sleep(0.05)

    def __exit__(self, *exc):
        try:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
        finally:
            os.close(self.fd)
        return False


def _normalize_holder(h: dict) -> dict:
    """Ensure a holder record carries both v2 card-subset fields and v1 aliases."""
    tok = h.get("id") or h.get("token") or ""
    h["id"] = tok
    h["token"] = tok
    cards = h.get("cards")
    if cards is None:
        cards = all_card_indices()
    h["cards"] = sorted({int(c) for c in cards})
    h["exclusive"] = bool(h.get("exclusive", False))
    started_at = h.get("started_at")
    if started_at is None:
        started_at = h.get("acquiredAt") or now_ms()
    h["started_at"] = int(started_at)
    h["acquiredAt"] = int(h.get("acquiredAt") or started_at)
    max_sec = h.get("max_sec")
    if max_sec is None:
        max_sec = h.get("maxSec") or DEFAULT_MAX_SEC
    h["max_sec"] = int(max_sec)
    h["maxSec"] = int(h.get("maxSec") or max_sec)
    if h.get("expiresAt") is None:
        h["expiresAt"] = h["started_at"] + h["max_sec"] * 1000 + GRACE_MS
    h.setdefault("reason", "")
    h.setdefault("purpose", h.get("reason") or "")
    h.setdefault("declaredLoads", 0)
    h.setdefault("loads", 0)
    h.setdefault("failedLoads", 0)
    h.setdefault("supervised", True)
    return h


def default_state() -> dict:
    return {"version": 2, "holders": [], "queue": [], "ledger": []}


def load_state() -> dict:
    st = read_json(state_file())
    if not st:
        return default_state()
    if "holders" not in st:
        legacy = st.pop("holder", None)
        st["holders"] = [legacy] if isinstance(legacy, dict) else []
    else:
        st.pop("holder", None)
    st["version"] = 2
    st["holders"] = [_normalize_holder(h) for h in st.get("holders", []) if isinstance(h, dict)]
    st.setdefault("queue", [])
    st.setdefault("ledger", [])
    for q in st["queue"]:
        if isinstance(q, dict):
            if "cards" not in q or q["cards"] is None:
                q["cards"] = all_card_indices()
                q.setdefault("exclusive", True)
            else:
                q["cards"] = sorted({int(c) for c in q["cards"]})
                q.setdefault("exclusive", False)
    return st


def save_state(st: dict) -> None:
    st["version"] = 2
    st.pop("holder", None)
    st["ledger"] = st["ledger"][-LEDGER_MAX:]
    write_json(state_file(), st)


# ------------------------------------------------------------------ lease mirror
def mirror_sync(st: dict) -> None:
    """Keep the legacy OMP lease mirror synchronized with active holders."""
    lfile = lease_file()
    supervised_holders = [h for h in st.get("holders", []) if h.get("supervised", True)]
    if supervised_holders:
        primary = supervised_holders[0]
        rec = {
            "resource": "gpu",
            "pid": primary["pid"],
            "startTime": primary.get("pidStart"),
            "sessionId": primary["session"],
            "acquiredAt": primary["acquiredAt"],
            "expiresAt": max(int(h["expiresAt"]) for h in supervised_holders),
            "command": f"gpuq: {primary['purpose']}"[:120],
            "token": primary["token"],
            "purpose": primary["purpose"],
            "maxSec": primary["maxSec"],
            "cards": sorted({c for h in supervised_holders for c in h["cards"]}),
            "holders": [
                {
                    "id": h["id"],
                    "session": h["session"],
                    "cards": h["cards"],
                    "exclusive": h["exclusive"],
                    "pid": h["pid"],
                    "expiresAt": h["expiresAt"],
                }
                for h in supervised_holders
            ],
        }
        write_json(lfile, rec)
        return

    rec = read_json(lfile)
    if rec and rec.get("token"):
        try:
            os.unlink(lfile)
        except OSError:
            pass


def foreign_holder() -> dict | None:
    """A live lease not written by gpuq (an old-style session)."""
    rec = read_json(lease_file())
    if not rec or rec.get("token"):
        return None
    if int(rec.get("expiresAt") or 0) <= now_ms():
        return None
    if not alive(rec.get("pid"), rec.get("startTime")):
        return None
    return {
        "id": "legacy",
        "session": rec.get("sessionId", "?"),
        "pid": rec.get("pid"),
        "pidStart": rec.get("startTime"),
        "purpose": rec.get("command", "legacy lease"),
        "expiresAt": rec.get("expiresAt"),
        "cards": all_card_indices(),
        "exclusive": True,
        "legacy": True,
    }


# ------------------------------------------------------------------ conflicts & reaping
def leases_conflict(a: dict, b: dict) -> bool:
    """True when two leases/requests cannot run concurrently."""
    if a.get("exclusive") or b.get("exclusive"):
        return True
    return bool(set(a.get("cards") or []) & set(b.get("cards") or []))


def _holder_expired(h: dict, now: int) -> bool:
    return int(h.get("expiresAt") or 0) <= now


def reap(st: dict) -> list[str]:
    """Drop dead or expired holders and dead queue entries."""
    notes: list[str] = []
    now = now_ms()
    alive_holders: list[dict] = []
    changed = False

    for h in st.get("holders", []):
        expired = _holder_expired(h, now)
        supervised = h.get("supervised", True)
        if supervised and not alive(h.get("pid"), h.get("pidStart")):
            st["ledger"].append(
                {
                    "token": h["token"],
                    "session": h["session"],
                    "cards": h["cards"],
                    "exclusive": h["exclusive"],
                    "purpose": h["purpose"],
                    "maxSec": h["maxSec"],
                    "declaredLoads": h.get("declaredLoads", 0),
                    "loads": h.get("loads", 0),
                    "startedAt": h["acquiredAt"],
                    "endedAt": now,
                    "durationSec": round((now - h["acquiredAt"]) / 1000, 1),
                    "exit": None,
                    "killed": False,
                    "campaign": h.get("campaign", False),
                    "chain": h.get("chain", False),
                    "flags": ["aborted"],
                }
            )
            notes.append(f"reaped dead holder {h['session']} (cards={h['cards']})")
            changed = True
        elif expired:
            notes.append(f"holder {h['session']} expired (cards={h['cards']})")
            changed = True
        else:
            alive_holders.append(h)

    st["holders"] = alive_holders
    if changed:
        mirror_sync(st)

    keep = []
    for q in st.get("queue", []):
        if alive(q.get("pid"), q.get("pidStart")):
            keep.append(q)
        else:
            notes.append(f"dropped dead queued {q.get('session')}")
    st["queue"] = keep
    return notes


# ------------------------------------------------------------------ preflight & KFD
def _kfd_entries() -> list[str]:
    try:
        return sorted(os.listdir(sysfs("class", "kfd", "kfd", "proc")))
    except OSError:
        return []


def _pid_is_holder_or_descendant(pid: int, holder: dict) -> bool:
    """True if `pid` matches `holder`'s pid/childPid or has it as a /proc ancestor."""
    hpids: set[int] = set()
    if holder.get("pid"):
        hpids.add(int(holder["pid"]))
    if holder.get("childPid"):
        hpids.add(int(holder["childPid"]))
    if not hpids:
        return False
    if pid in hpids:
        return True
    cur = pid
    for _ in range(16):
        ppid = _pid_ppid(cur)
        if ppid is None or ppid <= 1:
            return False
        if ppid in hpids:
            return True
        cur = ppid
    return False


def _foreign_kfd_entries(
    active_holders: list[dict] | None = None,
    requested_cards: list[int] | None = None,
) -> list[str]:
    """Return KFD entries not owned by an active holder on disjoint cards.

    If a KFD pid belongs to an active holder running on disjoint cards, it is
    expected and does not block a non-overlapping subset request. Any KFD entry
    with no active holder (e.g. a draining or untracked process) or belonging to
    an overlapping holder is reported as a blocker.
    """
    entries = _kfd_entries()
    if not entries:
        return []
    holders = active_holders or []
    req_set = set(requested_cards) if requested_cards is not None else None
    foreign: list[str] = []
    for entry in entries:
        if not entry.isdigit():
            foreign.append(entry)
            continue
        kpid = int(entry)
        owner = None
        for h in holders:
            if _pid_is_holder_or_descendant(kpid, h):
                owner = h
                break
        if owner is None:
            foreign.append(entry)
            continue
        if req_set is not None and (owner.get("exclusive") or (set(owner.get("cards") or []) & req_set)):
            foreign.append(entry)
    return foreign


def _kfd_procs() -> int:
    try:
        return len(os.listdir(sysfs("class", "kfd", "kfd", "proc")))
    except OSError:
        return -1


def _vram_mib(cards: list[int] | None = None) -> list[int]:
    used: list[int] = []
    for _idx, dev in _selected_devs(cards):
        base = sysfs("bus", "pci", "devices", dev)
        try:
            with open(f"{base}/mem_info_vram_used", encoding="utf-8") as fh:
                used.append(int(fh.read().strip()) // (1024 * 1024))
        except OSError:
            pass
    return used


def caps_now(cards: list[int] | None = None) -> list[int]:
    """Power caps in watts for the requested cards; empty when preflight=off."""
    if os.environ.get("GPUQ_PREFLIGHT", "on") == "off":
        return []
    caps: list[int] = []
    for _idx, dev in _selected_devs(cards):
        base = sysfs("bus", "pci", "devices", dev)
        try:
            for entry in sorted(os.listdir(f"{base}/hwmon")):
                cap = f"{base}/hwmon/{entry}/power1_cap"
                if os.path.exists(cap):
                    with open(cap, encoding="utf-8") as fh:
                        caps.append(int(fh.read().strip()) // 1_000_000)
        except OSError:
            pass
    return caps


def hardware_problems(
    cards: list[int] | None = None,
    active_holders: list[dict] | None = None,
) -> list[str]:
    problems: list[str] = []
    all_devs = ras_cards()
    exp = expected_mi50()
    if len(all_devs) != exp:
        problems.append(f"expected {exp} MI50s, found {len(all_devs)}")

    target_cards = cards if cards is not None else list(range(len(all_devs)))
    for idx in target_cards:
        if idx < 0 or idx >= len(all_devs):
            problems.append(f"card {idx} missing from sysfs (found {len(all_devs)})")
            continue
        dev = all_devs[idx]
        base = sysfs("bus", "pci", "devices", dev)
        try:
            with open(f"{base}/mem_info_vram_used", encoding="utf-8") as fh:
                used = int(fh.read().strip())
            if used >= VRAM_FREE_MB * 1024 * 1024:
                problems.append(
                    f"card {idx} ({dev}) VRAM busy ({used // (1024 * 1024)} MiB)"
                )
        except OSError:
            pass

    fkfd = _foreign_kfd_entries(active_holders=active_holders, requested_cards=cards)
    if fkfd:
        problems.append(f"{len(fkfd)} process(es) still attached to KFD")
    return problems


def _device_busy(
    cards: int = 2,
    threshold_mb: int = VRAM_FREE_MB,
    card_indices: list[int] | None = None,
    active_holders: list[dict] | None = None,
) -> str:
    """Describe why the requested cards are not reusable yet; '' means free."""
    if os.environ.get("GPUQ_PREFLIGHT", "on") == "off":
        return ""
    parts: list[str] = []
    if card_indices is not None:
        all_devs = ras_cards()
        for idx in card_indices:
            if idx < 0 or idx >= len(all_devs):
                parts.append(f"card {idx} missing from sysfs")
                continue
            base = sysfs("bus", "pci", "devices", all_devs[idx])
            try:
                with open(f"{base}/mem_info_vram_used", encoding="utf-8") as fh:
                    mib = int(fh.read().strip()) // (1024 * 1024)
                if mib >= threshold_mb:
                    parts.append(f"card {idx} VRAM busy ({mib} MiB)")
            except OSError:
                pass
        fkfd = _foreign_kfd_entries(
            active_holders=active_holders, requested_cards=card_indices
        )
        if fkfd:
            parts.append(f"{len(fkfd)} process(es) still attached to KFD")
    else:
        used = _vram_mib()
        free = sum(1 for v in used if v < threshold_mb)
        if free < cards:
            parts.append(
                f"{free}/{cards} card(s) free (VRAM {('/'.join(str(v) for v in used)) or '?'} MiB)"
            )
        kfd = _kfd_procs()
        if kfd > 0:
            parts.append(f"{kfd} process(es) still attached to KFD")
    return "; ".join(parts)


def _port_listening(port: int) -> bool:
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(path, encoding="utf-8") as fh:
                rows = fh.read().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()
            if len(fields) < 4 or fields[3] != "0A":
                continue
            try:
                if int(fields[1].split(":")[1], 16) == port:
                    return True
            except (IndexError, ValueError):
                continue
    return False


def _legacy_stale(kfd: int, vram: list[int], threshold_mb: int = VRAM_FREE_MB) -> bool:
    if kfd != 0 or not vram:
        return False
    return all(v < threshold_mb for v in vram)


def _caps_inherited(caps: list[int]) -> bool:
    return bool(caps) and any(c != policy()["policy_cap_w"] for c in caps)


def preflight(
    cards: list[int] | None = None,
    active_holders: list[dict] | None = None,
) -> list[str]:
    problems: list[str] = []
    root = gpuq_root()
    for flag in ("TRIPPED", "NO-GPU-STOP"):
        path = os.path.join(root, "run", flag)
        if os.path.exists(path):
            problems.append(f"{path} present")
    legacy = os.path.join(root, "run", "gpu.lock")
    if os.path.exists(legacy):
        try:
            fd = os.open(legacy, os.O_RDWR)
        except OSError:
            fd = None
        if fd is not None:
            # When active gpuq holders exist, they hold LOCK_SH on run/gpu.lock.
            # Probing LOCK_SH|LOCK_NB detects legacy launchers holding LOCK_EX
            # without conflicting with concurrent gpuq subset windows.
            mode = (
                fcntl.LOCK_SH
                if any(h.get("supervised", True) for h in (active_holders or []))
                else fcntl.LOCK_EX
            )
            try:
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError as exc:
                if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
                    problems.append("a legacy launcher still holds run/gpu.lock")
            finally:
                os.close(fd)
    if os.environ.get("GPUQ_PREFLIGHT", "on") != "off":
        problems += hardware_problems(cards=cards, active_holders=active_holders)
    return problems


# ------------------------------------------------------------------ acquire
def session_id(explicit: str | None) -> str:
    return (
        explicit
        or os.environ.get("GPUQ_SESSION")
        or os.environ.get("OMP_SESSION_ID")
        or f"pid{os.getppid()}"
    )


def queue_position(st: dict, token: str) -> int | None:
    for i, q in enumerate(st["queue"]):
        if q["token"] == token:
            return i + 1
    return None


def _conflicting_holders(st: dict, req: dict) -> list[dict]:
    conflicts = [h for h in st.get("holders", []) if leases_conflict(h, req)]
    foreign = foreign_holder()
    if foreign and leases_conflict(foreign, req):
        conflicts.append(foreign)
    return conflicts


def _ahead_conflicts(st: dict, req: dict, token: str) -> list[dict]:
    """Queued items strictly ahead of `req` that conflict with `req`."""
    ahead: list[dict] = []
    for q in st.get("queue", []):
        if q["token"] == token:
            break
        if leases_conflict(q, req):
            ahead.append(q)
    return ahead


def _grant(st: dict, req: dict) -> dict:
    cards = sorted({int(c) for c in req["cards"]})
    caps = caps_now(cards)
    t_now = now_ms()
    holder = {
        "id": req["token"],
        "token": req["token"],
        "session": req["session"],
        "cards": cards,
        "exclusive": bool(req.get("exclusive", False)),
        "pid": req["pid"],
        "pidStart": req["pidStart"],
        "started_at": t_now,
        "acquiredAt": t_now,
        "expiresAt": t_now + req["maxSec"] * 1000 + GRACE_MS,
        "max_sec": req["maxSec"],
        "maxSec": req["maxSec"],
        "reason": req.get("reason", ""),
        "purpose": req["purpose"],
        "declaredLoads": req["declaredLoads"],
        "loads": 0,
        "failedLoads": 0,
        "priority": req["priority"],
        "supervised": req.get("supervised", True),
        "capsAtGrant": caps,
        "capsInherited": _caps_inherited(caps),
        "override": req.get("override", False),
        "campaign": req.get("campaign", False),
        "chain": req.get("chain", False),
    }
    st["holders"].append(holder)
    mirror_sync(st)
    return holder


def acquire(
    session: str,
    purpose: str,
    max_sec: int,
    loads: int,
    priority: int,
    wait_sec: float,
    override: bool,
    reason: str,
    cards: list[int] | None = None,
    exclusive: bool | None = None,
    supervised: bool = True,
    campaign: bool = False,
    chain: bool = False,
    log=sys.stderr,
) -> dict:
    """Grant immediately or park in the FIFO queue until requested cards are free."""
    if cards is None:
        resolved_cards = all_card_indices()
        resolved_exclusive = True if exclusive is None else bool(exclusive)
    else:
        resolved_cards = sorted({int(c) for c in cards})
        resolved_exclusive = False if exclusive is None else bool(exclusive)

    token = uuid.uuid4().hex[:16]
    supervised = bool(supervised)
    req = {
        "id": token,
        "token": token,
        "session": session,
        "cards": resolved_cards,
        "exclusive": resolved_exclusive,
        "supervised": supervised,
        "pid": os.getpid() if supervised else None,
        "pidStart": None,
        "purpose": purpose[:120],
        "maxSec": max_sec,
        "max_sec": max_sec,
        "declaredLoads": loads,
        "priority": priority,
        "override": override,
        "reason": reason[:200],
        "campaign": bool(campaign),
        "chain": bool(chain),
    }
    req["pidStart"] = (pid_start(req["pid"]) or "0") if supervised else "0"

    deadline = time.time() + wait_sec if wait_sec > 0 else 0.0
    enqueued = False
    last_note = 0.0
    drain_noted = False
    p_cap = policy()["policy_cap_w"]

    while True:
        with StateLock():
            st = load_state()
            for n in reap(st):
                print(f"gpuq: {n}", file=log, flush=True)

            conflicts = _conflicting_holders(st, req)
            ahead = _ahead_conflicts(st, req, token)
            grantable = (not conflicts) and (not ahead)
            draining = False

            if grantable:
                drain = _device_busy(
                    cards=len(resolved_cards),
                    card_indices=resolved_cards,
                    active_holders=st["holders"],
                )
                if drain and wait_sec > 0 and not override:
                    draining = True
                    if not enqueued:
                        req["enqueuedAt"] = now_ms()
                        st["queue"].append(req)
                        st["queue"].sort(key=lambda q: (-q["priority"], q["enqueuedAt"]))
                        enqueued = True
                    save_state(st)
                    if not drain_noted:
                        print(
                            f"gpuq: queued (draining previous holder on cards={resolved_cards}: {drain}); parking",
                            file=log,
                            flush=True,
                        )
                        drain_noted = True
                else:
                    problems = preflight(
                        cards=resolved_cards, active_holders=st["holders"]
                    )
                    if not problems or override:
                        if problems:
                            print(
                                "gpuq: OVERRIDE accepted despite: " + "; ".join(problems),
                                file=log,
                                flush=True,
                            )
                        st["queue"] = [q for q in st["queue"] if q["token"] != token]
                        granted = _grant(st, req)
                        save_state(st)
                        if granted.get("capsInherited"):
                            print(
                                f"gpuq: warning: cards {resolved_cards} were already at "
                                f"{granted['capsAtGrant']} W at grant (policy {p_cap} W). "
                                "That is inherited state, not something this window changed.",
                                file=log,
                                flush=True,
                            )
                        waited = (
                            round(wait_sec - max(0.0, deadline - time.time()), 1)
                            if wait_sec > 0
                            else 0.0
                        )
                        return {
                            "ok": True,
                            "id": token,
                            "token": token,
                            "session": session,
                            "cards": resolved_cards,
                            "exclusive": resolved_exclusive,
                            "purpose": purpose,
                            "maxSec": max_sec,
                            "declaredLoads": loads,
                            "waitedSec": waited,
                        }
                    st["queue"] = [q for q in st["queue"] if q["token"] != token]
                    save_state(st)
                    return {"ok": False, "reason": "preflight", "problems": problems}

            if not draining:
                report = conflicts[0] if conflicts else (ahead[0] if ahead else None)
                if wait_sec <= 0:
                    save_state(st)
                    return {
                        "ok": False,
                        "reason": "busy",
                        "holder": report,
                        "position": (queue_position(st, token) or 0) + 1,
                    }

                if not enqueued:
                    req["enqueuedAt"] = now_ms()
                    st["queue"].append(req)
                    st["queue"].sort(key=lambda q: (-q["priority"], q["enqueuedAt"]))
                    enqueued = True
                    save_state(st)
                    pos = queue_position(st, token)
                    cards_desc = ",".join(str(c) for c in resolved_cards)
                    print(
                        f"gpuq: queued #{pos} cards=[{cards_desc}]"
                        + (" exclusive" if resolved_exclusive else "")
                        + f" for {purpose!r}; "
                        + (
                            f"holder {report['session']} (cards={report.get('cards')}) until {_iso(report.get('expiresAt'))}"
                            if conflicts
                            else f"ahead of you: {report['session'] if report else 'nobody'}"
                        )
                        + ". Parking -- no need to poll.",
                        file=log,
                        flush=True,
                    )
                else:
                    save_state(st)

        if deadline and time.time() >= deadline:
            with StateLock():
                st = load_state()
                pos = queue_position(st, token)
                st["queue"] = [q for q in st["queue"] if q["token"] != token]
                save_state(st)
            return {"ok": False, "reason": "wait-timeout", "position": pos}

        now = time.time()
        if now - last_note >= HEARTBEAT_SEC:
            last_note = now
            with StateLock():
                st = load_state()
                reap(st)
                save_state(st)
                pos = queue_position(st, token)
                ch = _conflicting_holders(st, req)
            h = ch[0] if ch else None
            left = max(0, (int(h["expiresAt"]) - now_ms()) // 1000) if h else 0
            print(
                f"gpuq: still parked at #{pos or '-'}"
                + (
                    f"; holder {h['session']} cards={h.get('cards')} ({left}s left)"
                    if h
                    else "; requested cards free, next in line"
                ),
                file=log,
                flush=True,
            )
        time.sleep(poll_sec())


# ------------------------------------------------------------------ run & chain
def _load_steps(path: str) -> list[str]:
    steps: list[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            steps.append(line)
    return steps


CHAIN_RUNNER = r'''
import json, subprocess, sys, time
steps_path, out_path = sys.argv[1], sys.argv[2]
with open(steps_path, encoding="utf-8") as fh:
    steps = json.load(fh)
rc_all = 0
with open(out_path, "w", encoding="utf-8", buffering=1) as out:
    for i, cmd in enumerate(steps):
        t0 = time.time()
        try:
            rc = subprocess.call(cmd, shell=True)
        except OSError as exc:
            print("gpuq-chain: step %d could not start: %s" % (i + 1, exc), file=sys.stderr)
            rc = 127
        out.write(json.dumps({"i": i, "cmd": cmd, "rc": int(rc),
                              "sec": round(time.time() - t0, 3)}) + "\n")
        out.flush()
        if rc != 0:
            rc_all = 126 if rc < 0 else rc
            break
sys.exit(rc_all)
'''


def _run_limits(a) -> tuple[list[str], dict]:
    pol = policy()
    campaign = bool(getattr(a, "campaign", False))
    max_cap = pol["campaign_max_sec"] if campaign else pol["hard_max_sec"]
    load_cap = pol["campaign_loads"] if campaign else pol["hard_loads"]
    label = "campaign " if campaign else ""
    problems: list[str] = []
    if a.max_sec > max_cap and not a.override:
        problems.append(f"--max-sec {a.max_sec} exceeds the {max_cap}s {label}hard cap")
    if a.loads > load_cap and not a.override:
        problems.append(f"--loads {a.loads} exceeds the {load_cap} {label}load cap")
    return problems, pol


def _take_legacy_lock():
    """Hold a shared flock on run/gpu.lock so legacy exclusive launchers stay out."""
    path = os.path.join(gpuq_root(), "run", "gpu.lock")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as exc:
        print(f"gpuq: warning: cannot open {path}: {exc}", file=sys.stderr)
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return fd
    except OSError:
        print(
            "gpuq: warning: run/gpu.lock is exclusively held by a legacy launcher; it may collide",
            file=sys.stderr,
        )
        os.close(fd)
        return None


def _kill_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), sig)
    except OSError:
        try:
            proc.send_signal(sig)
        except OSError:
            pass


def _over_requested(a, duration: float, loads: int, steps) -> bool:
    if a.max_sec < 300 or duration >= 0.1 * a.max_sec:
        return False
    if steps and all(s.get("rc") == 0 for s in steps):
        return a.loads > 0 and loads < a.loads
    return loads < a.loads


def _find_holder(st: dict, token: str) -> dict | None:
    for h in st.get("holders", []):
        if h.get("token") == token or h.get("id") == token:
            return h
    return None


def _window_owns_device(h: dict, cards: list[int] | None = None) -> bool:
    if not h:
        return False
    entries = _kfd_entries()
    if not entries:
        return False
    for entry in entries:
        if entry.isdigit() and _pid_is_holder_or_descendant(int(entry), h):
            return True
    return alive(h.get("pid"), h.get("pidStart"))


def _finish(
    token: str,
    session: str,
    a,
    started: float,
    rc: int | None,
    killed: bool,
    aborted: bool = False,
    steps=None,
    ras=None,
    campaign=None,
    chain=None,
) -> dict:
    duration = round(time.time() - started, 1)
    with StateLock():
        st = load_state()
        h = _find_holder(st, token)
        cards = (h or {}).get("cards") or all_card_indices()
        exclusive = (h or {}).get("exclusive", True)
        loads = h.get("loads", 0) if h else 0
        flags = []
        if aborted:
            flags.append("aborted")
        if killed:
            flags.append("overrun")
        if (ras or {}).get("stop"):
            flags.append("ras-stop")
        if loads == 0 and duration > waste_sec() and not (
            steps and any(s.get("rc") == 0 for s in steps)
        ):
            flags.append("wasted-window")
        if _over_requested(a, duration, loads, steps):
            flags.append("over-requested")
        if loads > a.loads:
            flags.append("over-loads")
        caps_start = (h or {}).get("capsAtGrant") or []
        caps_end = caps_now(cards)
        if caps_start and caps_end and caps_start != caps_end:
            flags.append("caps-changed")
        if os.environ.get("GPUQ_PREFLIGHT", "on") != "off":
            other_holders = [x for x in st["holders"] if x["token"] != token]
            fkfd = _foreign_kfd_entries(
                active_holders=other_holders, requested_cards=cards
            )
            vram_busy = any(v > VRAM_FREE_MB for v in _vram_mib(cards))
            if (fkfd or vram_busy) and not (h and _window_owns_device(h, cards)):
                flags.append("residue")
        entry = {
            "token": token,
            "session": session,
            "cards": cards,
            "exclusive": exclusive,
            "purpose": a.purpose,
            "maxSec": a.max_sec,
            "declaredLoads": a.loads,
            "loads": loads,
            "failedLoads": (h or {}).get("failedLoads", 0),
            "startedAt": int(started * 1000),
            "endedAt": now_ms(),
            "durationSec": duration,
            "exit": rc,
            "killed": killed,
            "capsAtGrant": caps_start,
            "capsAtEnd": caps_end,
            "capsInherited": (h or {}).get("capsInherited", False),
            "campaign": bool(
                campaign if campaign is not None else (h or {}).get("campaign", False)
            ),
            "chain": bool(chain if chain is not None else (h or {}).get("chain", False)),
            "steps": list(steps) if steps else [],
            "ceDelta": dict((ras or {}).get("ce_delta") or {}),
            "rasStop": (ras or {}).get("stop"),
            "flags": flags,
        }
        st["ledger"].append(entry)
        if h:
            st["holders"] = [x for x in st["holders"] if x["token"] != token]
            mirror_sync(st)
        save_state(st)
    return entry


def cmd_run(a) -> int:
    session = session_id(a.session)
    campaign = bool(getattr(a, "campaign", False))
    steps_file = getattr(a, "file", None)

    try:
        cards, exclusive = resolve_card_selection(
            getattr(a, "cards", None), bool(getattr(a, "exclusive", False))
        )
    except ValueError as exc:
        print(f"gpuq: {exc}", file=sys.stderr)
        return 2

    if campaign and not (a.reason or "").strip():
        print(
            'gpuq: --campaign requires --reason "..." (a multi-hour window must '
            "say why in the ledger)",
            file=sys.stderr,
        )
        return 2
    if steps_file and a.command:
        print("gpuq: give either a command or --file, not both", file=sys.stderr)
        return 2

    steps: list[str] = []
    if steps_file:
        try:
            steps = _load_steps(steps_file)
        except OSError as exc:
            print(f"gpuq: cannot read --file {steps_file}: {exc}", file=sys.stderr)
            return 2
        if not steps:
            print(f"gpuq: --file {steps_file} has no commands", file=sys.stderr)
            return 2

    problems, pol = _run_limits(a)
    if problems:
        for p in problems:
            print(
                f"gpuq: {p} (pass --override --reason ... if the user asked for it)",
                file=sys.stderr,
            )
        return 2
    if campaign and a.override:
        print(
            "gpuq: warning: --campaign --override accepts a multi-hour window with "
            "preflight bypassed; the ledger records both",
            file=sys.stderr,
        )

    res = acquire(
        session=session,
        purpose=a.purpose,
        max_sec=a.max_sec,
        loads=a.loads,
        priority=a.priority,
        wait_sec=a.wait,
        override=a.override,
        reason=a.reason or "",
        cards=cards,
        exclusive=exclusive,
        campaign=campaign,
        chain=bool(steps),
    )
    if not res["ok"]:
        if res["reason"] == "busy":
            h = res.get("holder")
            if h:
                print(
                    f"gpuq: BUSY -- {h['session']} holds cards={h.get('cards')} "
                    f"for {h['purpose']!r} until {_iso(h.get('expiresAt'))}. "
                    f"Queued behind it: {res['position'] - 1}. "
                    "Re-run with --wait to park instead of retrying.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"gpuq: BUSY -- {res.get('detail') or 'requested cards draining'}.",
                    file=sys.stderr,
                )
            return 3
        if res["reason"] == "preflight":
            print("gpuq: preflight refused the window:", file=sys.stderr)
            for p in res["problems"]:
                print(f"  - {p}", file=sys.stderr)
            return 4
        print(
            f"gpuq: gave up waiting (still #{res.get('position') or '-'} in the queue).",
            file=sys.stderr,
        )
        return 5

    token = res["token"]
    cards_csv = ",".join(str(c) for c in res["cards"])
    env = os.environ.copy()
    env["GPUQ_TOKEN"] = token
    env["GPUQ_SESSION"] = session
    env["GPUQ_PURPOSE"] = a.purpose
    env["GPUQ_MAX_SEC"] = str(a.max_sec)
    env["GPUQ_CARDS"] = cards_csv
    env["GPUQ_EXCLUSIVE"] = "1" if res["exclusive"] else "0"
    env["ROCR_VISIBLE_DEVICES"] = cards_csv
    env["HIP_VISIBLE_DEVICES"] = cards_csv
    # VegaJet runs on its own KFD runtime and ignores ROCR/HIP_VISIBLE_DEVICES; its selector is VJ_GPU_DEVICES.
    # Export it for SUBSET leases only (never override a caller's value): on a whole-rig window an explicit 0,1,2
    # would stop `vegajet bench --tp N` from pinning itself to the first N cards.
    if not res["exclusive"] and not env.get("VJ_GPU_DEVICES"):
        env["VJ_GPU_DEVICES"] = cards_csv
    if campaign:
        env["GPUQ_CAMPAIGN"] = "1"

    print(
        f"gpuq: WINDOW GRANTED token={token} session={session} "
        f"cards=[{cards_csv}]"
        + (" exclusive" if res["exclusive"] else " subset")
        + f" cap={a.max_sec}s loads<={a.loads}"
        + (" campaign" if campaign else "")
        + (f" chain={len(steps)}" if steps else "")
        + (f" waited={res['waitedSec']}s" if res.get("waitedSec") else ""),
        file=sys.stderr,
        flush=True,
    )

    started = time.time()
    killed = False
    rc: int | None = None
    raw_steps: list[dict] = []
    tmpdir: str | None = None
    results_path: str | None = None

    if steps:
        sdir = state_dir()
        os.makedirs(sdir, exist_ok=True)
        tmpdir = tempfile.mkdtemp(prefix="gpuq-chain-", dir=sdir)
        steps_path = os.path.join(tmpdir, "steps.json")
        results_path = os.path.join(tmpdir, "results.jsonl")
        with open(steps_path, "w", encoding="utf-8") as fh:
            json.dump(steps, fh)
        cmd = [sys.executable, "-c", CHAIN_RUNNER, steps_path, results_path]
    else:
        cmd = a.command

    legacy_fd = _take_legacy_lock()
    try:
        proc = subprocess.Popen(cmd, env=env, start_new_session=True, close_fds=True)
    except OSError as exc:
        if legacy_fd is not None:
            try:
                os.close(legacy_fd)
            except OSError:
                pass
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
        print(f"gpuq: cannot start the window command: {exc}", file=sys.stderr)
        _finish(
            token,
            session,
            a,
            started,
            127,
            False,
            aborted=True,
            steps=None,
            ras=None,
            campaign=campaign,
            chain=bool(steps),
        )
        return 2

    with StateLock():
        st = load_state()
        h = _find_holder(st, token)
        if h is not None:
            h["childPid"] = proc.pid
            save_state(st)

    watcher: RasWatch | None = None
    if pol["ras_watch"]:
        watcher = RasWatch(
            proc.pid,
            pol["ras_poll_sec"],
            pol["ras_grace_sec"],
            session=session,
            cards=res["cards"],
        )
        watcher.start()
    else:
        print(
            "gpuq: warning: RAS watch disabled by policy (GPUQ_RAS_WATCH/policy.json)",
            file=sys.stderr,
        )

    def _ras_summary() -> dict | None:
        if not watcher:
            return None
        watcher.halt()
        watcher.join(timeout=5)
        return watcher.summary()

    try:
        deadline = started + a.max_sec
        while True:
            remaining = deadline - time.time()
            if remaining <= 0 and proc.poll() is None:
                killed = True
                _kill_group(proc, signal.SIGTERM)
                try:
                    rc = proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    _kill_group(proc, signal.SIGKILL)
                    rc = proc.wait()
                break
            try:
                rc = proc.wait(timeout=max(0.05, min(remaining, 0.5)))
                break
            except subprocess.TimeoutExpired:
                continue
    except KeyboardInterrupt:
        killed = True
        _kill_group(proc, signal.SIGTERM)
        try:
            rc = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _kill_group(proc, signal.SIGKILL)
            rc = proc.wait()
        ras = _ras_summary()
        _finish(
            token,
            session,
            a,
            started,
            rc,
            killed,
            aborted=True,
            steps=None,
            ras=ras,
            campaign=campaign,
            chain=bool(steps),
        )
        raise
    finally:
        if rc is None:
            rc = proc.poll()
        if legacy_fd is not None:
            try:
                os.close(legacy_fd)
            except OSError:
                pass

    ras = _ras_summary()

    if results_path:
        try:
            with open(results_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        raw_steps.append(json.loads(line))
        except (OSError, ValueError):
            pass
    if tmpdir:
        shutil.rmtree(tmpdir, ignore_errors=True)

    entry = _finish(
        token,
        session,
        a,
        started,
        rc,
        killed,
        steps=raw_steps or None,
        ras=ras,
        campaign=campaign,
        chain=bool(steps),
    )
    ras_stop = (ras or {}).get("stop")
    if ras_stop:
        verdict = f"STOPPED by RAS: {ras_stop}"
    elif killed:
        verdict = "KILLED at cap"
    else:
        verdict = f"exit {rc}"
    flags = ",".join(entry["flags"]) or "clean"
    extra = ""
    if entry.get("steps"):
        done = len(entry["steps"])
        ok = sum(1 for s in entry["steps"] if s.get("rc") == 0)
        extra = f", chain {ok}/{done} step(s) ok"
    print(
        f"gpuq: released cards=[{cards_csv}] after {entry['durationSec']}s ({verdict}), "
        f"loads {entry['loads']}/{a.loads}, flags={flags}{extra}",
        file=sys.stderr,
        flush=True,
    )
    print(
        "GPUQ_RESULT "
        + json.dumps(
            {
                "token": token,
                "session": session,
                "cards": res["cards"],
                "exclusive": res["exclusive"],
                "purpose": a.purpose,
                "exit": rc,
                "killed": killed,
                "durationSec": entry["durationSec"],
                "loads": entry["loads"],
                "declaredLoads": a.loads,
                "flags": entry["flags"],
                "campaign": campaign,
                "chain": bool(steps),
                "steps": len(entry.get("steps") or []),
                "rasStop": ras_stop,
                "ceDelta": entry.get("ceDelta") or {},
            },
            separators=(",", ":"),
        )
    )
    if ras_stop:
        return 125
    if killed:
        return 124
    return int(rc or 0)


# ------------------------------------------------------------------ other commands
def cmd_acquire(a) -> int:
    session = session_id(a.session)
    try:
        cards, exclusive = resolve_card_selection(
            getattr(a, "cards", None), bool(getattr(a, "exclusive", False))
        )
    except ValueError as exc:
        print(f"gpuq: {exc}", file=sys.stderr)
        return 2

    res = acquire(
        session=session,
        purpose=a.purpose,
        max_sec=a.max_sec,
        loads=a.loads,
        priority=a.priority,
        wait_sec=a.wait,
        override=a.override,
        reason=a.reason or "",
        cards=cards,
        exclusive=exclusive,
        supervised=False,
    )
    if not res["ok"]:
        if res["reason"] == "busy":
            h = res.get("holder")
            if h:
                print(
                    f"gpuq: BUSY -- {h['session']} holds cards={h.get('cards')} "
                    f"until {_iso(h.get('expiresAt'))}",
                    file=sys.stderr,
                )
            else:
                print(
                    f"gpuq: BUSY -- {res.get('detail') or 'requested cards busy'}",
                    file=sys.stderr,
                )
            return 3
        if res["reason"] == "preflight":
            print(
                "gpuq: preflight refused: " + "; ".join(res["problems"]),
                file=sys.stderr,
            )
            return 4
        print("gpuq: wait timed out", file=sys.stderr)
        return 5

    cards_csv = ",".join(str(c) for c in res["cards"])
    print(f"GPUQ_TOKEN={res['token']}")
    print(f"GPUQ_CARDS={cards_csv}")
    print(f"ROCR_VISIBLE_DEVICES={cards_csv}")
    print(f"HIP_VISIBLE_DEVICES={cards_csv}")
    if not res["exclusive"]:
        print(f"VJ_GPU_DEVICES={cards_csv}")
    print(
        f"gpuq: manual window held by {session} cards=[{cards_csv}]"
        + (" exclusive" if res["exclusive"] else " subset")
        + f" until {_iso(now_ms() + a.max_sec * 1000)} "
        "(unsupervised: expires on its own, release it when done)",
        file=sys.stderr,
    )
    return 0


def cmd_release(a) -> int:
    tok_arg = getattr(a, "token", None) or getattr(a, "id", None)
    sess_arg = getattr(a, "session", None)
    with StateLock():
        st = load_state()
        reap(st)
        holders = st["holders"]
        if not holders:
            legacy = read_json(lease_file())
            if legacy and not legacy.get("token"):
                if sess_arg and sess_arg == legacy.get("sessionId"):
                    try:
                        os.unlink(lease_file())
                    except OSError as exc:
                        save_state(st)
                        print(f"gpuq: could not clear legacy lease: {exc}", file=sys.stderr)
                        return 1
                    save_state(st)
                    print(
                        f"gpuq: cleared legacy lease held by {sess_arg}", file=sys.stderr
                    )
                    return 0
                save_state(st)
                print(
                    "gpuq: NOT released -- legacy lease held by "
                    f"{legacy.get('sessionId')}; only its owner can clear it",
                    file=sys.stderr,
                )
                return 3
            save_state(st)
            print("gpuq: no window held", file=sys.stderr)
            return 0

        matched: list[dict] = []
        remaining: list[dict] = []
        for h in holders:
            mine = (tok_arg and (tok_arg == h["token"] or tok_arg == h["id"])) or (
                not tok_arg and sess_arg and sess_arg == h["session"]
            )
            if mine:
                matched.append(h)
            else:
                remaining.append(h)

        if not matched:
            save_state(st)
            summary = ", ".join(
                f"{h['session']}(cards={h['cards']})" for h in holders
            )
            print(f"gpuq: NOT released -- held by {summary}", file=sys.stderr)
            return 3

        st["holders"] = remaining
        mirror_sync(st)
        now = now_ms()
        for h in matched:
            cards = h["cards"]
            caps_end = caps_now(cards)
            caps_start = h.get("capsAtGrant") or []
            fkfd = _foreign_kfd_entries(
                active_holders=remaining, requested_cards=cards
            )
            vram_busy = any(v > VRAM_FREE_MB for v in _vram_mib(cards))
            flags = ["released-early"]
            if caps_start and caps_end and caps_start != caps_end:
                flags.append("caps-changed")
            if (
                os.environ.get("GPUQ_PREFLIGHT", "on") != "off"
                and (fkfd or vram_busy)
                and not _window_owns_device(h, cards)
            ):
                flags.append("residue")
            st["ledger"].append(
                {
                    "token": h["token"],
                    "session": h["session"],
                    "cards": cards,
                    "exclusive": h["exclusive"],
                    "purpose": h["purpose"],
                    "maxSec": h["maxSec"],
                    "declaredLoads": h.get("declaredLoads", 0),
                    "loads": h.get("loads", 0),
                    "startedAt": h["acquiredAt"],
                    "endedAt": now,
                    "durationSec": round((now - h["acquiredAt"]) / 1000, 1),
                    "exit": None,
                    "killed": False,
                    "capsAtGrant": caps_start,
                    "capsAtEnd": caps_end,
                    "flags": flags,
                }
            )
        save_state(st)
    for h in matched:
        print(f"gpuq: released {h['session']} cards={h['cards']}", file=sys.stderr)
    return 0


def cmd_verify(a) -> int:
    with StateLock():
        st = load_state()
        reap(st)
        save_state(st)
        holders = st["holders"]
    if not holders:
        print("gpuq: no window held -- run this under `gpuq run`", file=sys.stderr)
        return 1
    h = _find_holder({"holders": holders}, a.token or "")
    if not h:
        owners = ", ".join(f"{x['session']}(cards={x['cards']})" for x in holders)
        print(
            f"gpuq: token mismatch -- live window(s): {owners}. Use `gpuq run`.",
            file=sys.stderr,
        )
        return 1
    if int(h["expiresAt"]) <= now_ms():
        print("gpuq: window expired", file=sys.stderr)
        return 1
    return 0


def cmd_token(a) -> int:
    with StateLock():
        st = load_state()
        reap(st)
        save_state(st)
        holders = st["holders"]
    if not holders:
        print("gpuq: no window held", file=sys.stderr)
        return 1
    target = None
    if a.any:
        target = holders[0]
    else:
        who = a.session or session_id(None)
        for h in holders:
            if h["session"] == who:
                target = h
                break
        if not target:
            owners = ", ".join(h["session"] for h in holders)
            print(
                f"gpuq: the live window(s) belong to {owners}; "
                "pass --session <yours> or --any as the operator",
                file=sys.stderr,
            )
            return 3
    if int(target["expiresAt"]) <= now_ms():
        print("gpuq: window expired", file=sys.stderr)
        return 1
    print(target["token"])
    return 0


def cmd_load(a) -> int:
    with StateLock():
        st = load_state()
        reap(st)
        h = _find_holder(st, a.token or "")
        if not h:
            save_state(st)
            print("gpuq: load not counted (no matching window)", file=sys.stderr)
            return 1
        other_holders = [x for x in st["holders"] if x["token"] != h["token"]]
        busy = _device_busy(
            cards=min(a.cards, len(h["cards"])),
            card_indices=h["cards"],
            active_holders=other_holders,
        )
        if busy and not _window_owns_device(h, h["cards"]):
            h["failedLoads"] = h.get("failedLoads", 0) + 1
            save_state(st)
            print(
                f"gpuq: load NOT counted -- cards {h['cards']} busy with a foreign engine: {busy}. "
                "Wait with `gpuq await-free` before starting the next engine.",
                file=sys.stderr,
            )
            return 2
        h["loads"] = h.get("loads", 0) + 1
        save_state(st)
        if busy:
            print(
                f"gpuq: engine load {h['loads']}/{h.get('declaredLoads', 0)} in this window "
                f"(cards={h['cards']} busy with this window's own engine)"
            )
        else:
            print(
                f"gpuq: engine load {h['loads']}/{h.get('declaredLoads', 0)} in this window "
                f"(cards={h['cards']})"
            )
    return 0


def cmd_await_free(a) -> int:
    card_indices = None
    if getattr(a, "card_ids", None):
        try:
            card_indices, _ = resolve_card_selection(a.card_ids, False)
        except ValueError as exc:
            print(f"gpuq: {exc}", file=sys.stderr)
            return 2

    deadline = time.time() + a.timeout if a.timeout > 0 else 0.0
    while True:
        with StateLock():
            st = load_state()
            reap(st)
            save_state(st)
            holders = list(st["holders"])
        busy = _device_busy(
            cards=a.cards,
            threshold_mb=a.vram_below_mb,
            card_indices=card_indices,
            active_holders=holders if card_indices is not None else None,
        )
        if a.port and _port_listening(a.port):
            busy = (busy + "; " if busy else "") + f"port {a.port} still listening"
        if not busy:
            print("gpuq: free")
            return 0
        if deadline and time.time() >= deadline:
            print(f"gpuq: still busy after {a.timeout}s: {busy}", file=sys.stderr)
            return 1
        print(f"gpuq: waiting -- {busy}", file=sys.stderr, flush=True)
        time.sleep(a.interval)


def cmd_check(a) -> int:
    problems: list[str] = []
    pol = policy()
    campaign = bool(getattr(a, "campaign", False))
    max_cap = pol["campaign_max_sec"] if campaign else pol["hard_max_sec"]
    load_cap = pol["campaign_loads"] if campaign else pol["hard_loads"]
    label = "campaign " if campaign else ""
    if a.loads > load_cap:
        problems.append(f"--loads {a.loads} exceeds the {label}hard cap {load_cap}")
    if a.max_sec > max_cap:
        problems.append(f"--max-sec {a.max_sec} exceeds the {label}hard cap {max_cap}s")
    if a.loads < 1:
        problems.append("--loads must be at least 1")
    load_sec = a.load_sec
    if a.cold_load_sec and a.cold_load_sec > load_sec:
        load_sec = a.cold_load_sec
    need = a.loads * load_sec + a.margin
    if need > a.max_sec:
        problems.append(
            f"{a.loads} load(s) at ~{a.load_sec}s each plus ~{a.margin}s of work need "
            f"~{need}s; --max-sec {a.max_sec} would overrun"
        )
    if a.caps > pol["burst_over_w"] and a.max_sec > a.burst_sec:
        problems.append(
            f"{a.max_sec}s at {a.caps} W exceeds the {a.burst_sec}s burst allowance "
            f"above {pol['burst_over_w']} W; use {pol['policy_cap_w']} W "
            "(the standing policy cap) or split the window"
        )
    with StateLock():
        st = load_state()
        reap(st)
        save_state(st)
        holders = list(st["holders"])
    blockers = preflight(active_holders=holders)
    my_sess = session_id(None)
    own = [h for h in holders if h.get("session") == my_sess]
    if problems:
        print("gpuq: plan is NOT legal:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(
        f"gpuq: plan is legal ({a.loads} load(s), {a.max_sec}s, {a.caps} W, "
        f"~{need}s of the {a.max_sec}s budget)"
    )
    if blockers:
        if own:
            h = own[0]
            print(
                "gpuq: you currently hold cards "
                f"{h['cards']}: {h['loads']}/{h.get('declaredLoads', 0)} load(s), "
                f"{_vram_mib(h['cards'])} MiB/card, {_kfd_procs()} KFD process(es). "
                "These are current state, not a refusal of the plan."
            )
        else:
            print(
                "gpuq: cards are currently busy (not a refusal of the plan): "
                + "; ".join(blockers)
            )
    else:
        print("gpuq: cards look free right now")
    return 0


def cmd_cancel(a) -> int:
    with StateLock():
        st = load_state()
        before = len(st["queue"])
        st["queue"] = [
            q
            for q in st["queue"]
            if not (
                (a.token and q["token"] == a.token)
                or (a.session and q["session"] == a.session)
            )
        ]
        removed = before - len(st["queue"])
        save_state(st)
    print(
        f"gpuq: removed {removed} queue entr{'y' if removed == 1 else 'ies'}",
        file=sys.stderr,
    )
    return 0


def _hardware_summary() -> dict:
    cards = 0
    vram: list[int] = []
    caps: list[int] = []
    for dev in ras_cards():
        base = sysfs("bus", "pci", "devices", dev)
        cards += 1
        try:
            with open(f"{base}/mem_info_vram_used", encoding="utf-8") as fh:
                vram.append(int(fh.read().strip()) // (1024 * 1024))
        except OSError:
            pass
        try:
            for entry in sorted(os.listdir(f"{base}/hwmon")):
                cap = f"{base}/hwmon/{entry}/power1_cap"
                if os.path.exists(cap):
                    with open(cap, encoding="utf-8") as fh:
                        caps.append(int(fh.read().strip()) // 1_000_000)
        except OSError:
            pass
    kfd = _kfd_procs()
    return {
        "cards": cards,
        "vram_mib": "/".join(str(v) for v in vram) or "?",
        "caps_w": "/".join(str(c) for c in caps) or "?",
        "kfd_procs": kfd,
    }


def _why_blocked() -> None:
    with StateLock():
        st = load_state()
        reap(st)
        save_state(st)
        holders = list(st["holders"])
        queue = list(st["queue"])
    foreign = foreign_holder() if not holders else None
    print("BLOCKERS:")
    if holders:
        for holder in holders:
            print(
                f"  gpuq-window  session={holder['session']} cards={holder['cards']} "
                f"exclusive={holder['exclusive']} purpose={holder['purpose']!r} "
                f"pid={holder['pid']} alive={alive(holder.get('pid'), holder.get('pidStart'))} "
                f"expires={_iso(holder['expiresAt'])} age={(now_ms()-int(holder['acquiredAt']))//1000}s "
                f"loads={holder.get('loads', 0)}/{holder.get('declaredLoads', 0)} "
                f"kfd={_kfd_procs()} vram={_vram_mib(holder['cards'])}"
            )
    elif foreign:
        print(
            f"  legacy-lease  session={foreign['session']} pid={foreign.get('pid')} "
            f"alive={alive(foreign.get('pid'), foreign.get('pidStart'))} "
            f"expires={_iso(foreign.get('expiresAt'))} "
            f"suspected-stale={_legacy_stale(_kfd_procs(), _vram_mib())} "
            f"kfd={_kfd_procs()} vram={_vram_mib()}"
        )
    else:
        print("  (none) cards are free")
    if queue:
        for q in queue:
            print(
                f"  queued  session={q['session']} cards={q.get('cards')} "
                f"exclusive={q.get('exclusive')} purpose={q['purpose']!r}"
            )
    legacy = read_json(lease_file())
    if legacy and legacy.get("token"):
        print(
            f"  mirror-lease  session={legacy.get('sessionId')} "
            f"token={legacy.get('token')[:8]}..."
        )
    path = os.path.join(gpuq_root(), "run", "gpu.lock")
    if os.path.exists(path):
        try:
            fd = os.open(path, os.O_RDWR)
            try:
                mode = (
                    fcntl.LOCK_SH
                    if any(h.get("supervised", True) for h in holders)
                    else fcntl.LOCK_EX
                )
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
                print("  flock  run/gpu.lock is free of legacy exclusive launchers")
            except OSError:
                print("  flock  run/gpu.lock is HELD by a legacy exclusive launcher")
            finally:
                os.close(fd)
        except OSError as exc:
            print(f"  flock  could not open {path}: {exc}")
    for flag in ("TRIPPED", "NO-GPU-STOP"):
        if os.path.exists(os.path.join(gpuq_root(), "run", flag)):
            print(f"  flag  {flag} present")


def cmd_status(a) -> int:
    if getattr(a, "why_blocked", False):
        _why_blocked()
        return 0
    with StateLock():
        st = load_state()
        reap(st)
        save_state(st)
        holders = list(st["holders"])
        queue = list(st["queue"])
        ledger = list(st["ledger"])
    foreign = foreign_holder() if not holders else None

    if a.json:
        print(
            json.dumps(
                {
                    "version": 2,
                    "holders": holders,
                    "foreign": foreign,
                    "queue": queue,
                    "ledger": ledger[-a.ledger :],
                    "hardware": _hardware_summary(),
                },
                indent=2,
            )
        )
        return 0

    if holders:
        for holder in holders:
            left = max(0, (int(holder["expiresAt"]) - now_ms()) // 1000)
            kind = "supervised" if holder.get("supervised", True) else "manual"
            mode = "exclusive" if holder.get("exclusive") else "subset"
            cards_csv = ",".join(str(c) for c in holder["cards"])
            print(
                f"HELD  {holder['session']}  cards=[{cards_csv}] ({mode})  "
                f"{holder['purpose']!r}  {left}s left  "
                f"loads {holder.get('loads', 0)}/{holder.get('declaredLoads', 0)}  "
                f"({kind}"
                + (", campaign" if holder.get("campaign") else "")
                + (", chain" if holder.get("chain") else "")
                + f")  pid={holder.get('pid')} "
                f"alive={alive(holder.get('pid'), holder.get('pidStart'))}  kfd={_kfd_procs()}"
            )
    elif foreign:
        print(
            f"HELD  {foreign['session']} (legacy lease, not gpuq)  "
            f"command field: '{_sanitize(foreign['purpose'])}'  "
            f"until {_iso(foreign.get('expiresAt'))}"
        )
        stale = _legacy_stale(_kfd_procs(), _vram_mib())
        print(
            "      that command field is unverified and may be captured free text, not a "
            f"program; its owner can clear it with `gpuq release --session {foreign['session']}`"
            + ("  [suspected-stale: cards idle, no KFD process]" if stale else "")
        )
    else:
        print("FREE  no window held")
    if queue:
        print("QUEUE")
        for i, q in enumerate(queue, 1):
            cards_csv = ",".join(str(c) for c in q.get("cards") or [])
            mode = "exclusive" if q.get("exclusive") else "subset"
            print(
                f"  #{i}  {q['session']}  cards=[{cards_csv}] ({mode})  "
                f"{q['purpose']!r}  {q['maxSec']}s"
            )
    else:
        print("QUEUE empty")
    hw = _hardware_summary()
    print(
        f"CARDS {hw['cards']}  vram={hw['vram_mib']} MiB  kfd={hw['kfd_procs']}  "
        f"caps={hw['caps_w']} W"
    )
    caps = [int(x) for x in str(hw["caps_w"]).split("/") if x.isdigit()]
    if _caps_inherited(caps):
        p_cap = policy()["policy_cap_w"]
        print(
            f"WARN  power caps {hw['caps_w']} W differ from the {p_cap} W policy; "
            "inherited from an earlier window, not this one"
        )
    if ledger:
        print("RECENT")
        for e in ledger[-5:]:
            flags = ",".join(e.get("flags") or []) or "clean"
            cards_csv = ",".join(str(c) for c in e.get("cards") or [])
            print(
                f"  {_iso(e['startedAt'])}  {e['session']}  cards=[{cards_csv}]  "
                f"{e['durationSec']}s  {e['purpose'][:40]!r}  {flags}"
            )
    return 0


def cmd_ledger(a) -> int:
    with StateLock():
        st = load_state()
        rows = list(st["ledger"])
    for e in rows[-a.n :]:
        flags = ",".join(e.get("flags") or []) or "clean"
        kind = ""
        if e.get("campaign"):
            kind += " [campaign]"
        if e.get("steps"):
            ok = sum(1 for s in e["steps"] if s.get("rc") == 0)
            kind += f" [chain {ok}/{len(e['steps'])}]"
        cards_csv = ",".join(str(c) for c in e.get("cards") or [])
        print(
            f"{_iso(e['startedAt'])}  {e['session']:<10}  [{cards_csv:<5}]  "
            f"{e['durationSec']:>7}s  loads {e.get('loads', 0)}/{e.get('declaredLoads', 0)}  "
            f"{e['purpose'][:48]:<48}  {flags}{kind}"
        )
    return 0


# ------------------------------------------------------------------ self-test
def _make_fake_sysfs(root: str, n_cards: int = 3) -> list[str]:
    devs: list[str] = []
    for i in range(n_cards):
        dev = f"card-{i}"
        base = os.path.join(root, "bus", "pci", "devices", dev)
        os.makedirs(os.path.join(base, "ras"), exist_ok=True)
        os.makedirs(os.path.join(base, "hwmon", f"hwmon{i}"), exist_ok=True)
        with open(os.path.join(base, "vendor"), "w", encoding="utf-8") as fh:
            fh.write("0x1002\n")
        with open(os.path.join(base, "device"), "w", encoding="utf-8") as fh:
            fh.write("0x66a1\n")
        with open(os.path.join(base, "mem_info_vram_used"), "w", encoding="utf-8") as fh:
            fh.write("0\n")
        with open(
            os.path.join(base, "hwmon", f"hwmon{i}", "power1_cap"),
            "w",
            encoding="utf-8",
        ) as fh:
            fh.write("200000000\n")
        with open(
            os.path.join(base, "ras", "gfx_err_count"),
            "w",
            encoding="utf-8",
        ) as fh:
            fh.write("ue: 0\nce: 0\nde: 0\n")
        devs.append(dev)
    os.makedirs(os.path.join(root, "class", "kfd", "kfd", "proc"), exist_ok=True)
    return devs


def run_self_test() -> int:
    """Run offline self-test against a temporary fake sysfs and state dir."""
    saved_env = {
        k: os.environ.get(k)
        for k in (
            "GPUQ_STATE_DIR",
            "GPUQ_LEASE_FILE",
            "GPUQ_SYSFS_ROOT",
            "GPUQ_ROOT",
            "GPUQ_EXPECTED_MI50",
            "GPUQ_POLL_SEC",
            "GPUQ_RAS_WATCH",
        )
    }
    try:
        with tempfile.TemporaryDirectory(prefix="gpuq-selftest-") as td:
            sys_dir = os.path.join(td, "sysfs")
            st_dir = os.path.join(td, "state")
            lease_path = os.path.join(td, "leases", "gpu.json")
            root_dir = os.path.join(td, "root")
            devs = _make_fake_sysfs(sys_dir, n_cards=3)

            os.environ["GPUQ_SYSFS_ROOT"] = sys_dir
            os.environ["GPUQ_STATE_DIR"] = st_dir
            os.environ["GPUQ_LEASE_FILE"] = lease_path
            os.environ["GPUQ_ROOT"] = root_dir
            os.environ["GPUQ_EXPECTED_MI50"] = "3"
            os.environ["GPUQ_POLL_SEC"] = "0.05"
            os.environ["GPUQ_RAS_WATCH"] = "0"

            # 1. Non-overlapping subsets succeed concurrently
            r0 = acquire("s-a", "job a", 60, 1, 0, 0, False, "test a", cards=[0], supervised=False)
            assert r0["ok"] and r0["cards"] == [0] and not r0["exclusive"], r0
            r12 = acquire("s-b", "job b", 60, 1, 0, 0, False, "test b", cards=[1, 2], supervised=False)
            assert r12["ok"] and r12["cards"] == [1, 2] and not r12["exclusive"], r12

            # 2. Overlapping and whole-rig exclusive requests are rejected when wait=0
            r_ov = acquire("s-c", "overlap", 60, 1, 0, 0, False, "test c", cards=[0, 1], supervised=False)
            assert not r_ov["ok"] and r_ov["reason"] == "busy", r_ov
            r_ex = acquire("s-d", "whole", 60, 1, 0, 0, False, "test d", cards=None, supervised=False)
            assert not r_ex["ok"] and r_ex["reason"] == "busy", r_ex

            # 3. Release card 0 and verify scoped VRAM preflight on card 0 vs cards 1,2
            assert main(["release", "--token", r0["token"]]) == 0
            assert main(["release", "--token", r12["token"]]) == 0

            with open(
                os.path.join(sys_dir, "bus", "pci", "devices", devs[0], "mem_info_vram_used"),
                "w",
                encoding="utf-8",
            ) as fh:
                fh.write(str(1024 * 1024 * 1024) + "\n")
            r_sub = acquire("s-sub", "cards 1,2", 60, 1, 0, 0, False, "vram scoped", cards=[1, 2], supervised=False)
            assert r_sub["ok"], f"card 0 VRAM should not block cards [1,2]: {r_sub}"
            assert main(["release", "--token", r_sub["token"]]) == 0

            # 4. Scoped RAS snapshot only checks requested cards
            with open(
                os.path.join(sys_dir, "bus", "pci", "devices", devs[0], "ras", "gfx_err_count"),
                "w",
                encoding="utf-8",
            ) as fh:
                fh.write("ue: 2\nce: 0\nde: 0\n")
            snap_12 = ras_snapshot([1, 2])
            assert (devs[0], "gfx", "ue") not in snap_12, snap_12
            assert snap_12.get((devs[1], "gfx", "ue")) == 0, snap_12

            # Clear card 0 VRAM and test run + visible devices env export
            with open(
                os.path.join(sys_dir, "bus", "pci", "devices", devs[0], "mem_info_vram_used"),
                "w",
                encoding="utf-8",
            ) as fh:
                fh.write("0\n")
            rc = main(
                [
                    "run",
                    "--session",
                    "s-env",
                    "--cards",
                    "0,2",
                    "--purpose",
                    "env check",
                    "--",
                    sys.executable,
                    "-c",
                    "import os; assert os.environ['ROCR_VISIBLE_DEVICES'] == '0,2'; assert os.environ['HIP_VISIBLE_DEVICES'] == '0,2'",
                ]
            )
            assert rc == 0, f"run returned {rc}"
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    print("gpuq_card_subset: self-test PASS")
    return 0


# ------------------------------------------------------------------ cli
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gpuq",
        description="Card-subset-aware GPU lease coordinator compatible with gpuq.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="run built-in fake-sysfs verification assertions and exit",
    )
    sub = p.add_subparsers(dest="cmd")

    def common(sp, include_cards: bool = False):
        sp.add_argument(
            "--session",
            default=None,
            help="session id (default $GPUQ_SESSION/OMP_SESSION_ID)",
        )
        sp.add_argument("--purpose", required=False, default="", help="what this window is for")
        sp.add_argument(
            "--max-sec",
            type=int,
            default=DEFAULT_MAX_SEC,
            help=f"wall-clock cap (default {DEFAULT_MAX_SEC})",
        )
        sp.add_argument(
            "--loads",
            type=int,
            default=DEFAULT_LOADS,
            help="engine loads this window needs",
        )
        sp.add_argument(
            "--priority",
            type=int,
            default=0,
            help="higher runs first (user-directed priority only)",
        )
        sp.add_argument(
            "--wait",
            type=float,
            default=-1,
            help="seconds to park in the queue (-1 = until granted, 0 = fail fast)",
        )
        sp.add_argument("--override", action="store_true", help="accept caps/preflight refusals")
        sp.add_argument("--reason", default="", help="why the override/window is justified")
        if include_cards:
            sp.add_argument(
                "--cards",
                default=None,
                help="comma-separated card indices to lease (e.g. 0 or 0,2); omit for whole-rig exclusive",
            )
            sp.add_argument(
                "--exclusive",
                action="store_true",
                help="lock the whole rig exclusively (default when --cards is omitted)",
            )

    run = sub.add_parser("run", help="park in the queue, then run a command inside the window")
    common(run, include_cards=True)
    run.add_argument(
        "--campaign",
        action="store_true",
        help="long supervised campaign window (up to the campaign cap, --reason required)",
    )
    run.add_argument(
        "--file",
        default=None,
        metavar="STEPS",
        help="run one shell command per line, in order, in the same window; stop at first failure",
    )
    run.add_argument("command", nargs=argparse.REMAINDER, help="-- command to run")
    run.set_defaults(func=cmd_run)

    acq = sub.add_parser("acquire", help="take the window and print GPUQ_TOKEN")
    common(acq, include_cards=True)
    acq.set_defaults(func=cmd_acquire)

    rel = sub.add_parser("release", help="release your window")
    rel.add_argument("--token")
    rel.add_argument("--id", help="alias for --token")
    rel.add_argument("--session")
    rel.set_defaults(func=cmd_release)

    ver = sub.add_parser("verify", help="exit 0 only if the token owns a live window")
    ver.add_argument("--token", default="")
    ver.set_defaults(func=cmd_verify)

    tok = sub.add_parser("token", help="print a live window token (for systemd units)")
    tok.add_argument("--session", default=None)
    tok.add_argument("--any", action="store_true", help="operator: print first live window")
    tok.set_defaults(func=cmd_token)

    ld = sub.add_parser("load", help="count an engine load inside the window")
    ld.add_argument("--token", default="")
    ld.add_argument("--cards", type=int, default=2, help="cards this load needs free (default 2)")
    ld.set_defaults(func=cmd_load)

    af = sub.add_parser("await-free", help="block until the cards (and a port) are reusable")
    af.add_argument("--cards", type=int, default=2)
    af.add_argument("--card-ids", default=None, help="comma-separated card indices to await")
    af.add_argument("--vram-below-mb", type=int, default=VRAM_FREE_MB)
    af.add_argument("--port", type=int, default=0)
    af.add_argument("--timeout", type=int, default=120)
    af.add_argument("--interval", type=float, default=2.0)
    af.set_defaults(func=cmd_await_free)

    ck = sub.add_parser("check", help="validate a plan before queueing (never takes the card)")
    ck.add_argument("--loads", type=int, default=1)
    ck.add_argument("--max-sec", type=int, default=DEFAULT_MAX_SEC)
    ck.add_argument("--caps", type=int, default=policy()["policy_cap_w"])
    ck.add_argument("--load-sec", type=int, default=80, help="measured WARM seconds per engine load")
    ck.add_argument("--cold-load-sec", type=int, default=0, help="measured COLD seconds per engine load")
    ck.add_argument("--margin", type=int, default=60, help="seconds of work besides the loads")
    ck.add_argument("--burst-sec", type=int, default=180, help="allowed seconds ABOVE the policy cap")
    ck.add_argument("--campaign", action="store_true", help="judge against campaign caps")
    ck.set_defaults(func=cmd_check)

    can = sub.add_parser("cancel", help="leave the queue")
    can.add_argument("--token")
    can.add_argument("--session")
    can.set_defaults(func=cmd_cancel)

    st = sub.add_parser("status", help="holders, queue, cards, recent windows")
    st.add_argument("--json", action="store_true")
    st.add_argument("--ledger", type=int, default=5)
    st.add_argument("--why-blocked", action="store_true", help="per-blocker detail")
    st.set_defaults(func=cmd_status)

    lg = sub.add_parser("ledger", help="recent windows and their efficiency flags")
    lg.add_argument("-n", type=int, default=20)
    lg.set_defaults(func=cmd_ledger)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not args.cmd:
        parser.print_help(sys.stderr)
        return 2

    if getattr(args, "command", None):
        cmd = list(args.command)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            print("gpuq: run needs a command after --", file=sys.stderr)
            return 2
        args.command = cmd
    if args.cmd == "run" and not getattr(args, "file", None) and not args.command:
        print("gpuq: run needs a command after -- or --file STEPS", file=sys.stderr)
        return 2
    if args.cmd in ("run", "acquire") and not args.purpose:
        print(
            "gpuq: --purpose is required (the ledger is only useful if it says why)",
            file=sys.stderr,
        )
        return 2
    if args.cmd in ("run", "acquire") and args.wait == -1:
        args.wait = MAX_WAIT_DEFAULT
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
