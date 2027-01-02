#!/usr/bin/env python3
"""v2 Piece A supervisor: lease-scoped, fail-closed RPC daemon over Unix socket.

The supervisor owns at most one underlying gpuq single-card lease at a time:

    gpuq run --cards <c> --max-sec 240 -- vj_resident_bench --max-evals 64 \
        --idle-timeout 180 [--snapshot DIR] --slots N

Before ANY eval reaches silicon it:
  1. Runs tools/vj_strict_gate.py fail-closed WITHOUT --audit, then --audit for
     x4/wait diagnostics (both candidate and optional ref_hsaco are gated).
  2. Checks thermal/RAS guard: TMem < 75 C, 0 UE, 0 DE
     (VJ_THERMAL_SYSFS_ROOT overrides the sysfs root for offline tests).
  3. Auto-pauses if fast_lab/PAUSE_EVALD exists or a 3-card gpuq lease is active.

Requests are newline-delimited JSON on the Unix socket. A single request may set
"top_survivor_pmc": true to run a SEPARATE one-shot
`rocprofv3 --pmc SQ_WAVES SQ_LDS_BANK_CONFLICT TCC_HIT TCC_MISS --output-format rocpd`
on that survivor and parse its SQLite results.db. Normal candidates never pay
PMC cost. The underlying resident worker is recycled on max_evals, idle timeout,
explicit shutdown/recycle, or before/after a PMC shot so VRAM is never locked.

Run `resident_benchd.py --self-test` for a 100% offline verification suite
(zero GPU, zero gpuq, zero /dev/kfd).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import select
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(os.environ.get("VJ_REPO", "/srv/dev-bulk/vj-ds41-swarm/repo"))
FAST_LAB = Path(os.environ.get("VJ_FAST_LAB", str(Path(__file__).resolve().parent)))
DEFAULT_SOCK = FAST_LAB / "resident_bench.sock"
PAUSE_FILE = FAST_LAB / "PAUSE_EVALD"
STRICT_GATE = REPO / "tools/vj_strict_gate.py"
DEFAULT_BENCH = FAST_LAB / "vj_resident_bench"
TMEM_STOP_C = 75
PMC_COUNTERS = ("SQ_WAVES", "SQ_LDS_BANK_CONFLICT", "TCC_HIT", "TCC_MISS")
SUPERVISOR_ONLY_KEYS = {
    "cmd", "card", "top_survivor_pmc", "max_vgpr", "kernarg_map", "src",
    "skip_manifest", "gate_only", "wait", "purpose",
}
THEOROCK_LIB = "/srv/dev/opt/therock-7.12/lib"


def _worker_env() -> dict:
    env = dict(os.environ, HOME="$HOME", VJ_ALLOW_GPU="1")
    if Path(THEOROCK_LIB).is_dir():
        cur = env.get("LD_LIBRARY_PATH", "")
        parts = [p for p in cur.split(":") if p]
        if THEOROCK_LIB not in parts:
            env["LD_LIBRARY_PATH"] = THEOROCK_LIB + ((":" + cur) if cur else "")
    return env


# ---------------------------------------------------------------------------
# Thermal / RAS guard
# ---------------------------------------------------------------------------
def check_card_health(card_idx: int, sysfs_root: str | None = None):
    """Physical gpuq card 0,1,2 maps to sorted AMD DRM cards (fallback card{idx+1}).

    Hard fail-closed policy: TMem < 75 C, 0 UE, 0 DE. Supports fake sysfs trees
    via VJ_THERMAL_SYSFS_ROOT / sysfs_root so offline tests never touch hardware.
    """
    root = sysfs_root or os.environ.get("VJ_THERMAL_SYSFS_ROOT") or "/sys/class/drm"
    drm_cards = sorted(glob.glob(f"{root}/card[0-9]/device/vendor"))
    amd_dirs = []
    for vpath in drm_cards:
        try:
            if Path(vpath).read_text().strip() == "0x1002":
                amd_dirs.append(Path(vpath).parent)
        except OSError:
            pass
    if card_idx < len(amd_dirs):
        dev_dir = amd_dirs[card_idx]
    else:
        dev_dir = Path(root) / f"card{card_idx + 1}" / "device"

    t_files = sorted(glob.glob(str(dev_dir / "hwmon/hwmon*/temp3_input")))
    if not t_files:
        return False, {"error": f"missing temp3_input under {dev_dir}", "dev_dir": str(dev_dir)}
    try:
        raw = int(Path(t_files[0]).read_text().strip())
        tmem_c = raw // 1000 if raw >= 1000 else raw
    except Exception as e:
        return False, {"error": f"cannot read TMem: {e}", "dev_dir": str(dev_dir)}

    ue, de = 0, 0
    ras = dev_dir / "ras" / "umc_err_count"
    if ras.exists():
        try:
            txt = ras.read_text()
            m_ue = re.search(r"ue:\s*(\d+)", txt)
            m_de = re.search(r"de:\s*(\d+)", txt)
            ue = int(m_ue.group(1)) if m_ue else 99
            de = int(m_de.group(1)) if m_de else 99
        except Exception:
            ue, de = 99, 99

    info = {"tmem_c": tmem_c, "ue": ue, "de": de, "dev_dir": str(dev_dir)}
    if tmem_c >= TMEM_STOP_C:
        return False, {**info, "error": f"card {card_idx} TMem={tmem_c}C >= {TMEM_STOP_C}C"}
    if ue != 0 or de != 0:
        return False, {**info, "error": f"card {card_idx} RAS ue={ue} de={de}"}
    return True, info


# ---------------------------------------------------------------------------
# gpuq admission state
# ---------------------------------------------------------------------------
def gpuq_state():
    """Return (mode, busy_cards_set, three_card_active_bool). Fail closed."""
    env = dict(os.environ, HOME="$HOME")
    try:
        p = subprocess.run(["gpuq", "status"], capture_output=True, text=True, timeout=5, env=env)
        if p.returncode != 0:
            return "unknown", {0, 1, 2}, True
        st = json.loads(p.stdout)
    except Exception:
        return "unknown", {0, 1, 2}, True
    mode = st.get("mode", "unknown")
    jobs = st.get("jobs", []) or []
    busy = set()
    three_card = False
    for j in jobs:
        cards = j.get("cards", []) or []
        for c in cards:
            try:
                busy.add(int(c))
            except (TypeError, ValueError):
                pass
        if len(cards) >= 3:
            three_card = True
    return mode, busy, three_card


# ---------------------------------------------------------------------------
# Gate + rocpd parsers
# ---------------------------------------------------------------------------
def parse_gate_output(txt: str):
    out = {"kernels": []}
    for line in txt.splitlines():
        s = line.strip()
        if not s or s.startswith("===") or s.startswith("kernel "):
            continue
        m = re.match(
            r"^(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(.*)$",
            s,
        )
        if m:
            out["kernels"].append({
                "name": m.group(1),
                "vgpr": int(m.group(2)),
                "sgpr": int(m.group(3)),
                "lds": int(m.group(4)),
                "scratch": int(m.group(5)),
                "text": int(m.group(6)),
                "flat": int(m.group(7)),
                "mul_u32": int(m.group(8)),
                "bfe_i64": int(m.group(9)),
                "status": m.group(10).strip(),
            })
    return out


def parse_audit_output(txt: str):
    out = {"kernels": []}
    for line in txt.splitlines():
        s = line.strip()
        if not s or s.startswith("===") or s.startswith("kernel "):
            continue
        m = re.match(
            r"^(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+(\S+)\s+(\d+)\s+(.*)$",
            s,
        )
        if m:
            out["kernels"].append({
                "name": m.group(1),
                "insns": int(m.group(2)),
                "vmem_loads": int(m.group(3)),
                "vmem_x4": int(m.group(4)),
                "vmcnt0_waits": int(m.group(5)),
                "x4_per_wait": float(m.group(6)),
                "load_use_min": int(m.group(7)),
                "load_use_avg": float(m.group(8)),
                "mul_u32": int(m.group(9)),
                "drain": m.group(10),
                "hazards": int(m.group(11)),
                "status": m.group(12).strip(),
            })
    return out


def parse_rocpd_pmcs(db_path: Path):
    """Parse AMD rocprofv3 rocpd SQLite results.db into {pmc_name: value}.

    Supports the real rocprofv3 schema (rocpd_info_pmc + rocpd_pmc_event joined
    on pmc_id) and a legacy name/value table fallback.
    """
    pmcs = {}
    if not db_path or not Path(db_path).exists():
        return pmcs
    try:
        con = sqlite3.connect(str(db_path))
        cur = con.cursor()
        tables = [r[0] for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")]
        info_t = next((t for t in tables if t.startswith("rocpd_info_pmc")), None)
        ev_t = next((t for t in tables if t.startswith("rocpd_pmc_event")), None)
        if info_t and ev_t:
            placeholders = ",".join("?" for _ in PMC_COUNTERS)
            q = (
                f"SELECT i.name, SUM(e.value), AVG(e.value), COUNT(*) "
                f"FROM {ev_t} e JOIN {info_t} i ON e.pmc_id = i.id "
                f"WHERE i.name IN ({placeholders}) GROUP BY i.name"
            )
            for name, total, _avg, _cnt in cur.execute(q, PMC_COUNTERS):
                if total is not None:
                    pmcs[str(name)] = round(float(total), 2)
        # Fallback for simple synthetic/legacy schemas with name + value columns.
        for t in tables:
            if t in (info_t, ev_t):
                continue
            if "pmc" not in t.lower() and "counter" not in t.lower():
                continue
            cols = [r[1] for r in cur.execute(f"PRAGMA table_info({t})")]
            if "name" in cols and "value" in cols:
                for name, val in cur.execute(
                        f"SELECT name, AVG(value) FROM {t} GROUP BY name"):
                    if name in PMC_COUNTERS and str(name) not in pmcs:
                        pmcs[str(name)] = round(float(val), 2)
        con.close()
    except Exception:
        pass
    return pmcs


# ---------------------------------------------------------------------------
# Worker handle
# ---------------------------------------------------------------------------
class WorkerHandle:
    def __init__(self, proc, card: int, logf=None, fake_handler=None):
        self.proc = proc
        self.card = card
        self.logf = logf
        self.fake_handler = fake_handler
        self.outbuf = bytearray()
        self.eval_count = 0
        self.last_used = time.monotonic()
        self.started_at = time.monotonic()
        self.closed = False

    @property
    def alive(self) -> bool:
        if self.closed:
            return False
        if self.fake_handler is not None:
            return True
        return self.proc is not None and self.proc.poll() is None

    def log_tail(self, limit: int = 1200) -> str:
        if not self.logf:
            return ""
        try:
            self.logf.flush()
            self.logf.seek(0)
            data = self.logf.read()
            if isinstance(data, bytes):
                data = data.decode("utf-8", "replace")
            return data[-limit:]
        except Exception:
            return ""


# ---------------------------------------------------------------------------
# Daemon
# ---------------------------------------------------------------------------
class ResidentDaemon:
    def __init__(
        self,
        sock_path: Path,
        bench_bin: str | Path = DEFAULT_BENCH,
        snapshot: str | None = None,
        max_evals: int = 64,
        idle_timeout: int = 180,
        max_sec: int = 240,
        slots: int = 4,
        request_timeout: float = 120.0,
        offline_mode: bool = False,
        pause_file: str | Path | None = None,
        sysfs_root: str | None = None,
        worker_factory=None,
        gpuq_state_fn=None,
    ):
        self.sock_path = Path(sock_path)
        self.bench_bin = Path(bench_bin)
        self.snapshot = str(snapshot) if snapshot else None
        self.max_evals = int(max_evals)
        self.idle_timeout = int(idle_timeout)
        self.max_sec = int(max_sec)
        self.slots = int(slots)
        self.request_timeout = float(request_timeout)
        self.offline_mode = bool(offline_mode)
        self.pause_file = Path(pause_file) if pause_file is not None else PAUSE_FILE
        self.sysfs_root = sysfs_root
        self.worker_factory = worker_factory
        self.gpuq_state_fn = gpuq_state_fn
        self.worker: WorkerHandle | None = None
        self.worker_evals = 0
        self.op_lock = threading.RLock()
        self.stop_event = threading.Event()
        self.last_activity = time.monotonic()

    # -- gpuq / pause -------------------------------------------------------
    def _gpuq_state(self):
        if self.gpuq_state_fn is not None:
            return self.gpuq_state_fn()
        if self.offline_mode:
            return "offline", set(), False
        return gpuq_state()

    def check_paused(self):
        if self.pause_file.exists():
            return True, "PAUSE_EVALD"
        mode, _busy, three = self._gpuq_state()
        if three:
            return True, "3-card gpuq lease active"
        if mode not in ("managed", "offline"):
            return True, f"gpuq state not managed: {mode}"
        return False, None

    def _paused_response(self, reason: str):
        return {
            "ok": False,
            "paused": True,
            "stage": "paused",
            "reason": reason,
            "error": f"paused: {reason}",
        }

    def resolve_card(self, requested):
        is_auto = requested in (None, "", "auto")
        if not is_auto:
            try:
                req_c = int(requested)
            except (TypeError, ValueError):
                return None, ("bad_card", f"invalid card: {requested}")
            if req_c not in (0, 1, 2):
                return None, ("bad_card", f"card must be 0,1,2: {requested}")
        else:
            req_c = None

        if self.worker is not None and self.worker.alive:
            if is_auto or req_c == self.worker.card:
                return self.worker.card, None

        if self.offline_mode and self.gpuq_state_fn is None:
            return (0 if is_auto else req_c), None

        mode, busy, three = self._gpuq_state()
        if three:
            return None, ("paused", "3-card gpuq lease active")
        if mode not in ("managed", "offline"):
            return None, ("paused", f"gpuq state not managed: {mode}")
        if is_auto:
            for c in (0, 1, 2):
                if c not in busy:
                    return c, None
            return None, ("busy", "all single cards busy")
        if req_c in busy:
            return None, ("busy", f"card {req_c} busy")
        return req_c, None

    # -- strict gate --------------------------------------------------------
    def run_strict_gate(self, req: dict, hsaco_override: str | None = None):
        hsaco = hsaco_override or req.get("hsaco")
        if not hsaco or not Path(str(hsaco)).exists():
            return False, {"stage": "strict_gate", "error": f"missing hsaco: {hsaco}"}
        max_vgpr = int(req.get("max_vgpr", 40))
        base = [sys.executable or "python3", str(STRICT_GATE), "--max-vgpr", str(max_vgpr)]
        kmap = req.get("kernarg_map")
        if isinstance(kmap, (list, tuple)):
            for km in kmap:
                if km:
                    base += ["--kernarg-map", str(km)]
        elif kmap:
            base += ["--kernarg-map", str(kmap)]
        srcs = req.get("src")
        if isinstance(srcs, (list, tuple)):
            for s in srcs:
                if s:
                    base += ["--src", str(s)]
        elif srcs:
            base += ["--src", str(srcs)]
        if req.get("skip_manifest"):
            base += ["--skip-manifest"]

        # 1. Hard fail-closed gate: NEVER pass --audit on this invocation.
        hard_cmd = base + [str(hsaco)]
        try:
            p = subprocess.run(hard_cmd, capture_output=True, text=True, timeout=60)
        except Exception as e:
            return False, {"stage": "strict_gate", "error": f"gate exec failed: {e}", "hsaco": str(hsaco)}
        combined = (p.stdout or "") + "\n" + (p.stderr or "")
        if p.returncode != 0:
            return False, {
                "stage": "strict_gate",
                "rc": p.returncode,
                "hsaco": str(hsaco),
                "gate": parse_gate_output(combined),
                "output": combined[-2000:],
            }

        # 2. Diagnostic audit (x4/wait, load-use hazards, terminal drain).
        audit_cmd = base + ["--audit", str(hsaco)]
        try:
            pa = subprocess.run(audit_cmd, capture_output=True, text=True, timeout=60)
            audit_out = (pa.stdout or "") + "\n" + (pa.stderr or "")
            audit_rc = pa.returncode
        except Exception as e:
            audit_out = f"audit failed: {e}"
            audit_rc = 1
        info = {
            "hsaco": str(hsaco),
            "gate": parse_gate_output(combined),
            "audit": parse_audit_output(audit_out),
            "audit_rc": audit_rc,
        }
        return True, info

    # -- worker lifecycle ---------------------------------------------------
    def ensure_worker(self, card: int):
        if self.worker is not None and self.worker.alive and self.worker.card == card:
            return self.worker, None
        if self.worker is not None:
            self.stop_worker()
        if self.worker_factory is not None:
            try:
                w = self.worker_factory(card)
            except Exception as e:
                return None, f"worker_factory failed: {e}"
            self.worker = w
            self.worker_evals = 0
            return w, None
        if self.offline_mode:
            return None, "offline self-test refuses to start a GPU worker"
        cmd = [
            "gpuq", "run", "--cards", str(card), "--max-sec", str(self.max_sec), "--",
            str(self.bench_bin),
            "--max-evals", str(self.max_evals),
            "--idle-timeout", str(self.idle_timeout),
            "--slots", str(self.slots),
        ]
        if self.snapshot:
            cmd += ["--snapshot", self.snapshot]
        env = _worker_env()
        try:
            logf = tempfile.TemporaryFile(mode="w+b")
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=logf,
                env=env,
                bufsize=0,
                start_new_session=True,
            )
        except Exception as e:
            return None, f"failed to start gpuq worker: {e}"
        w = WorkerHandle(proc, card, logf=logf)
        self.worker = w
        self.worker_evals = 0
        return w, None

    def stop_worker(self):
        w = self.worker
        self.worker = None
        self.worker_evals = 0
        if w is None:
            return
        w.closed = True
        proc = w.proc
        if proc is None:
            if w.logf:
                try:
                    w.logf.close()
                except Exception:
                    pass
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(b'{"cmd":"quit"}\n')
                    proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._kill_proc(proc, signal.SIGTERM)
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        self._kill_proc(proc, signal.SIGKILL)
                        try:
                            proc.wait(timeout=2.0)
                        except Exception:
                            pass
        finally:
            for stream in (proc.stdin, proc.stdout):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass
            if w.logf:
                try:
                    w.logf.close()
                except Exception:
                    pass

    @staticmethod
    def _kill_proc(proc, sig):
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except Exception:
            try:
                proc.send_signal(sig)
            except Exception:
                pass

    def _read_worker_line(self, w: WorkerHandle, timeout: float) -> str:
        deadline = time.monotonic() + timeout
        while True:
            nl = w.outbuf.find(b"\n")
            if nl >= 0:
                line = bytes(w.outbuf[:nl])
                del w.outbuf[:nl + 1]
                return line.decode("utf-8", "replace")
            remain = deadline - time.monotonic()
            if remain <= 0:
                raise TimeoutError("worker response timeout")
            if w.fake_handler is not None:
                raise TimeoutError("fake worker has no stream")
            try:
                r, _, _ = select.select([w.proc.stdout], [], [], remain)
            except (OSError, ValueError) as e:
                raise EOFError(str(e))
            if not r:
                raise TimeoutError("worker response timeout")
            chunk = os.read(w.proc.stdout.fileno(), 65536)
            if not chunk:
                raise EOFError("worker stdout EOF")
            w.outbuf.extend(chunk)

    def worker_eval(self, w: WorkerHandle, req: dict):
        if w.fake_handler is not None:
            try:
                resp = w.fake_handler(req)
                return dict(resp) if isinstance(resp, dict) else {
                    "ok": False, "stage": "worker_protocol", "error": "fake worker returned non-dict"}
            except Exception as e:
                return {"ok": False, "stage": "worker_fake", "error": str(e)}
        if not w.alive:
            return {
                "ok": False,
                "stage": "worker_dead",
                "error": "resident worker exited",
                "tail": w.log_tail(),
            }
        payload = (json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            w.proc.stdin.write(payload)
            w.proc.stdin.flush()
        except Exception as e:
            return {"ok": False, "stage": "worker_write", "error": str(e), "tail": w.log_tail()}
        try:
            line = self._read_worker_line(w, self.request_timeout)
        except TimeoutError as e:
            return {"ok": False, "stage": "worker_timeout", "error": str(e), "tail": w.log_tail()}
        except EOFError as e:
            return {"ok": False, "stage": "worker_eof", "error": str(e), "tail": w.log_tail()}
        if not line.strip():
            return {"ok": False, "stage": "worker_protocol", "error": "empty worker response"}
        try:
            resp = json.loads(line)
        except json.JSONDecodeError as e:
            return {"ok": False, "stage": "worker_protocol",
                    "error": f"invalid JSON from worker: {e}", "tail": line[:500]}
        if not isinstance(resp, dict):
            return {"ok": False, "stage": "worker_protocol", "error": "worker response not object"}
        return resp

    # -- one-shot PMC on top survivor --------------------------------------
    def run_top_survivor_pmc(self, card: int, fwd_req: dict, pmc_timeout: int = 120):
        tmpdir = None
        try:
            tmpdir = Path(tempfile.mkdtemp(prefix="resident_pmc_", dir=str(FAST_LAB)))
            pmc_req = dict(fwd_req)
            pmc_req.pop("ref_hsaco", None)
            pmc_req.pop("ref_kernel", None)
            pmc_req["cmd"] = "eval"
            pmc_req["iters"] = 1
            pmc_req["warmup"] = 0
            pmc_req["skip_parity"] = True
            bench_cmd = [
                str(self.bench_bin),
                "--max-evals", "1",
                "--idle-timeout", "30",
                "--slots", str(self.slots),
            ]
            if self.snapshot:
                bench_cmd += ["--snapshot", self.snapshot]
            bench_cmd += ["--oneshot-json", json.dumps(pmc_req, separators=(",", ":"))]
            run_cmd = [
                "gpuq", "run", "--cards", str(card), "--max-sec", "90", "--",
                "rocprofv3", "--pmc", *PMC_COUNTERS,
                "--output-format", "rocpd",
                "-d", str(tmpdir), "-o", "pmc",
                "--", *bench_cmd,
            ]
            env = _worker_env()
            t0 = time.monotonic()
            p = subprocess.run(run_cmd, capture_output=True, text=True,
                               timeout=pmc_timeout, env=env)
            wall_s = round(time.monotonic() - t0, 3)
            out = ((p.stdout or "") + "\n" + (p.stderr or "")).strip()
            dbs = []
            for pat in ("*results.db", "*.db"):
                for f in sorted(tmpdir.rglob(pat)):
                    if f not in dbs:
                        dbs.append(f)
            if not dbs:
                return {"ok": False, "rc": p.returncode, "wall_s": wall_s,
                        "error": f"no results.db from rocprofv3: {out[-800:]}", "pmcs": {}}
            pmcs = parse_rocpd_pmcs(dbs[0])
            ok = (p.returncode == 0) and bool(pmcs)
            return {
                "ok": ok,
                "pmcs": pmcs,
                "rc": p.returncode,
                "wall_s": wall_s,
                "db": str(dbs[0]),
                "error": None if ok else (out[-800:] or f"empty pmcs (rc={p.returncode})"),
            }
        except Exception as e:
            return {"ok": False, "error": str(e), "pmcs": {}}
        finally:
            if tmpdir is not None:
                shutil.rmtree(tmpdir, ignore_errors=True)

    # -- request handling ---------------------------------------------------
    def handle_request(self, req: dict) -> dict:
        self.last_activity = time.monotonic()
        if not isinstance(req, dict):
            return {"ok": False, "stage": "protocol", "error": "request must be a JSON object"}
        cmd = req.get("cmd", "eval")
        if cmd in ("ping", "info"):
            paused, reason = self.check_paused()
            return {
                "ok": True,
                "pong": True,
                "paused": paused,
                "pause_reason": reason,
                "tmem_stop_c": TMEM_STOP_C,
                "card": self.worker.card if self.worker else None,
                "eval_count": self.worker_evals,
                "max_evals": self.max_evals,
                "idle_timeout": self.idle_timeout,
                "max_sec": self.max_sec,
            }
        if cmd in ("shutdown", "quit"):
            self.stop_event.set()
            with self.op_lock:
                self.stop_worker()
            return {"ok": True, "shutdown": True}
        if cmd == "recycle":
            with self.op_lock:
                self.stop_worker()
            return {"ok": True, "recycled": True}
        if cmd != "eval":
            return {"ok": False, "stage": "protocol", "error": f"unknown cmd: {cmd}"}
        return self.handle_eval(req)

    def handle_eval(self, req: dict) -> dict:
        with self.op_lock:
            self.last_activity = time.monotonic()

            # 0. Basic request validation + auto-pause precondition.
            hsaco = req.get("hsaco")
            kernel = req.get("kernel")
            if not hsaco or not Path(str(hsaco)).exists():
                return {"ok": False, "stage": "request", "error": f"missing hsaco: {hsaco}"}
            if not kernel:
                return {"ok": False, "stage": "request", "error": "missing kernel symbol"}

            paused, reason = self.check_paused()
            if paused:
                return self._paused_response(reason)

            # 1. Hard fail-closed strict gate (without --audit), then audit.
            ok, gate_info = self.run_strict_gate(req)
            if not ok:
                return {"ok": False, **gate_info}

            ref_hsaco = req.get("ref_hsaco")
            ref_gate = None
            if ref_hsaco:
                if not Path(str(ref_hsaco)).exists():
                    return {"ok": False, "stage": "strict_gate_ref",
                            "error": f"missing ref_hsaco: {ref_hsaco}"}
                if os.path.abspath(str(ref_hsaco)) != os.path.abspath(str(hsaco)):
                    ok_r, ref_gate = self.run_strict_gate(req, hsaco_override=str(ref_hsaco))
                    if not ok_r:
                        return {"ok": False, **{**ref_gate, "stage": "strict_gate_ref"}}
                else:
                    ref_gate = gate_info

            # 2. Resolve card (pauses on 3-card gpuq lease / busy).
            card, cerr = self.resolve_card(req.get("card", "auto"))
            if card is None:
                kind, msg = cerr
                return {
                    "ok": False,
                    "paused": kind == "paused",
                    "stage": "gpuq_paused_or_busy",
                    "reason": msg,
                    "error": msg,
                }

            # 3. Thermal/RAS hard guard before any silicon is touched.
            healthy, health = check_card_health(card, self.sysfs_root)
            if not healthy:
                return {"ok": False, "stage": "thermal_ras_guard", "card": card, **health}

            # Re-check pause/3-card immediately before acquiring worker VRAM.
            paused, reason = self.check_paused()
            if paused:
                return self._paused_response(reason)

            if self.worker is not None and self.worker.alive and self.worker.card != card:
                self.stop_worker()

            w, werr = self.ensure_worker(card)
            if w is None:
                return {"ok": False, "stage": "worker_start", "card": card, "error": werr}

            fwd = build_worker_eval(req)
            resp = self.worker_eval(w, fwd)
            resp = dict(resp)
            resp.setdefault("card", card)
            resp["health"] = health
            resp["gate"] = gate_info
            if ref_gate is not None:
                resp["gate_ref"] = ref_gate

            self.worker_evals += 1
            self.last_activity = time.monotonic()
            w.last_used = self.last_activity
            try:
                ec = int(resp.get("eval_count", self.worker_evals))
            except (TypeError, ValueError):
                ec = self.worker_evals
            w.eval_count = max(w.eval_count, self.worker_evals, ec)

            # 4. Separate one-shot rocprofv3 PMC ONLY when caller marks top survivor.
            if bool(req.get("top_survivor_pmc", False)):
                self.stop_worker()
                pmc = self.run_top_survivor_pmc(card, fwd)
                resp["pmc_ok"] = bool(pmc.get("ok"))
                resp["pmcs"] = pmc.get("pmcs") or {}
                if pmc.get("wall_s") is not None:
                    resp["pmc_wall_s"] = pmc["wall_s"]
                if pmc.get("error"):
                    resp["pmc_error"] = pmc["error"]
                if "TCC_HIT" in resp["pmcs"] and "TCC_MISS" in resp["pmcs"]:
                    hit = float(resp["pmcs"]["TCC_HIT"])
                    miss = float(resp["pmcs"]["TCC_MISS"])
                    resp["tcc_hit_rate"] = round(hit / (hit + miss), 6) if (hit + miss) > 0 else 0.0
                self.worker = None
                self.worker_evals = 0
                w = None

            # 5. Auto-recycle on max_evals / dead worker / explicit recycle.
            if (w is None or (not w.alive) or w.eval_count >= self.max_evals
                    or self.worker_evals >= self.max_evals or resp.get("recycle")):
                if self.worker is not None:
                    self.stop_worker()
                resp["recycled"] = True
            return resp

    # -- socket server ------------------------------------------------------
    def serve(self):
        if self.sock_path.exists():
            self.sock_path.unlink()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.sock_path))
        os.chmod(str(self.sock_path), 0o600)
        srv.listen(16)
        srv.settimeout(1.0)

        def on_sig(_s, _f):
            self.stop_event.set()

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, on_sig)
            signal.signal(signal.SIGTERM, on_sig)

        def handle_conn(conn):
            with conn:
                data = b""
                while not data.endswith(b"\n"):
                    try:
                        chunk = conn.recv(65536)
                    except OSError:
                        break
                    if not chunk:
                        break
                    data += chunk
                    if len(data) > 4 * 1024 * 1024:
                        break
                if not data:
                    return
                try:
                    req = json.loads(data.decode("utf-8"))
                    resp = self.handle_request(req)
                except Exception as e:
                    resp = {"ok": False, "stage": "protocol", "error": str(e)}
                try:
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                except OSError:
                    pass

        try:
            while not self.stop_event.is_set():
                now = time.monotonic()
                if self.idle_timeout > 0 and now - self.last_activity > self.idle_timeout:
                    break
                # Recycle an idle resident lease from the supervisor side too.
                if self.op_lock.acquire(blocking=False):
                    try:
                        if (self.worker is not None and self.worker.alive and
                                self.idle_timeout > 0 and
                                time.monotonic() - self.worker.last_used > self.idle_timeout):
                            self.stop_worker()
                    finally:
                        self.op_lock.release()
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                threading.Thread(target=handle_conn, args=(conn,), daemon=True).start()
        finally:
            self.stop_event.set()
            self.stop_worker()
            srv.close()
            if self.sock_path.exists():
                try:
                    self.sock_path.unlink()
                except OSError:
                    pass


def build_worker_eval(req: dict) -> dict:
    """Strip supervisor-only fields and keep the C++ resident bench request."""
    out = {}
    for k, v in req.items():
        if k in SUPERVISOR_ONLY_KEYS:
            continue
        if v is None:
            continue
        out[k] = v
    out["cmd"] = "eval"
    return out


def run_self_test():
    """100% offline self-test: zero GPU, zero gpuq, zero /dev/kfd."""
    tmp = Path(tempfile.mkdtemp(prefix="resident_selftest_", dir=str(FAST_LAB)))
    sock = tmp / "test.sock"
    stop_daemon = None
    created_pause = False
    try:
        # --- Fake sysfs trees ------------------------------------------------
        def make_sysfs(root: Path, temp_mc: int, ue: int = 0, de: int = 0):
            dev = root / "card1" / "device"
            (dev / "hwmon" / "hwmon0").mkdir(parents=True, exist_ok=True)
            (dev / "ras").mkdir(parents=True, exist_ok=True)
            (dev / "hwmon" / "hwmon0" / "temp3_input").write_text(f"{temp_mc}\n")
            (dev / "ras" / "umc_err_count").write_text(f"ue: {ue}\nde: {de}\n")
            return root

        sys_ok = make_sysfs(tmp / "sys_ok", 45000, 0, 0)
        sys_hot = make_sysfs(tmp / "sys_hot", 76000, 0, 0)
        sys_ue = make_sysfs(tmp / "sys_ue", 45000, 1, 0)

        ok_h, info_h = check_card_health(0, sysfs_root=str(sys_ok))
        assert ok_h and info_h["tmem_c"] == 45, f"healthy sysfs failed: {info_h}"
        ok_hot, info_hot = check_card_health(0, sysfs_root=str(sys_hot))
        assert (not ok_hot) and ">= 75C" in info_hot["error"], f"hot sysfs not refused: {info_hot}"
        ok_b, info_b = check_card_health(0, sysfs_root=str(sys_ue))
        assert (not ok_b) and "RAS" in info_b["error"], f"UE sysfs not refused: {info_b}"
        old_sysroot = os.environ.get("VJ_THERMAL_SYSFS_ROOT")
        try:
            os.environ["VJ_THERMAL_SYSFS_ROOT"] = str(sys_hot)
            ok_env, info_env = check_card_health(0)
            assert (not ok_env) and ">= 75C" in info_env["error"], \
                f"VJ_THERMAL_SYSFS_ROOT override not honored: {info_env}"
        finally:
            if old_sysroot is None:
                os.environ.pop("VJ_THERMAL_SYSFS_ROOT", None)
            else:
                os.environ["VJ_THERMAL_SYSFS_ROOT"] = old_sysroot
        print("[self-test] PASS thermal/RAS guard (TMem>=75C, UE, VJ_THERMAL_SYSFS_ROOT)")

        # --- Fail-closed strict gate rejection -------------------------------
        bad_hsaco = tmp / "bad.hsaco"
        bad_hsaco.write_bytes(b"not an ELF hsaco\n")
        dummy_eval = {
            "cmd": "eval", "hsaco": str(bad_hsaco), "kernel": "bad_kernel",
            "shape": "vec", "grid_x": 1, "wg_x": 64, "iters": 1, "warmup": 0,
        }
        d_gate = ResidentDaemon(
            tmp / "gate.sock", offline_mode=True,
            pause_file=tmp / "no_pause_gate", sysfs_root=str(sys_ok),
            max_evals=8, idle_timeout=30,
        )
        r_bad = d_gate.handle_request(dummy_eval)
        assert (not r_bad.get("ok")) and r_bad.get("stage") == "strict_gate", (
            f"invalid hsaco was not rejected fail-closed: {r_bad}")
        assert d_gate.worker is None, "gate-failed eval must not start a worker"

        # Banned inline-asm source must also be rejected fail-closed by the gate.
        bad_hip = tmp / "bad.hip"
        bad_hip.write_text(
            '#include <hip/hip_runtime.h>\n'
            'extern "C" __global__ void bad_k(float* x) {\n'
            '  asm volatile("buffer_load_dword v0, off, s[0:3], 0\\ns_waitcnt vmcnt(1)" ::: "memory");\n'
            '  x[threadIdx.x] = 1.0f;\n'
            '}\n'
        )
        real_hsaco = REPO / "build-gpu/hsaco/vj_ds41_verify_dense_v3.hsaco"
        gate_target = real_hsaco if real_hsaco.exists() else bad_hsaco
        ok_asm, info_asm = d_gate.run_strict_gate(
            {"hsaco": str(gate_target), "max_vgpr": 40, "src": str(bad_hip)})
        assert not ok_asm and info_asm.get("stage") == "strict_gate", (
            f"banned asm not rejected: {info_asm}")
        if real_hsaco.exists():
            assert "BANNED" in info_asm.get("output", ""), \
                f"expected BANNED inline-asm diagnostic: {info_asm.get('output', '')[-500:]}"
        print("[self-test] PASS strict gate fail-closed (invalid hsaco + banned inline asm)")

        # --- PAUSE_EVALD check ----------------------------------------------
        assert PAUSE_FILE.name == "PAUSE_EVALD"
        preexisted = PAUSE_FILE.exists()
        if not preexisted:
            PAUSE_FILE.write_text("selftest\n")
            created_pause = True
        try:
            d_pause = ResidentDaemon(
                tmp / "pause.sock", offline_mode=True,
                pause_file=PAUSE_FILE, sysfs_root=str(sys_ok),
                max_evals=8, idle_timeout=30,
            )
            paused, reason = d_pause.check_paused()
            assert paused and reason == "PAUSE_EVALD", f"PAUSE_EVALD not honored: {paused} {reason}"
            r_p = d_pause.handle_request({"cmd": "ping"})
            assert r_p["ok"] and r_p["paused"] is True, f"ping did not report paused: {r_p}"
            ok_file = tmp / "dummy.hsaco"
            ok_file.write_bytes(b"x")
            r_pe = d_pause.handle_request({
                "cmd": "eval", "hsaco": str(ok_file), "kernel": "k", "shape": "vec",
            })
            assert (not r_pe["ok"]) and r_pe.get("paused") is True and r_pe.get("stage") == "paused", (
                f"PAUSE_EVALD did not block eval: {r_pe}")
            assert d_pause.worker is None
        finally:
            if created_pause:
                try:
                    PAUSE_FILE.unlink()
                except OSError:
                    pass
                created_pause = False

        # 3-card gpuq lease auto-pause (injected, no real gpuq call).
        d_three = ResidentDaemon(
            tmp / "three.sock", offline_mode=True,
            pause_file=tmp / "no_pause_three", sysfs_root=str(sys_ok),
            gpuq_state_fn=lambda: ("managed", {0, 1, 2}, True),
        )
        paused3, reason3 = d_three.check_paused()
        assert paused3 and "3-card" in reason3, f"3-card lease not paused: {paused3} {reason3}"
        print("[self-test] PASS PAUSE_EVALD and 3-card gpuq lease auto-pause")

        # --- Thermal guard inside handler (gate mocked pass, worker forbidden)
        d_hot = ResidentDaemon(
            tmp / "hot.sock", offline_mode=True,
            pause_file=tmp / "no_pause_hot", sysfs_root=str(sys_hot),
        )
        d_hot.run_strict_gate = lambda req, hsaco_override=None: (True, {"mock": True})
        mock_hsaco = tmp / "ok.hsaco"
        mock_hsaco.write_bytes(b"ok")
        r_hot = d_hot.handle_request({
            "cmd": "eval", "hsaco": str(mock_hsaco), "kernel": "k",
            "shape": "vec", "card": 0,
        })
        assert (not r_hot["ok"]) and r_hot.get("stage") == "thermal_ras_guard", (
            f"thermal guard not enforced in handler: {r_hot}")
        assert d_hot.worker is None, "thermal-refused eval must not start worker"
        print("[self-test] PASS handler refuses eval before worker on TMem>=75C")

        # --- rocpd SQLite parser --------------------------------------------
        fake_db = tmp / "pmc_results.db"
        con = sqlite3.connect(str(fake_db))
        con.execute("CREATE TABLE rocpd_info_pmc_x (id INTEGER, name TEXT)")
        con.execute("CREATE TABLE rocpd_pmc_event_x (id INTEGER, pmc_id INTEGER, value REAL)")
        con.executemany("INSERT INTO rocpd_info_pmc_x VALUES (?,?)", [
            (1, "SQ_WAVES"), (2, "SQ_LDS_BANK_CONFLICT"), (3, "TCC_HIT"), (4, "TCC_MISS")])
        con.executemany("INSERT INTO rocpd_pmc_event_x VALUES (?,?,?)", [
            (1, 1, 240.0), (2, 1, 60.0), (3, 2, 12.0),
            (4, 3, 100.0), (5, 4, 25.0)])
        con.commit()
        con.close()
        pmcs = parse_rocpd_pmcs(fake_db)
        assert pmcs.get("SQ_WAVES") == 300.0, f"rocpd SQ_WAVES parse wrong: {pmcs}"
        assert pmcs.get("SQ_LDS_BANK_CONFLICT") == 12.0, f"rocpd LDS parse wrong: {pmcs}"
        assert pmcs.get("TCC_HIT") == 100.0 and pmcs.get("TCC_MISS") == 25.0, pmcs
        print("[self-test] PASS rocpd results.db SQLite parser")

        # --- Protocol + top_survivor_pmc gating over Unix socket -------------
        class FakeWorker:
            def __init__(self, card):
                self.card = card
                self.eval_count = 0
                self.last_used = time.monotonic()
                self.started_at = time.monotonic()
                self.proc = None
                self.logf = None
                self.outbuf = bytearray()
                self.closed = False
                self.fake_handler = self._handle

            @property
            def alive(self):
                return not self.closed

            def log_tail(self, limit=1200):
                return ""

            def _handle(self, req):
                self.eval_count += 1
                return {
                    "ok": True,
                    "us": 10.5,
                    "gbs": 512.25,
                    "max_abs_err": 0.0,
                    "eval_count": self.eval_count,
                    "echo_hsaco": req.get("hsaco"),
                }

        pmc_calls = []

        def fake_pmc(card, fwd_req):
            pmc_calls.append((card, dict(fwd_req)))
            return {"ok": True, "pmcs": {"SQ_WAVES": 123.0, "TCC_HIT": 90.0, "TCC_MISS": 10.0}, "wall_s": 0.2}

        d = ResidentDaemon(
            sock, offline_mode=True, pause_file=tmp / "no_pause_proto",
            sysfs_root=str(sys_ok), max_evals=64, idle_timeout=60,
            worker_factory=lambda card: FakeWorker(card),
        )
        d.run_strict_gate = lambda req, hsaco_override=None: (True, {"mock": True})
        d.run_top_survivor_pmc = fake_pmc
        stop_daemon = d
        th = threading.Thread(target=d.serve, daemon=True)
        th.start()
        for _ in range(100):
            if sock.exists():
                break
            time.sleep(0.02)
        assert sock.exists(), "daemon socket did not appear"

        def rpc_raw(payload: bytes):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
                c.settimeout(5)
                c.connect(str(sock))
                c.sendall(payload)
                buf = b""
                while not buf.endswith(b"\n"):
                    ch = c.recv(65536)
                    if not ch:
                        break
                    buf += ch
                return json.loads(buf.decode("utf-8"))

        def rpc(obj):
            return rpc_raw((json.dumps(obj) + "\n").encode("utf-8"))

        r = rpc({"cmd": "ping"})
        assert r["ok"] and r["pong"] and r["tmem_stop_c"] == 75 and not r["paused"], r
        r_badjson = rpc_raw(b"{not-json\n")
        assert (not r_badjson["ok"]) and r_badjson.get("stage") == "protocol", r_badjson
        r_unknown = rpc({"cmd": "no_such_cmd"})
        assert (not r_unknown["ok"]) and r_unknown.get("stage") == "protocol", r_unknown

        ok_hsaco = tmp / "mock_ok.hsaco"
        ok_hsaco.write_bytes(b"mock")
        eval_req = {
            "cmd": "eval", "hsaco": str(ok_hsaco), "kernel": "k", "shape": "vec",
            "grid_x": 1, "wg_x": 64, "iters": 1, "warmup": 0,
        }
        r_e = rpc(eval_req)
        assert r_e["ok"] and r_e["us"] == 10.5 and r_e["gbs"] == 512.25 and "pmcs" not in r_e, r_e
        assert len(pmc_calls) == 0, "normal eval must never run PMC"
        r_pmc = rpc({**eval_req, "top_survivor_pmc": True})
        assert r_pmc["ok"] and r_pmc["pmc_ok"] and r_pmc["pmcs"].get("SQ_WAVES") == 123.0, r_pmc
        assert len(pmc_calls) == 1, "top_survivor_pmc should trigger exactly one PMC shot"
        assert "cmd" not in pmc_calls[0][1] or pmc_calls[0][1].get("cmd") == "eval", pmc_calls
        assert "top_survivor_pmc" not in pmc_calls[0][1], "PMC forward must strip supervisor keys"

        r_sd = rpc({"cmd": "shutdown"})
        assert r_sd["ok"] and r_sd["shutdown"], r_sd
        th.join(timeout=5)
        assert not sock.exists(), "socket not cleaned up"
        stop_daemon = None
        print("[self-test] PASS protocol parsing, forwarding, top_survivor_pmc gating, shutdown")
        print("[resident_benchd --self-test] ALL OFFLINE CHECKS PASSED (zero GPU touched)")
    finally:
        if created_pause:
            try:
                PAUSE_FILE.unlink()
            except OSError:
                pass
        if stop_daemon is not None:
            try:
                stop_daemon.stop_event.set()
                stop_daemon.stop_worker()
            except Exception:
                pass
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Resident .hsaco bench supervisor")
    ap.add_argument("--socket", default=str(DEFAULT_SOCK))
    ap.add_argument("--bench-bin", default=str(DEFAULT_BENCH))
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--card", default="0", help="default preferred card (requests may override)")
    ap.add_argument("--max-evals", type=int, default=64)
    ap.add_argument("--idle-timeout", type=int, default=180)
    ap.add_argument("--max-sec", type=int, default=240)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--request-timeout", type=float, default=120.0)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    daemon = ResidentDaemon(
        sock_path=Path(args.socket),
        bench_bin=args.bench_bin,
        snapshot=args.snapshot,
        max_evals=args.max_evals,
        idle_timeout=args.idle_timeout,
        max_sec=args.max_sec,
        slots=args.slots,
        request_timeout=args.request_timeout,
    )
    daemon.serve()


if __name__ == "__main__":
    main()
