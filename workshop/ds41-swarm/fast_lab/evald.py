#!/usr/bin/env python3
"""Piece #3 of the 100x Fast Loop: gpuq-aware, fail-closed Card 0/1/2 microbench RPC daemon.

Mechanically enforces tools/vj_strict_gate.py BEFORE any .hsaco touches silicon.
Auto-pauses cleanly whenever a 3-card 40L socket lease is active (or PAUSE_EVALD exists).
Supports up to 3 concurrent single-card screenings (Cards 0, 1, 2) when 3-card mode is idle.
Thermal/RAS hard stop aligned with permanent rig policy: TMem < 75 C, 0 UE, 0 DE.
"""
import argparse
import glob
import json
import os
import re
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

REPO = Path(os.environ.get("VJ_REPO", "/srv/dev-bulk/vj-ds41-swarm/repo"))
FAST_LAB = Path(os.environ.get("VJ_FAST_LAB", str(Path(__file__).resolve().parent)))
DEFAULT_SOCK = FAST_LAB / "evald.sock"
PAUSE_FILE = FAST_LAB / "PAUSE_EVALD"
COMPILE_SH = FAST_LAB / "compile_hsaco.sh"
STRICT_GATE = REPO / "tools/vj_strict_gate.py"
TMEM_STOP_C = 75


def check_card_health(card_idx: int, sysfs_root: str = "/sys/class/drm"):
    """Physical gpuq card 0,1,2 map to sysfs card1,card2,card3 (card0/NVIDIA or drm offset)."""
    # Detect MI50 cards by vendor 0x1002 + device 0x66a1 (or fallback card{idx+1})
    drm_cards = sorted(glob.glob(f"{sysfs_root}/card[0-9]/device/vendor"))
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
        dev_dir = Path(sysfs_root) / f"card{card_idx + 1}" / "device"

    t_files = glob.glob(str(dev_dir / "hwmon/hwmon*/temp3_input"))
    if not t_files:
        return False, {"error": f"missing temp3_input under {dev_dir}"}
    try:
        tmem_c = int(Path(t_files[0]).read_text().strip()) // 1000
    except Exception as e:
        return False, {"error": f"cannot read TMem: {e}"}

    ue, de = 0, 0
    ras = dev_dir / "ras/umc_err_count"
    if ras.exists():
        txt = ras.read_text()
        m_ue = re.search(r"ue:\s*(\d+)", txt)
        m_de = re.search(r"de:\s*(\d+)", txt)
        ue = int(m_ue.group(1)) if m_ue else 99
        de = int(m_de.group(1)) if m_de else 99

    info = {"tmem_c": tmem_c, "ue": ue, "de": de, "dev_dir": str(dev_dir)}
    if tmem_c >= TMEM_STOP_C:
        return False, {**info, "error": f"card {card_idx} TMem={tmem_c}C >= {TMEM_STOP_C}C"}
    if ue != 0 or de != 0:
        return False, {**info, "error": f"card {card_idx} RAS ue={ue} de={de}"}
    return True, info


def gpuq_state():
    """Return (mode, busy_cards_set, three_card_active_bool)."""
    env = dict(os.environ, HOME="$HOME")
    try:
        p = subprocess.run(["gpuq", "status"], capture_output=True, text=True, timeout=5, env=env)
        if p.returncode != 0:
            return "unknown", {0, 1, 2}, True
        st = json.loads(p.stdout)
    except Exception:
        return "unknown", {0, 1, 2}, True
    mode = st.get("mode", "unknown")
    jobs = st.get("jobs", [])
    busy = set()
    three_card = False
    for j in jobs:
        cards = j.get("cards", [])
        for c in cards:
            busy.add(int(c))
        if len(cards) >= 3:
            three_card = True
    return mode, busy, three_card


def parse_gate_output(txt: str):
    out = {}
    for line in txt.splitlines():
        m = re.match(
            r"^(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(PASS\S*|FAIL\S*)",
            line.strip(),
        )
        if m:
            out.setdefault("kernels", []).append(
                {
                    "name": m.group(1),
                    "vgpr": int(m.group(2)),
                    "sgpr": int(m.group(3)),
                    "lds": int(m.group(4)),
                    "scratch": int(m.group(5)),
                    "text": int(m.group(6)),
                    "status": m.group(10),
                }
            )
        ma = re.match(
            r"^(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+(OK|FAIL)\s+(\d+)\s+(\S+)",
            line.strip(),
        )
        if ma:
            out.setdefault("isa_audit", []).append(
                {
                    "name": ma.group(1),
                    "x4_per_wait": float(ma.group(6)),
                    "hazards": int(ma.group(11)),
                    "status": ma.group(12),
                }
            )
    return out


def parse_bench_output(txt: str):
    res = {}
    m_us = re.findall(r"(\w+)=([\d.]+)\s*us", txt)
    if m_us:
        res["timings_us"] = {k: float(v) for k, v in m_us}
    m_gbs = re.search(r"([\d.]+)\s*GB/s", txt)
    if m_gbs:
        res["gbs"] = float(m_gbs.group(1))
    m_sp = re.search(r"speedup=([\d.]+)x", txt)
    if m_sp:
        res["speedup"] = float(m_sp.group(1))
    m_err = re.search(r"max_abs_err=([0-9eE.+\-]+)", txt)
    if m_err:
        res["max_abs_err"] = float(m_err.group(1))
    m_par = re.search(r"parity=(\S+)", txt)
    if m_par:
        res["parity"] = m_par.group(1)
    return res


def parse_rocpd_pmcs(db_path: Path):
    pmcs = {}
    if not db_path.exists():
        return pmcs
    try:
        con = sqlite3.connect(str(db_path))
        cur = con.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        # Extract aggregate sums per counter name across rocprofv3 rocpd schema
        for t in tables:
            if "pmc" in t.lower() or "counter" in t.lower():
                cols = [r[1] for r in cur.execute(f"PRAGMA table_info({t})")]
                if "name" in cols and "value" in cols:
                    for name, val in cur.execute(f"SELECT name, AVG(value) FROM {t} GROUP BY name"):
                        if name in ("SQ_WAVES", "SQ_LDS_BANK_CONFLICT", "TCC_HIT", "TCC_MISS"):
                            pmcs[name] = round(float(val), 2)
        con.close()
    except Exception:
        pass
    return pmcs


class EvalDaemon:
    def __init__(self, sock_path: Path, idle_timeout: int = 1800, wait_timeout: int = 120):
        self.sock_path = sock_path
        self.idle_timeout = idle_timeout
        self.wait_timeout = wait_timeout
        self.card_locks = {0: threading.Lock(), 1: threading.Lock(), 2: threading.Lock()}
        self.stop_event = threading.Event()
        self.last_activity = time.monotonic()

    def run_gate(self, req: dict):
        hip = req.get("hip")
        hsaco = req.get("hsaco")
        max_vgpr = int(req.get("max_vgpr", 40))
        kernarg_map = req.get("kernarg_map")
        hipcc_flags = req.get("hipcc_flags", [])

        if hip:
            if not hsaco:
                hsaco = str(Path(hip).with_suffix(".hsaco"))
            cmd = [str(COMPILE_SH), hip, hsaco, "--max-vgpr", str(max_vgpr)]
            if kernarg_map:
                cmd += ["--kernarg-map", kernarg_map]
            if hipcc_flags:
                cmd += ["--"] + list(hipcc_flags)
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            combined = p.stdout + "\n" + p.stderr
            if p.returncode != 0:
                return False, hsaco, {"stage": "compile_or_strict_gate", "rc": p.returncode, "output": combined[-2000:]}
            return True, hsaco, parse_gate_output(combined)

        if not hsaco or not Path(hsaco).exists():
            return False, hsaco, {"stage": "strict_gate", "error": f"missing hsaco: {hsaco}"}
        # 1. Hard fail-closed strict gate (never combine with --audit!)
        cmd = ["python3", str(STRICT_GATE), "--max-vgpr", str(max_vgpr)]
        if kernarg_map:
            cmd += ["--kernarg-map", kernarg_map]
        cmd.append(hsaco)
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        combined = p.stdout + "\n" + p.stderr
        if p.returncode != 0:
            return False, hsaco, {"stage": "strict_gate", "rc": p.returncode, "output": combined[-2000:]}
        # 2. Diagnostic ISA audit
        pa = subprocess.run(["python3", str(STRICT_GATE), "--max-vgpr", str(max_vgpr), "--audit", hsaco],
                            capture_output=True, text=True, timeout=60)
        return True, hsaco, parse_gate_output(combined + "\n" + pa.stdout + "\n" + pa.stderr)

    def acquire_card(self, requested):
        deadline = time.monotonic() + self.wait_timeout
        candidates = [0, 1, 2] if requested == "auto" else [int(requested)]
        while time.monotonic() < deadline and not self.stop_event.is_set():
            if PAUSE_FILE.exists():
                time.sleep(1.0)
                continue
            mode, busy, three_card = gpuq_state()
            if mode != "managed" or three_card:
                time.sleep(1.0)
                continue
            for c in candidates:
                if c in busy:
                    continue
                if self.card_locks[c].acquire(blocking=False):
                    return c
            time.sleep(0.5)
        return None

    def handle_request(self, req: dict) -> dict:
        self.last_activity = time.monotonic()
        cmd = req.get("cmd", "eval")
        if cmd == "ping":
            return {"ok": True, "paused": PAUSE_FILE.exists(), "tmem_stop_c": TMEM_STOP_C}
        if cmd == "shutdown":
            self.stop_event.set()
            return {"ok": True, "shutdown": True}

        # Step 1: ALWAYS run strict offline gate BEFORE touching silicon
        ok, hsaco, gate_info = self.run_gate(req)
        if not ok:
            return {"ok": False, "hsaco": hsaco, **gate_info}
        if req.get("gate_only", False):
            return {"ok": True, "stage": "gate_only", "hsaco": hsaco, "gate": gate_info}

        bench_bin = req.get("bench_bin")
        if not bench_bin or not Path(bench_bin).exists():
            return {"ok": False, "stage": "bench_args", "error": f"missing bench_bin: {bench_bin}"}

        card = self.acquire_card(req.get("card", "auto"))
        if card is None:
            return {"ok": False, "stage": "gpuq_paused_or_busy", "error": "cards busy or PAUSE_EVALD active"}

        try:
            healthy, health = check_card_health(card)
            if not healthy:
                return {"ok": False, "stage": "thermal_ras_guard", "card": card, **health}

            env = dict(os.environ, HOME="$HOME", VJ_ALLOW_GPU="1")
            for k, v in req.get("bench_env", {}).items():
                env[str(k)] = str(v)

            bench_args = [str(a).replace("{hsaco}", str(hsaco or "")) for a in req.get("bench_args", [])]
            pmc = bool(req.get("pmc", False))
            tmpdir = None
            try:
                if pmc:
                    tmpdir = Path(tempfile.mkdtemp(prefix="evald_pmc_", dir=str(FAST_LAB)))
                    run_cmd = [
                        "gpuq", "run", "--cards", str(card), "--max-sec", "45", "--",
                        "rocprofv3", "--pmc", "SQ_WAVES", "SQ_LDS_BANK_CONFLICT", "TCC_HIT", "TCC_MISS",
                        "--output-format", "rocpd", "-d", str(tmpdir), "-o", "pmc",
                        "--", bench_bin, *bench_args,
                    ]
                else:
                    run_cmd = ["gpuq", "run", "--cards", str(card), "--max-sec", "30", "--", bench_bin, *bench_args]

                t0 = time.monotonic()
                p = subprocess.run(run_cmd, capture_output=True, text=True, timeout=60, env=env)
                wall_s = round(time.monotonic() - t0, 3)
                out = (p.stdout + "\n" + p.stderr).strip()
                parsed = parse_bench_output(out)
                pmcs = {}
                if pmc and tmpdir:
                    dbs = list(tmpdir.glob("*_results.db"))
                    if dbs:
                        pmcs = parse_rocpd_pmcs(dbs[0])
                # KernelPro semantic bottleneck diagnosis before any LLM sees raw counters
                sem_diag = []
                try:
                    sys.path.insert(0, str(FAST_LAB))
                    import semantic_diag as _sd
                    ks = (gate_info.get("gate") or {}).get("kernels") or []
                    ia = (gate_info.get("gate") or {}).get("isa_audit") or []
                    us_vals = list((parsed.get("timings_us") or {}).values())
                    sem_diag = _sd.diagnose_bottlenecks({
                        "vgpr": max((k.get("vgpr", 0) for k in ks), default=0),
                        "lds": max((k.get("lds", 0) for k in ks), default=0),
                        "text": max((k.get("text", 0) for k in ks), default=0),
                        "scratch": max((k.get("scratch", 0) for k in ks), default=0),
                        "x4_per_wait": max((a.get("x4_per_wait", 0.0) for a in ia), default=0.0),
                        "us": us_vals[-1] if us_vals else None,
                        "gbs": parsed.get("gbs"),
                        "pmcs": pmcs,
                    })
                except Exception:
                    sem_diag = []
                return {
                    "ok": p.returncode == 0,
                    "rc": p.returncode,
                    "card": card,
                    "wall_s": wall_s,
                    "hsaco": hsaco,
                    "health": health,
                    "gate": gate_info,
                    "metrics": parsed,
                    "pmcs": pmcs,
                    "semantic_diag": sem_diag,
                    "tail": out[-1500:],
                }
            finally:
                if tmpdir:
                    shutil.rmtree(tmpdir, ignore_errors=True)
        finally:
            self.card_locks[card].release()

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
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                if not data:
                    return
                try:
                    req = json.loads(data.decode("utf-8"))
                    resp = self.handle_request(req)
                except Exception as e:
                    resp = {"ok": False, "stage": "protocol", "error": str(e)}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

        try:
            while not self.stop_event.is_set():
                if time.monotonic() - self.last_activity > self.idle_timeout:
                    break
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                threading.Thread(target=handle_conn, args=(conn,), daemon=True).start()
        finally:
            srv.close()
            if self.sock_path.exists():
                self.sock_path.unlink()


def run_self_test():
    """100% offline self-test (ZERO GPU touch)."""
    tmp = Path(tempfile.mkdtemp(prefix="evald_selftest_", dir=str(FAST_LAB)))
    sock = tmp / "test.sock"
    try:
        # 1. Start daemon in background thread
        d = EvalDaemon(sock, idle_timeout=60, wait_timeout=2)
        th = threading.Thread(target=d.serve, daemon=True)
        th.start()
        for _ in range(50):
            if sock.exists():
                break
            time.sleep(0.05)

        def rpc(obj):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
                c.connect(str(sock))
                c.sendall((json.dumps(obj) + "\n").encode("utf-8"))
                buf = b""
                while not buf.endswith(b"\n"):
                    ch = c.recv(65536)
                    if not ch:
                        break
                    buf += ch
                return json.loads(buf.decode("utf-8"))

        # Test A: ping
        r = rpc({"cmd": "ping"})
        assert r["ok"] and r["tmem_stop_c"] == 75, f"ping failed: {r}"

        # Test B: fail-closed rejection of illegal raw inline-asm buffer_load
        bad_hip = tmp / "bad.hip"
        bad_hip.write_text(
            '#include <hip/hip_runtime.h>\n'
            'extern "C" __global__ void bad_k(float* x) {\n'
            '  int i = threadIdx.x;\n'
            '  asm volatile("buffer_load_dword v0, off, s[0:3], 0\\ns_waitcnt vmcnt(1)" ::: "memory");\n'
            '  x[i] = 1.0f;\n'
            '}\n'
        )
        r_bad = rpc({"cmd": "eval", "hip": str(bad_hip), "hsaco": str(tmp / "bad.hsaco"), "gate_only": True})
        assert not r_bad["ok"] and "strict_gate" in r_bad.get("stage", ""), f"bad hip was not rejected: {r_bad}"

        # Test C: gate_only PASS on a real repo .hsaco
        real_hsaco = REPO / "build-gpu/hsaco/vj_ds41_verify_ar_post_v5.hsaco"
        if real_hsaco.exists():
            r_ok = rpc({"cmd": "eval", "hsaco": str(real_hsaco), "max_vgpr": 40, "gate_only": True})
            assert r_ok["ok"], f"real hsaco gate_only failed: {r_ok}"

        # Test D: thermal trip refusal on fake sysfs (>= 75 C)
        fake_sys = tmp / "sysfs/card1/device"
        (fake_sys / "hwmon/hwmon0").mkdir(parents=True)
        (fake_sys / "ras").mkdir(parents=True)
        (fake_sys / "hwmon/hwmon0/temp3_input").write_text("76000\n")
        (fake_sys / "ras/umc_err_count").write_text("ue: 0\nde: 0\n")
        ok_t, info_t = check_card_health(0, sysfs_root=str(tmp / "sysfs"))
        assert not ok_t and "76C >= 75C" in info_t["error"], f"thermal guard failed: {info_t}"

        # Test E: clean shutdown
        r_sd = rpc({"cmd": "shutdown"})
        assert r_sd["ok"] and r_sd["shutdown"]
        th.join(timeout=5)
        assert not sock.exists(), "socket not cleaned up"
        print("[evald --self-test] ALL 5 OFFLINE CHECKS PASSED (zero GPU touched)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", default=str(DEFAULT_SOCK))
    ap.add_argument("--idle-timeout", type=int, default=1800)
    ap.add_argument("--wait-timeout", type=int, default=120)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    EvalDaemon(Path(args.socket), idle_timeout=args.idle_timeout, wait_timeout=args.wait_timeout).serve()


if __name__ == "__main__":
    main()
