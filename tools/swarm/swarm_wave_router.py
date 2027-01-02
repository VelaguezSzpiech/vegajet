#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Thin 3x MI50 wave-aware swarm router on http://127.0.0.1:8150/v1.

Fronts Qwen4 (:8090), HY4.1 Flash (:8100), and Mistral 5 Nano (:8137):
- Defaults every request to unrestricted reasoning_effort="max" (live-changeable via
  reasoning_effort, extra_body.thinking_budget, or X-Swarm-Effort with zero restart).
- Enforces measured active decode caps (HY4.1 1-2, Nano Fast 4 / Swarm 10, Qwen4 16).
- Enforces deterministic static prompt prefixes for hot KV prefix caches.
- Batches model waves with hysteresis and clean SIGINT handoff (q4_park / Nano cache)
  when --auto-switch is enabled; never kills a foreign server it did not start.
"""
import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import workload
from launch_profiles import QWEN4_PROFILES, qwen4_matches
from effort import canonicalize_messages, normalize_effort, translate_payload

def bin_path(name):
    found = shutil.which(name)
    if found:
        return found
    for cand in (
        Path(os.environ.get("VEGAJET_BIN", "")) / name,
        Path.home() / ".local" / "bin" / name,
        Path(__file__).resolve().parent / (name.replace("-", "_") + ".py"),
    ):
        if cand.is_file():
            return str(cand)
    return name


BACKENDS = {
    "qwen4": {
        "port": 8090,
        "model_id": "qwen4-35b-a3b",
        "aliases": ("qwen4", "qwen4-35b-a3b", "q4", "qwen4-250k", "qwen4-118k"),
        "health_path": "/v1/models",
        "default_cap": 16,
        "max_cap": 20,
        "max_ctx": 262144,
        "reload_sec_est": 68.0,
        "wave_min_sec": 600.0,  # 10 min MEWD (<= ~10% tax on 68 s reload)
        "launch": [bin_path("vegajet-qwen4"), "--effort", "xhigh", "--park-gb", "8", "--hours", "0.5", "--wait", "30"],
        "subprofiles": {
            name: [bin_path("vegajet-qwen4"), "--ctx", str(p["ctx"]), "--chats", str(p["chats"]),
                   "--effort", p["reasoning_effort"], "--park-gb", str(p["park_gb"]), "--hours", "0.5", "--wait", "30"]
            for name, p in QWEN4_PROFILES.items()
        },
    },
    "hy41": {
        "port": 8100,
        "model_id": "hy4.1-flash",
        "aliases": ("hy41", "hy4.1-flash", "hy41-flash", "hy41-solo", "hy41-c1", "hy41-c2", "hy41-c3", "hy41-c4"),
        "health_path": "/health",
        "default_cap": 2,
        "max_cap": 4,
        "max_ctx": 1048576,
        "reload_sec_est": 55.0,
        "wave_min_sec": 480.0,  # 8 min MEWD (<= ~10% tax on 55 s reload)
        "launch": [bin_path("hy41-c2")],
        "subprofiles": {
            "hy41-solo": [bin_path("hy41-solo")],
            "hy41-c1": [bin_path("hy41-c1")],
            "hy41-c2": [bin_path("hy41-c2")],
            "hy41-c3": [bin_path("hy41-c3")],
            "hy41-c4": [bin_path("hy41-c4")],
        },
    },
    "nano": {
        "port": 8137,
        "model_id": "mistral-5-nano",
        "aliases": ("nano", "mistral-5-nano", "mistral-nano", "nano-fast", "nano-swarm"),
        "health_path": "/v1/models",
        "default_cap": 4,
        "max_cap": 10,
        "max_ctx": 1048576,
        "reload_sec_est": 111.0,
        "wave_min_sec": 1020.0,  # 17 min MEWD (<= ~10% tax on 111 s reload)
        "launch": [bin_path("nano-fast")],
        "subprofiles": {
            "nano-fast": [bin_path("nano-fast")],
            "nano-swarm": [bin_path("nano-swarm")],
        },
    },
    "ds41": {
        "port": 8110,
        "model_id": "ds41-iq1m",
        "aliases": ("ds41", "ds41-iq1m", "deepseek-iq1m"),
        "health_path": "/health",
        "default_cap": 1,
        "max_cap": 1,
        "max_ctx": 1048576,
        "reload_sec_est": 98.0,
        "wave_min_sec": 900.0,  # 15 min MEWD calibrated from measured 96.7 s NVMe load / 98.2 s wave switch
        "require_ram_preflight": True,
        "launch": [bin_path("vegajet-ds41-iq1m"), "--port", "8110", "--slots", "36", "--hours", "0.5", "--wait", "30"],
    },
}

ALIAS_MAP = {a: k for k, spec in BACKENDS.items() for a in spec["aliases"]}


def probe_backend(name, timeout=1.5):
    spec = BACKENDS[name]
    try:
        conn = http.client.HTTPConnection("127.0.0.1", spec["port"], timeout=timeout)
        conn.request("GET", spec["health_path"])
        resp = conn.getresponse()
        raw = resp.read(65536)
        conn.close()
        if resp.status != 200:
            return False, {}
        data = json.loads(raw)
        if name == "hy41" and data.get("status") != "ok":
            return False, data
        return True, data
    except Exception:
        return False, {}


def active_cap_for(name, health):
    return workload.capacity(name, health)


def check_ram_preflight(min_avail_gib=18.0):
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        info[k] = int(rest.strip().split()[0])
    avail_gib = info.get("MemAvailable", 0) / (1024 * 1024)
    vm_swap_kb = 0
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmSwap:"):
            vm_swap_kb = int(line.split()[1])
            break
    return (vm_swap_kb == 0 and avail_gib >= min_avail_gib), round(avail_gib, 2), vm_swap_kb


def subprofile_matches(target, subprofile, health):
    if not subprofile:
        return True
    if target == "nano":
        rows = health.get("data") or []
        prof = str((rows[0] if rows else {}).get("profile") or "")
        if subprofile == "nano-fast":
            return prof.startswith("fast")
        if subprofile == "nano-swarm":
            # Q8 is also a label on the short, shared-lane frontend. It is not
            # the independent packed bank expected by the swarm delegate.
            model = rows[0] if rows else {}
            return (prof in ("q8", "turbo") or prof.startswith("swarm")) and (
                model.get("independent") is True and model.get("lanes") == 10
                and model.get("context_length") == 250880
            )
    if target == "hy41":
        slots = int(health.get("slot_width") or health.get("active_slots") or 1)
        want = {"hy41-solo": 1, "hy41-c1": 1, "hy41-c2": 2, "hy41-c3": 3, "hy41-c4": 4}.get(subprofile)
        return True if want is None else (slots == want)
    if target == "qwen4":
        return qwen4_matches(subprofile, health)
    return True


class WaveManager:
    def __init__(self, auto_switch=False, wave_min_sec=None, nano_launcher="nano-fast"):
        self.auto_switch = auto_switch
        # None = use per-backend calibrated MEWD (HY4.1 8m, Qwen4 10m, Nano 17m)
        self.wave_min_override = wave_min_sec
        self.nano_launcher = nano_launcher
        self.lock = threading.RLock()
        self.sems = {k: threading.BoundedSemaphore(spec["max_cap"]) for k, spec in BACKENDS.items()}
        self.inflight = {k: 0 for k in BACKENDS}
        self.owned_name = None
        self.owned_proc = None
        self.last_switch_ts = 0.0
        self.last_reload_sec = None
        self.switches = []

    def min_hold_for(self, name):
        if self.wave_min_override is not None:
            return float(self.wave_min_override)
        return float(BACKENDS[name]["wave_min_sec"])

    def detect_live(self):
        # Sticky-first checks the 3 VRAM-resident tiers first; ds41 is checked last.
        for name in ("hy41", "nano", "qwen4", "ds41"):
            ok, info = probe_backend(name)
            if ok:
                return name, info
        return None, {}

    def choose_sticky(self, req_ctx=0, req_workers=1):
        """Sticky-first routing for model='auto': stays on VRAM-resident tiers; never auto-pulls ds41."""
        live, _ = self.detect_live()
        if live and live != "ds41":
            if live == "qwen4" and req_ctx > BACKENDS["qwen4"]["max_ctx"]:
                return "hy41"
            return live
        return "qwen4" if req_workers >= 5 else "hy41"

    def stop_owned(self):
        if self.owned_proc is None:
            return
        proc = self.owned_proc
        name = self.owned_name
        if proc.poll() is None:
            # Clean SIGINT allows Qwen4 q4_park.hpp and Nano cache flush before release.
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=30)
        self.owned_proc = None
        self.owned_name = None
        # Wait for both HTTP port close and gpuq VRAM drain before starting next wave.
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            ok, _ = probe_backend(name, timeout=0.5)
            if not ok:
                try:
                    q = json.loads(subprocess.run(
                        ["gpuq", "explain", "--cards", "0,1,2"],
                        capture_output=True, text=True, timeout=10,
                    ).stdout)
                    if q.get("result") == "preflight_passed":
                        break
                except Exception:
                    pass
            time.sleep(1.0)

    def ensure_ready(self, target, force_switch=False, subprofile=None):
        ok, info = probe_backend(target)
        if ok and subprofile_matches(target, subprofile, info):
            return info
        if not self.auto_switch:
            if ok and subprofile:
                raise RuntimeError(
                    f"Backend '{target}' is running a different sub-profile than requested '{subprofile}'. "
                    "Use matching launcher or run swarm-router --auto-switch."
                )
            raise RuntimeError(
                f"Backend '{target}' is not running on 127.0.0.1:{BACKENDS[target]['port']}. "
                f"Start it manually or run swarm-router --auto-switch."
            )
        with self.lock:
            ok, info = probe_backend(target)
            if ok and subprofile_matches(target, subprofile, info):
                return info
            live, _ = self.detect_live()
            if live and (live != target or not subprofile_matches(target, subprofile, info)):
                if live != self.owned_name:
                    raise RuntimeError(
                        f"Refusing to stop foreign server '{live}' on :{BACKENDS[live]['port']}. "
                        "Leave another session's server alone."
                    )
                hold = self.min_hold_for(live)
                elapsed = time.monotonic() - self.last_switch_ts
                if not force_switch and elapsed < hold:
                    left = int(hold - elapsed)
                    raise RuntimeError(
                        f"Wave '{live}' is sticky-held for {left}s more (MEWD={int(hold)}s to avoid "
                        f"{int(BACKENDS[target]['reload_sec_est'])}s reload tax). Batch escalations or send X-Swarm-Force-Switch: 1."
                    )
                if self.inflight[live] or workload.busy(live):
                    raise RuntimeError("Backend still serving requests; retry switch after drain")
                self.stop_owned()

            if BACKENDS[target].get("require_ram_preflight"):
                ram_ok, avail_gib, vm_swap_kb = check_ram_preflight()
                if not ram_ok:
                    raise RuntimeError(
                        f"Host RAM pre-flight refused '{target}': MemAvailable={avail_gib} GiB, VmSwap={vm_swap_kb} kB (need >=18 GiB, VmSwap=0)"
                    )

            sub_map = BACKENDS[target].get("subprofiles") or {}
            if subprofile and subprofile in sub_map:
                cmd = list(sub_map[subprofile])
            else:
                cmd = list(BACKENDS[target]["launch"])
                if target == "nano":
                    cmd = [bin_path(self.nano_launcher)]
            t0 = time.monotonic()
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
            )
            self.owned_proc = proc
            self.owned_name = target
            deadline = t0 + 360
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    self.owned_proc = None
                    self.owned_name = None
                    raise RuntimeError(f"Launcher for '{target}' exited with code {proc.returncode}")
                ok, info = probe_backend(target, timeout=2.0)
                if ok and not subprofile_matches(target, subprofile, info):
                    # Only stop the child created above. A listening port does
                    # not prove that the requested model shape actually loaded.
                    self.stop_owned()
                    raise RuntimeError(f"Launcher for '{target}' reported a different sub-profile than '{subprofile}'")
                if ok:
                    reload_s = round(time.monotonic() - t0, 2)
                    self.last_switch_ts = time.monotonic()
                    self.last_reload_sec = reload_s
                    self.switches.append({"to": target, "reload_sec": reload_s, "ts": int(time.time())})
                    print(f"[swarm-router] wave switched -> {target} in {reload_s:.2f}s", file=sys.stderr, flush=True)
                    return info
                time.sleep(1.0)
            self.stop_owned()
            raise RuntimeError(f"Timed out waiting for '{target}' to load")

    def status(self):
        states = {}
        for name, spec in BACKENDS.items():
            ok, info = probe_backend(name, timeout=1.0)
            states[name] = {
                "up": ok,
                "port": spec["port"],
                "model_id": spec["model_id"],
                "active_cap": active_cap_for(name, info) if ok else spec["default_cap"],
                "inflight": self.inflight[name],
                "owned": self.owned_name == name,
            }
        return {
            "status": "ok",
            "router": "swarm-wave-router",
            "default_effort": "max",
            "auto_switch": self.auto_switch,
            "last_reload_sec": self.last_reload_sec,
            "switches": self.switches[-10:],
            "backends": states,
        }


def make_handler(mgr):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def send_json(self, code, obj):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/metrics":
                return self.send_json(200, workload.report())
            if path == "/health":
                return self.send_json(200, mgr.status())
            if path == "/v1/models":
                data = []
                for name, spec in BACKENDS.items():
                    ok, _ = probe_backend(name, timeout=0.8)
                    data.append({
                        "id": spec["model_id"],
                        "object": "model",
                        "owned_by": "vegajet-swarm",
                        "ready": ok,
                        "reasoning_effort_default": "max",
                    })
                return self.send_json(200, {"object": "list", "data": data})
            self.send_json(404, {"error": {"message": "Not found"}})

        def do_POST(self):
            path = self.path.split("?")[0]
            if path not in ("/v1/chat/completions", "/v1/completions"):
                return self.send_json(404, {"error": {"message": "Not found"}})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 < n <= (32 << 20):
                    return self.send_json(400, {"error": {"message": "Invalid Content-Length"}})
                req = json.loads(self.rfile.read(n))
                if not isinstance(req, dict):
                    return self.send_json(400, {"error": {"message": "Expected JSON object"}})
                model_req = str(req.get("model") or "").strip().lower()
                req_ctx = int(self.headers.get("X-Swarm-Context") or 0)
                req_workers = int(self.headers.get("X-Swarm-Workers") or 1)
                subprofile = (self.headers.get("X-Swarm-Profile") or "").strip().lower() or None
                if not subprofile and any(model_req in spec.get("subprofiles",{}) for spec in BACKENDS.values()):
                    subprofile = model_req
                force_switch = (self.headers.get("X-Swarm-Force-Switch") or "").strip() in ("1", "true", "yes")
                if not model_req or model_req == "auto":
                    target = ALIAS_MAP.get(subprofile) or mgr.choose_sticky(req_ctx=req_ctx, req_workers=req_workers)
                else:
                    target = ALIAS_MAP.get(model_req)
                    if not target:
                        return self.send_json(400, {"error": {"message": f"Unknown model {model_req!r}"}})
                if subprofile and subprofile not in BACKENDS[target].get("subprofiles",{}):
                    raise ValueError("Invalid profile for requested backend")
                eff_hdr = self.headers.get("X-Swarm-Effort")
                eff = normalize_effort(eff_hdr or req.get("reasoning_effort"), default="max")
                if "messages" in req:
                    req["messages"] = canonicalize_messages(req["messages"])
                forwarded = translate_payload(target, req, effort=eff)
                forwarded["model"] = BACKENDS[target]["model_id"]
                with mgr.lock:
                    if target=="nano" and not subprofile and req_workers>4 and not probe_backend("nano")[0]:
                        subprofile="nano-swarm"
                    info = mgr.ensure_ready(target, force_switch=force_switch, subprofile=subprofile)
                    cap = active_cap_for(target, info)
                    mgr.inflight[target] += 1
            except (TypeError, ValueError, RuntimeError) as exc:
                return self.send_json(503 if isinstance(exc, RuntimeError) else 400, {"error": {"message": str(exc)}})
            try:
                with workload.admission(target,cap,forwarded) as sample:
                    self.forward(path,target,forwarded,eff,sample)
            finally:
                with mgr.lock:
                    mgr.inflight[target] -= 1

        def forward(self,path,target,forwarded,eff,sample):
            body = json.dumps(forwarded, ensure_ascii=False).encode("utf-8")
            conn = http.client.HTTPConnection("127.0.0.1", BACKENDS[target]["port"], timeout=1800)
            try:
                conn.request("POST", path, body, {"Content-Type": "application/json", "X-Swarm-Effort": eff})
                resp = conn.getresponse()
                sample["status"] = resp.status
                self.send_response(resp.status)
                self.send_header("X-Swarm-Queue-Ms", "%.3f" % sample["queue_ms"])
                ct = resp.getheader("Content-Type", "application/json")
                self.send_header("Content-Type", ct)
                self.send_header("X-Swarm-Backend", target)
                self.send_header("X-Swarm-Effort", eff)
                if "text/event-stream" in ct:
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.close_connection = True
                    self.end_headers()
                    pending = b""
                    while True:
                        chunk = resp.read1(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        lines = (pending+chunk).split(b"\n")
                        pending = lines.pop()[-65536:]
                        for line in lines:
                            if not line.startswith(b"data:") or not (b'"usage"' in line or b'"timings"' in line):
                                continue
                            try:
                                event = json.loads(line[5:])
                            except ValueError:
                                continue
                            if isinstance(event,dict):
                                for key in ("usage","timings"):
                                    if isinstance(event.get(key),dict):
                                        sample.setdefault("response",{})[key]=event[key]
                else:
                    raw = resp.read(32 << 20)
                    try:
                        data = json.loads(raw)
                        if isinstance(data,dict):
                            sample["response"] = data
                    except ValueError:
                        pass
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
            except (OSError, http.client.HTTPException) as exc:
                if "status" in sample:
                    self.close_connection = True
                    return
                self.send_json(502, {"error": {"message": f"Upstream {target} error: {exc}"}})
            finally:
                conn.close()

    return Handler


def main(argv=None):
    p = argparse.ArgumentParser(prog="swarm-router", description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8150)
    p.add_argument("--auto-switch", action="store_true", help="launch/switch owned model waves via gpuq")
    p.add_argument("--wave-min-sec", type=float, default=None, help="override calibrated MEWD (default: HY4.1 480s, Qwen4 600s, Nano 1020s)")
    p.add_argument("--nano-launcher", choices=("nano-fast", "nano-swarm"), default="nano-fast")
    a = p.parse_args(argv)
    mgr = WaveManager(auto_switch=a.auto_switch, wave_min_sec=a.wave_min_sec, nano_launcher=a.nano_launcher)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(mgr))

    def shutdown(*_):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, shutdown)
    print(f"swarm-router listening on http://{a.host}:{a.port}/v1 (default effort=max, auto_switch={a.auto_switch})", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        mgr.stop_owned()


if __name__ == "__main__":
    main()
