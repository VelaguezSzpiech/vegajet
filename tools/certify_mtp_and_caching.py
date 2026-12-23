#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Certify prefix-cache restore parity + MTP rollback + NVMe spill/reload on a live `vegajet bench --serve-socket`.

The harness launches the server itself (so it owns the environment, the pid and /proc/<pid>/status) and runs:

  phase CONTROL  cache OFF (VEGAJET_PREFIX_CACHE=0): A, B, A.  A1 != A2 means the engine is not deterministic request to
                 request; every later cache verdict would be meaningless, so the run stops there (CONTROL_NONDETERMINISTIC).
  phase CACHE    fresh cache dir, VJ_PREFIX_CACHE_TRACE=1: TURN_A_COLD -> TURN_B_PARTIAL_HIT -> TURN_A_FULL_HIT.
                 TURN_A_FULL_HIT must equal TURN_A_COLD and the control A; B must equal the control B; both warm turns must
                 log a prefix cache HIT. The per-rank region digests printed at capture (cold A) and restore (warm turns) are
                 compared, and the first divergent region is named (win/cmp/ikey/pool + layer).
  phase RESTART  a new server process on the same cache dir: records must reload from NVMe, A and B must hit and match.

MTP rollback right after a restore is exercised by the warm turns themselves (DSpark/verify runs from the restored state; a
rejected draft rolls back through ds41_undo); the spec_cascade verified/accepted counters of each turn are reported.
VmSwap of the server process must be 0 after every turn.

Arena: the per-rank VRAM arena is capped at 30.2 GiB.  --arena-gib above 30.2 is refused, any inherited
VEGAJET_VRAM_ARENA_GIB (BEST_DS41_ENV.sh exports 30.5) is overridden, and the value is re-read from
/proc/<server pid>/environ.  30.8 is never used.

GPU contract: this script never touches /dev/kfd or gpuq.  Run it *inside* the lease, e.g.
  gpuq run --cards 3 --wait 30 --max-sec 1800 --purpose prefix-cert -- \\
      env VJ_ALLOW_GPU=1 python3 tools/certify_mtp_and_caching.py --vegajet build/vegajet --pack $VJ_DS41_PACK \\
      --cache-dir "$CACHE_ROOT/prefix_cert3" --out-dir "$WORK/cert"
Offline: python3 tools/certify_mtp_and_caching.py --self-test   (mock server subprocess, CPU only)
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time

ARENA_CAP_GIB = 30.2
DEFAULT_ARENA_GIB = 30.2
# The live Recipe D certification environment (w81 report); --env K=V overrides or adds.
RECIPE_ENV = {
    "VEGAJET_DS41_VERIFY": "6",
    "VJ_DS41_DSPARK": "1",
    "VEGAJET_SPEC_CASCADE": "1",
}
FORBIDDEN_ENV = ("VEGAJET_VRAM_ARENA_GIB", "VEGAJET_PREFIX_CACHE", "VJ_PREFIX_CACHE_DIR", "VJ_PREFIX_CACHE_TRACE")

SHARED = ("You are a careful systems engineer. The following design notes describe a lock-free ring buffer used to move "
          "telemetry records between a producer thread and a consumer thread without blocking either side. ")
PROMPT_A_DEFAULT = SHARED * 12 + "Question A: list the three invariants the head and tail indices must keep, one per line."
PROMPT_B_DEFAULT = SHARED * 12 + "Question B: write a short C++ function that pushes one record and returns false when full."

RE_HIT = re.compile(r"\[vegajet\] prefix cache HIT: matched=(\d+) tok, restored=(\d+) tok \((\d+) chunks, (\d+) writes([^)]*)\)")
RE_ON = re.compile(r"\[vegajet\] prefix cache: ON .*?\((?:disk cap [0-9.]+ GiB, )?(\d+) records reloaded")
RE_TRACE = re.compile(r"\[vegajet\] prefix trace (\w+)@(\d+) rank(\d+) all=([0-9a-f]{16}) rank0_diff=(-?\d+)(.*)$")
RE_SPEC = re.compile(r"\[vegajet\] spec_cascade: .*?verified=(\d+) accepted=(\d+) mean_accept=([0-9.]+)")
RE_BAD = re.compile(r"\[vegajet\] prefix cache(?::| restore| save)[^\n]*(DISABLED|failed|rank-divergent|mismatch)[^\n]*")


class CertError(Exception):
    pass


def parse_arena(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise CertError("--arena-gib %r is not a number" % (value,))
    if not (4.0 <= v <= ARENA_CAP_GIB):
        raise CertError("--arena-gib %.2f refused: the per-rank arena is capped at %.1f GiB (never 30.8)" % (v, ARENA_CAP_GIB))
    return v


def check_extra_args(extra):
    """No server flag may smuggle a bigger arena / VRAM budget past the cap."""
    for i, a in enumerate(extra):
        key, _, val = a.partition("=")
        if "arena" in key or key == "--vram-gib":
            if not val and i + 1 < len(extra):
                val = extra[i + 1]
            try:
                if float(val) > ARENA_CAP_GIB:
                    raise CertError("server flag %s %s exceeds the %.1f GiB cap" % (key, val, ARENA_CAP_GIB))
            except ValueError:
                raise CertError("server flag %s needs a numeric value <= %.1f" % (key, ARENA_CAP_GIB))


def proc_status(pid):
    out = {}
    with open("/proc/%d/status" % pid) as f:
        for line in f:
            k, _, v = line.partition(":")
            if k in ("VmRSS", "VmSwap", "VmHWM"):
                out[k] = int(v.split()[0])
    return out


def proc_environ(pid):
    with open("/proc/%d/environ" % pid, "rb") as f:
        raw = f.read().split(b"\0")
    env = {}
    for kv in raw:
        if b"=" in kv:
            k, _, v = kv.partition(b"=")
            env[k.decode(errors="replace")] = v.decode(errors="replace")
    return env


class Server:
    def __init__(self, label, cmd, env, sock, log_path, ready_timeout):
        self.label, self.sock, self.log_path = label, sock, log_path
        if os.path.exists(sock):
            os.unlink(sock)
        self.log = open(log_path, "wb")
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        deadline = time.time() + ready_timeout
        while True:
            if self.proc.poll() is not None:
                raise CertError("%s: server exited rc=%s before it served; see %s" % (label, self.proc.returncode, log_path))
            if os.path.exists(sock):
                try:
                    r = self.call({"cmd": "ping"}, timeout=10)
                    if r.get("ok") and r.get("loaded", True):
                        break
                except OSError:
                    pass
            if time.time() > deadline:
                self.kill()
                raise CertError("%s: server not ready after %ds; see %s" % (label, ready_timeout, log_path))
            time.sleep(0.5)

    @property
    def pid(self):
        return self.proc.pid

    def call(self, payload, timeout=1800):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            s.connect(self.sock)
            s.sendall((json.dumps(payload) + "\n").encode())
            data = b""
            while not data.endswith(b"\n"):
                chunk = s.recv(65536)
                if not chunk:
                    break
                data += chunk
        finally:
            s.close()
        if not data:
            raise CertError("%s: empty reply to %s" % (self.label, payload.get("cmd")))
        return json.loads(data.decode())

    def log_size(self):
        self.log.flush()
        return os.path.getsize(self.log_path)

    def log_since(self, off):
        self.log.flush()
        with open(self.log_path, "rb") as f:
            f.seek(off)
            return f.read().decode(errors="replace")

    def stop(self):
        if self.proc.poll() is None:
            try:
                self.call({"cmd": "shutdown"}, timeout=30)
            except (OSError, CertError, ValueError):
                pass
            try:
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.kill()
        self.log.close()

    def kill(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()


def parse_traces(text):
    """{(what, pos, rank): (all, rank0_diff, [(region, digest), ...])}"""
    out = {}
    for line in text.splitlines():
        m = RE_TRACE.search(line)
        if not m:
            continue
        regs = [tuple(t.split("=", 1)) for t in m.group(6).split() if "=" in t]
        out[(m.group(1), int(m.group(2)), int(m.group(3)))] = (m.group(4), int(m.group(5)), regs)
    return out


def diff_regions(cap, res):
    """Names of regions whose digest differs between a capture and a restore trace (same rank, same position)."""
    a, b = dict(cap[2]), dict(res[2])
    return [k for k, _ in cap[2] if a.get(k) != b.get(k)] + [k for k in b if k not in a]


class Cert:
    def __init__(self, args):
        self.a = args
        self.results = {"arena_gib": args.arena_gib, "phases": {}, "checks": [], "verdict": None}
        self.failures = []

    def check(self, name, ok, detail=""):
        self.results["checks"].append({"check": name, "ok": bool(ok), "detail": detail})
        print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name, (": " + detail) if detail else ""), flush=True)
        if not ok:
            self.failures.append(name + ((": " + detail) if detail else ""))
        return ok

    def server_env(self, cache_on):
        env = dict(os.environ)
        env.update(RECIPE_ENV)
        for kv in self.a.env:
            k, _, v = kv.partition("=")
            if k in FORBIDDEN_ENV:
                raise CertError("--env %s is owned by the harness" % k)
            env[k] = v
        inherited = os.environ.get("VEGAJET_VRAM_ARENA_GIB")
        if inherited and inherited != repr(self.a.arena_gib):
            print("  note: inherited VEGAJET_VRAM_ARENA_GIB=%s overridden with %.1f" % (inherited, self.a.arena_gib))
        env["VEGAJET_VRAM_ARENA_GIB"] = "%.1f" % self.a.arena_gib
        if cache_on:
            env.pop("VEGAJET_PREFIX_CACHE", None)
            env["VJ_PREFIX_CACHE_DIR"] = self.a.cache_dir
            env["VJ_PREFIX_CACHE_TRACE"] = "1"
        else:
            env["VEGAJET_PREFIX_CACHE"] = "0"
            env.pop("VJ_PREFIX_CACHE_DIR", None)
        return env

    def start(self, label, cache_on):
        cmd = shlex.split(self.a.vegajet) + ["bench", self.a.pack, "--tp", str(self.a.tp), "--ctx", str(self.a.ctx),
                                             "--serve-socket", self.a.socket] + self.a.server_arg
        log = os.path.join(self.a.out_dir, "%s.log" % label)
        print("[%s] %s" % (label, " ".join(shlex.quote(c) for c in cmd)), flush=True)
        srv = Server(label, cmd, self.server_env(cache_on), self.a.socket, log, self.a.ready_timeout)
        got = proc_environ(srv.pid).get("VEGAJET_VRAM_ARENA_GIB", "")
        try:
            ok = float(got) <= ARENA_CAP_GIB
        except ValueError:
            ok = False
        if not self.check("%s arena <= %.1f GiB in /proc/%d/environ" % (label, ARENA_CAP_GIB, srv.pid), ok,
                          "VEGAJET_VRAM_ARENA_GIB=%s" % got):
            srv.kill()
            raise CertError("server arena above cap")
        return srv

    def turn(self, srv, phase, name, prompt):
        off = srv.log_size()
        req = {"cmd": "eval", "prompt": prompt, "n": self.a.n}
        if self.a.raw_prompt:
            req["raw_prompt"] = True
        r = srv.call(req)
        if not r.get("ok"):
            raise CertError("%s %s: eval failed: %s" % (phase, name, r.get("error")))
        text = srv.log_since(off)
        st = proc_status(srv.pid)
        hit = RE_HIT.search(text)
        spec = RE_SPEC.search(text)
        rec = {
            "sha256": r.get("output_sha256"), "prompt_tokens": r.get("prompt_tokens"),
            "completion_tokens": r.get("completion_tokens"), "prefill_ms": r.get("prefill_ms"),
            "vm_swap_kb": st.get("VmSwap", -1), "vm_rss_kb": st.get("VmRSS", -1),
            "hit": None if not hit else {"matched": int(hit.group(1)), "restored": int(hit.group(2)),
                                         "writes": int(hit.group(4)), "flags": hit.group(5).strip(", ")},
            "spec": None if not spec else {"verified": int(spec.group(1)), "accepted": int(spec.group(2)),
                                           "mean_accept": float(spec.group(3))},
            "cache_errors": sorted(set(m.group(0) for m in RE_BAD.finditer(text))),
            "traces": parse_traces(text),
        }
        hs = "" if not rec["hit"] else " HIT matched=%(matched)d restored=%(restored)d writes=%(writes)d" % rec["hit"]
        sp = "" if not rec["spec"] else " spec %(verified)d/%(accepted)d mean_accept=%(mean_accept).2f" % rec["spec"]
        print("  %-18s sha256=%s prompt=%s%s%s VmSwap=%d kB" % (name, rec["sha256"], rec["prompt_tokens"], hs, sp,
                                                              rec["vm_swap_kb"]), flush=True)
        self.check("%s %s VmSwap == 0" % (phase, name), rec["vm_swap_kb"] == 0, "%d kB" % rec["vm_swap_kb"])
        for e in rec["cache_errors"]:
            self.check("%s %s prefix cache stayed healthy" % (phase, name), False, e)
        return rec

    def trace_parity(self, label, cold, warm):
        """Restore digests of a warm turn vs the cold capture at the same position, per rank."""
        if not warm["hit"]:
            return
        pos = warm["hit"]["restored"]
        caps = {k[2]: v for k, v in cold["traces"].items() if k[0] == "capture" and k[1] == pos}
        ress = {k[2]: v for k, v in warm["traces"].items() if k[0] == "restore" and k[1] == pos}
        if not caps or not ress:
            self.check("%s trace digests present at %d" % (label, pos), False,
                       "no capture@%d / restore@%d lines (VJ_PREFIX_CACHE_TRACE build?)" % (pos, pos))
            return
        for rank in sorted(set(caps) | set(ress)):
            c, r = caps.get(rank), ress.get(rank)
            if c is None or r is None:
                self.check("%s rank%d trace present" % (label, rank), False)
                continue
            if c[1] != -1 or r[1] != -1:
                self.check("%s rank%d == rank0" % (label, rank), False,
                           "capture rank0_diff=%d restore rank0_diff=%d" % (c[1], r[1]))
            d = diff_regions(c, r)
            self.check("%s rank%d restore@%d == cold capture@%d" % (label, rank, pos, pos), not d,
                       ("first divergent region %s (%d differ: %s)" % (d[0], len(d), " ".join(d[:8]))) if d else "")

    def run(self):
        a = self.a
        os.makedirs(a.out_dir, exist_ok=True)
        if os.path.isdir(a.cache_dir) and os.listdir(a.cache_dir):
            if not a.reuse_cache_dir:
                raise CertError("--cache-dir %s is not empty (a stale cache would skip TURN_A_COLD's capture); "
                                "pass an empty dir or --reuse-cache-dir" % a.cache_dir)
        os.makedirs(a.cache_dir, exist_ok=True)
        pa, pb = a.prompt_a, a.prompt_b
        R = self.results["phases"]

        ctl = None
        if not a.skip_control:
            print("[phase CONTROL] prefix cache OFF: A, B, A", flush=True)
            srv = self.start("control", cache_on=False)
            try:
                ctl = {"A1": self.turn(srv, "CONTROL", "A1", pa), "B": self.turn(srv, "CONTROL", "B", pb),
                       "A2": self.turn(srv, "CONTROL", "A2", pa)}
            finally:
                srv.stop()
            R["control"] = ctl
            if not self.check("CONTROL A1 == A2 (cache off, request-to-request determinism)",
                              ctl["A1"]["sha256"] == ctl["A2"]["sha256"],
                              "%s vs %s" % (ctl["A1"]["sha256"], ctl["A2"]["sha256"])):
                self.results["verdict"] = "CONTROL_NONDETERMINISTIC"
                return
            self.check("CONTROL hit nothing", not any(t["hit"] for t in ctl.values()))

        print("[phase CACHE] prefix cache ON (fresh dir): TURN_A_COLD -> TURN_B_PARTIAL_HIT -> TURN_A_FULL_HIT", flush=True)
        srv = self.start("cache", cache_on=True)
        try:
            cold = self.turn(srv, "CACHE", "TURN_A_COLD", pa)
            b = self.turn(srv, "CACHE", "TURN_B_PARTIAL_HIT", pb)
            full = self.turn(srv, "CACHE", "TURN_A_FULL_HIT", pa)
        finally:
            srv.stop()
        R["cache"] = {"TURN_A_COLD": cold, "TURN_B_PARTIAL_HIT": b, "TURN_A_FULL_HIT": full}
        self.check("TURN_A_COLD prompt > 384 tokens", (cold["prompt_tokens"] or 0) > 384, str(cold["prompt_tokens"]))
        self.check("TURN_A_COLD was a miss", cold["hit"] is None)
        self.check("TURN_B_PARTIAL_HIT hit the cache", b["hit"] is not None and b["hit"]["restored"] >= 128,
                   json.dumps(b["hit"]))
        self.check("TURN_A_FULL_HIT hit the cache", full["hit"] is not None and full["hit"]["restored"] >= 128,
                   json.dumps(full["hit"]))
        self.check("TURN_A_COLD == TURN_A_FULL_HIT", cold["sha256"] == full["sha256"],
                   "%s vs %s" % (cold["sha256"], full["sha256"]))
        if ctl:
            self.check("TURN_A_COLD == CONTROL A", cold["sha256"] == ctl["A1"]["sha256"])
            self.check("TURN_B_PARTIAL_HIT == CONTROL B", b["sha256"] == ctl["B"]["sha256"],
                       "%s vs %s" % (b["sha256"], ctl["B"]["sha256"]))
        self.trace_parity("TURN_B_PARTIAL_HIT", cold, b)
        self.trace_parity("TURN_A_FULL_HIT", cold, full)
        for name, t in (("TURN_B_PARTIAL_HIT", b), ("TURN_A_FULL_HIT", full)):
            sp = t["spec"]
            exercised = bool(sp) and sp["verified"] > 0
            ok = exercised or not a.require_spec
            self.check("%s MTP verify ran from the restored state" % name, ok,
                       ("verified=%(verified)d accepted=%(accepted)d mean_accept=%(mean_accept).2f" % sp) if sp
                       else "no spec_cascade line (spec off?)")

        if not a.skip_restart:
            print("[phase RESTART] new process, same cache dir: NVMe reload", flush=True)
            off_log = None
            srv = self.start("restart", cache_on=True)
            try:
                with open(srv.log_path, "rb") as f:
                    off_log = f.read().decode(errors="replace")
                m = RE_ON.search(off_log)
                reloaded = int(m.group(1)) if m else 0
                self.check("RESTART records reloaded from NVMe", reloaded > 0, "%d records" % reloaded)
                ra = self.turn(srv, "RESTART", "A_FROM_NVME", pa)
                rb = self.turn(srv, "RESTART", "B_FROM_NVME", pb)
            finally:
                srv.stop()
            R["restart"] = {"records_reloaded": reloaded, "A": ra, "B": rb}
            self.check("RESTART A hit", ra["hit"] is not None)
            self.check("RESTART A == TURN_A_COLD", ra["sha256"] == cold["sha256"], "%s vs %s" % (ra["sha256"], cold["sha256"]))
            self.check("RESTART B == TURN_B_PARTIAL_HIT", rb["sha256"] == b["sha256"])

        self.results["verdict"] = "PASS" if not self.failures else "FAIL"


def write_reports(cert, out_dir):
    res = cert.results

    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k != "traces"}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o

    with open(os.path.join(out_dir, "certify.json"), "w") as f:
        json.dump(strip(res), f, indent=2)
    with open(os.path.join(out_dir, "CERTIFY.md"), "w") as f:
        f.write("# certify_mtp_and_caching: %s\n\narena %.1f GiB/rank (cap %.1f)\n\n| check | result | detail |\n|---|---|---|\n"
                % (res["verdict"], res["arena_gib"], ARENA_CAP_GIB))
        for c in res["checks"]:
            f.write("| %s | %s | %s |\n" % (c["check"], "PASS" if c["ok"] else "**FAIL**", c["detail"].replace("|", "/")))


# ----------------------------------------------------------------------------------------------------------------------
# Offline mock server (speaks the bench_socket protocol, prints the engine's prefix-cache log lines).
# MOCK_FAULT=restore_pool8 : every restore corrupts pool L8 on rank 2 (the single-copy bug class): warm A diverges.
# MOCK_FAULT=nondet        : output depends on the request count even with the cache off.
# ----------------------------------------------------------------------------------------------------------------------
MOCK_REGIONS = ["win%d" % l for l in range(43)] + ["cmp2", "cmp8", "cmp14", "cmp20", "ikey2", "ikey8", "ikey14", "ikey20",
                                                   "pool2", "pool8", "pool14"]


def mock_server(argv):
    sock = argv[argv.index("--serve-socket") + 1]
    cache_on = os.environ.get("VEGAJET_PREFIX_CACHE") != "0"
    cache_dir = os.environ.get("VJ_PREFIX_CACHE_DIR", "")
    trace = os.environ.get("VJ_PREFIX_CACHE_TRACE") == "1"
    fault = os.environ.get("MOCK_FAULT", "")
    store = os.path.join(cache_dir, "mock_store.json") if cache_on and cache_dir else ""
    cache = {}
    reloaded = 0
    if store and os.path.exists(store):
        with open(store) as f:
            cache = json.load(f)
        reloaded = len(cache)
    log = sys.stderr
    if cache_on:
        log.write("[vegajet] prefix cache: ON single-copy host RAM cap 12.00 GiB (hard max 12 GiB; mock), 128-token chunks, "
                  "NVMe spill=persistent:%s (disk cap 64.0 GiB, %d records reloaded, 0 rejected), decode capture=on; "
                  "regions=54 (win=43 cmp=4 ikey=4 pool=3)\n" % (cache_dir, reloaded))
    else:
        log.write("[vegajet] prefix cache disabled: VEGAJET_PREFIX_CACHE=0\n")
    log.flush()

    def toks(prompt):
        return prompt.split(" ")

    def state_digest(tokens, pos, rank, region):
        h = hashlib.sha256(("|".join(tokens[:pos]) + "#" + region).encode()).hexdigest()[:16]
        return h

    def emit(what, tokens, pos, corrupt=None):
        for rank in range(3):
            regs = []
            for reg in MOCK_REGIONS:
                d = state_digest(tokens, pos, rank, reg)
                if corrupt and corrupt == (rank, reg):
                    d = "%016x" % (int(d, 16) ^ 1)
                regs.append("%s=%s" % (reg, d))
            diff = -1
            if corrupt and rank == corrupt[0]:
                diff = MOCK_REGIONS.index(corrupt[1])
            allh = hashlib.sha256(" ".join(regs).encode()).hexdigest()[:16]
            log.write("[vegajet] prefix trace %s@%d rank%d all=%s rank0_diff=%d %s\n" % (what, pos, rank, allh, diff,
                                                                                       " ".join(regs)))

    if os.path.exists(sock):
        os.unlink(sock)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock)
    srv.listen(4)
    nreq = 0
    while True:
        conn, _ = srv.accept()
        with conn:
            data = b""
            while not data.endswith(b"\n"):
                c = conn.recv(65536)
                if not c:
                    break
                data += c
            req = json.loads(data.decode())
            if req.get("cmd") == "ping":
                conn.sendall(b'{"ok":true,"loaded":true,"arch":"deepseek_v41"}\n')
                continue
            if req.get("cmd") == "shutdown":
                conn.sendall(b'{"ok":true,"shutdown":true}\n')
                break
            nreq += 1
            t = toks(req["prompt"])
            n = int(req.get("n", 48))
            restored = 0
            corrupt = None
            if cache_on:
                best = 0
                for key in cache:
                    k = key.split(" ")
                    m = 0
                    while m < min(len(k), len(t)) and k[m] == t[m]:
                        m += 1
                    best = max(best, (m // 128) * 128)
                restored = min(best, ((len(t) - 1) // 128) * 128)
                if restored:
                    if fault == "restore_pool8":
                        corrupt = (2, "pool8")
                    log.write("[vegajet] prefix cache HIT: matched=%d tok, restored=%d tok (%d chunks, 54 writes, DSpark "
                              "window seeded), 8.262 ms (46000 tok/s cached-prefix read)\n" % (best, restored, restored // 128))
                    if trace:
                        emit("restore", t, restored, corrupt)
                for b in range(restored + 128, len(t) + 1, 128):
                    if trace:
                        emit("capture", t, b)
                cache[" ".join(t)] = 1
                if store:
                    with open(store, "w") as f:
                        json.dump(cache, f)
            seed = req["prompt"] + ("#nondet%d" % nreq if fault == "nondet" else "") + ("#bad" if corrupt else "")
            sha = hashlib.sha256((seed + "#%d" % n).encode()).hexdigest()
            verified = 34
            log.write("[vegajet] spec_cascade: steps=34 suffix_only=0 neural=34 suffix_tokens=0 verified=%d accepted=%d "
                      "mean_accept=%.2f gov_backoffs=0 gov_probes=0 gov_accept=0.00 gov_enabled=1\n"
                      % (verified, 14, 14 / verified))
            log.flush()
            resp = {"ok": True, "tok_s": 50.0, "decode_ms": 900.0, "prefill_ms": 30.0, "wall_ms": 930.0,
                    "prompt_tokens": len(t), "completion_tokens": n, "output_bytes": 4 * n, "output_sha256": sha,
                    "swapped": [], "max_tmem_c": 50.0}
            conn.sendall((json.dumps(resp) + "\n").encode())
    srv.close()
    os.unlink(sock)
    return 0


def self_test():
    me = [sys.executable, "-I", os.path.abspath(__file__), "--mock-server"]
    ok = True

    def scenario(name, fault, expect, extra_env=None, arena=DEFAULT_ARENA_GIB):
        nonlocal ok
        tmp = tempfile.mkdtemp(prefix="vj_cert_selftest_")
        saved = dict(os.environ)
        try:
            if fault:
                os.environ["MOCK_FAULT"] = fault
            else:
                os.environ.pop("MOCK_FAULT", None)
            os.environ.update(extra_env or {})
            ns = build_parser().parse_args(["--vegajet", " ".join(shlex.quote(c) for c in me), "--pack", "/nonexistent/pack",
                                            "--cache-dir", os.path.join(tmp, "cache"), "--out-dir", os.path.join(tmp, "out"),
                                            "--socket", os.path.join(tmp, "vj.sock"), "--arena-gib", str(arena),
                                            "--ready-timeout", "30"])
            ns.arena_gib = parse_arena(ns.arena_gib)
            ns.prompt_a, ns.prompt_b = PROMPT_A_DEFAULT, PROMPT_B_DEFAULT
            c = Cert(ns)
            try:
                c.run()
                verdict = c.results["verdict"]
            except CertError as e:
                verdict = "ERROR: %s" % e
            good = verdict == expect if not expect.startswith("ERROR") else verdict.startswith(expect)
            print("self-test %-28s -> %-26s %s" % (name, verdict.split(":")[0], "ok" if good else "UNEXPECTED (want %s)" % expect))
            if fault == "restore_pool8" and good:
                msgs = [x["detail"] for x in c.results["checks"] if not x["ok"]]
                named = any("first divergent region pool8" in m for m in msgs)
                print("  divergent region named: %s" % named)
                good = good and named
            ok = ok and good
        finally:
            os.environ.clear()
            os.environ.update(saved)
            shutil.rmtree(tmp, ignore_errors=True)

    # tokens are blank-separated words in the mock; the default prompts are > 384 "tokens" with a shared 12x prefix (~2.3 kB, ~450 BPE tokens live)
    assert len(PROMPT_A_DEFAULT.split(" ")) > 384, len(PROMPT_A_DEFAULT.split(" "))
    scenario("clean A/B/A + restart", "", "PASS", {"VEGAJET_VRAM_ARENA_GIB": "30.8"})  # inherited 30.8 is overridden
    scenario("restore corrupts pool L8", "restore_pool8", "FAIL")
    scenario("nondeterministic control", "nondet", "CONTROL_NONDETERMINISTIC")
    for bad in ("30.8", "30.5", "30.21"):
        try:
            parse_arena(bad)
            print("self-test arena %-17s -> accepted  UNEXPECTED" % bad)
            ok = False
        except CertError:
            print("self-test arena %-17s -> refused   ok" % bad)
    try:
        check_extra_args(["--vram-gib", "30.8"])
        ok = False
        print("self-test server flag --vram-gib 30.8 -> accepted UNEXPECTED")
    except CertError:
        print("self-test server flag --vram-gib 30.8 -> refused   ok")
    print("certify_mtp_and_caching self-test: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true", help="offline: run against the built-in mock server")
    p.add_argument("--vegajet", default="build/vegajet", help="vegajet binary (or a quoted command prefix)")
    p.add_argument("--pack", default=os.environ.get("VJ_DS41_PACK", ""), help="converted pack dir (default $VJ_DS41_PACK)")
    p.add_argument("--tp", type=int, default=3)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--n", type=int, default=48, help="tokens generated per turn")
    p.add_argument("--arena-gib", default=str(DEFAULT_ARENA_GIB), help="per-rank VRAM arena, <= %.1f" % ARENA_CAP_GIB)
    p.add_argument("--cache-dir", default="", help="EMPTY prefix-cache spill dir (NVMe)")
    p.add_argument("--reuse-cache-dir", action="store_true")
    p.add_argument("--out-dir", default="certify_out")
    p.add_argument("--socket", default="/tmp/vj_certify_%d.sock" % os.getpid())
    p.add_argument("--prompt-a-file")
    p.add_argument("--prompt-b-file")
    p.add_argument("--raw-prompt", action="store_true")
    p.add_argument("--env", action="append", default=[], metavar="K=V", help="extra server env (recipe overrides)")
    p.add_argument("--server-arg", action="append", default=[], help="extra server CLI arg (repeatable)")
    p.add_argument("--skip-control", action="store_true")
    p.add_argument("--skip-restart", action="store_true")
    p.add_argument("--require-spec", action="store_true", help="fail when a warm turn ran no MTP verify")
    p.add_argument("--ready-timeout", type=int, default=1200)
    p.add_argument("--mock-server", action="store_true", help=argparse.SUPPRESS)
    return p


def main():
    if "--mock-server" in sys.argv:
        return mock_server(sys.argv)
    args, unknown = build_parser().parse_known_args()
    if args.self_test:
        return self_test()
    try:
        if unknown:
            raise CertError("unknown arguments %s (use --server-arg for server flags)" % unknown)
        args.arena_gib = parse_arena(args.arena_gib)
        check_extra_args(args.server_arg)
        if not args.pack:
            raise CertError("--pack (or $VJ_DS41_PACK) is required")
        if not args.cache_dir:
            raise CertError("--cache-dir is required (an empty NVMe directory)")
        if os.environ.get("VJ_ALLOW_GPU") != "1":
            raise CertError("VJ_ALLOW_GPU=1 is not set: run this inside `gpuq run --cards 3 ...` (see --help)")
        args.prompt_a = open(args.prompt_a_file).read() if args.prompt_a_file else PROMPT_A_DEFAULT
        args.prompt_b = open(args.prompt_b_file).read() if args.prompt_b_file else PROMPT_B_DEFAULT
        cert = Cert(args)
        try:
            cert.run()
        finally:
            os.makedirs(args.out_dir, exist_ok=True)
            if cert.results["verdict"] is None:
                cert.results["verdict"] = "ERROR"
            write_reports(cert, args.out_dir)
    except CertError as e:
        print("certify_mtp_and_caching: ERROR: %s" % e, file=sys.stderr)
        return 2
    v = cert.results["verdict"]
    print("certify_mtp_and_caching: %s (%d failed checks) -> %s" % (v, len(cert.failures), os.path.join(args.out_dir, "CERTIFY.md")))
    return 0 if v == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
