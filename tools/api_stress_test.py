#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Stress and determinism harness for an OpenAI-compatible VegaJet server (stdlib only).

    api_stress_test.py --url http://127.0.0.1:8080 [--clients 24] [--rounds 3] [--json]
    api_stress_test.py --spawn build/bin/vj_mock_serve [--spawn-arg=--max-queue --spawn-arg=2 --expect-backpressure]
                       (starts the server on an ephemeral port; --expect-backpressure adds --burst-gate to the
                        spawned mock so the backpressure check does not depend on runner speed)

Checks (every one must pass for exit code 0):
  health        GET /health and /v1/models answer and name the model.
  baseline      non-streaming greedy completion; its content SHA-256 is the reference.
  concurrent    clients x rounds streaming requests at once (every client fires its first request through a
                barrier); every stream's content hashes to the reference. 503 + Retry-After (queue full) is
                retried with backoff and counted, never treated as a failure.
                --expect-backpressure additionally requires the burst to overflow the queue: the spawned mock is
                started with --burst-gate, which holds its generations until a 503 has been seen, so the queue
                cannot drain between two arrivals and that 503 + Retry-After does not depend on runner speed.
  disconnects   clients that vanish mid-stream (RST and orderly close); afterwards in_flight returns to 0 and the
                next request still hashes to the reference.
  stops         stop sequences (inside one token, across tokens, several at once) give the same text and
                finish_reason streaming and non-streaming; max_tokens gives finish_reason "length".
  prefix        repeated requests that share a long prefix: identical prompt_tokens and content hashes; reports
                usage.prompt_tokens_details.cached_tokens when the server provides it.
  errors        malformed JSON -> 400, unknown path -> 404, and the server keeps serving.
Only content and finish_reason enter the hashes (ids and timestamps differ per request).
"""
import argparse
import hashlib
import http.client
import json
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.parse

MESSAGES = [{"role": "user", "content": "Say hello."}]

# --expect-backpressure starts the spawned mock with --burst-gate: every generation then waits inside its queue slot
# until the client has seen a 503 + Retry-After and releases the gate (arm: SIGUSR2, release: SIGUSR1). A mock
# generation takes microseconds, so without the gate a fast runner drains the queue between two arrivals of the
# burst; the gate makes the queue overflow structural instead of timing-dependent. Both sides give up after 5 s.
GATE_TIMEOUT_S = 5.0


class Client:
    def __init__(self, host, port, timeout=30.0):
        self.host, self.port, self.timeout = host, port, timeout

    def conn(self):
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def get(self, path):
        c = self.conn()
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def post_raw(self, path, body, headers=None):
        c = self.conn()
        try:
            h = {"Content-Type": "application/json"}
            h.update(headers or {})
            c.request("POST", path, body=body, headers=h)
            r = c.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally:
            c.close()

    def chat(self, payload, retries=200, stats=None):
        """Returns (status, content, finish_reason, usage). Streams when payload['stream'] is true.

        A 503 (queue full) is retried with backoff and counted in stats; the "Retry-After" header is required and
        counted when it is missing or not a positive number, so the backpressure check can assert on it.
        """
        body = json.dumps(payload).encode()
        delay = 0.05
        for _ in range(retries):
            c = self.conn()
            try:
                c.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
                r = c.getresponse()
                if r.status == 503:
                    resp = r.read()
                    ra = r.getheader("Retry-After") or ""
                    try:
                        wait = float(ra)
                    except (TypeError, ValueError):
                        wait = 0.0
                    if wait <= 0:
                        wait = 1.0  # the check counts this: a 503 must carry a usable Retry-After
                        if stats is not None:
                            with stats["lock"]:
                                stats["busy_503_no_retry_after"] += 1
                    if stats is not None:
                        with stats["lock"]:
                            stats["busy_503"] += 1
                            if b"server busy" not in resp:
                                stats["busy_503_other"] += 1
                    time.sleep(min(delay, wait))
                    delay = min(delay * 1.5, 1.0)
                    continue
                if r.status != 200:
                    return r.status, r.read().decode(errors="replace"), None, None
                if not payload.get("stream"):
                    doc = json.loads(r.read())
                    ch = doc["choices"][0]
                    return 200, ch["message"]["content"], ch.get("finish_reason"), doc.get("usage")
                return (200,) + parse_sse(r)
            finally:
                c.close()
        return 503, "", None, None


def parse_sse(resp):
    text, finish, usage, done = [], None, None, False
    buf = b""
    while True:
        chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
        if not chunk:
            break
        buf += chunk
        while b"\n\n" in buf:
            event, buf = buf.split(b"\n\n", 1)
            for line in event.split(b"\n"):
                if not line.startswith(b"data: "):
                    continue
                data = line[6:]
                if data == b"[DONE]":
                    done = True
                    continue
                doc = json.loads(data)
                if doc.get("usage"):
                    usage = doc["usage"]
                for ch in doc.get("choices", []):
                    if ch.get("delta", {}).get("content"):
                        text.append(ch["delta"]["content"])
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
    if not done:
        raise RuntimeError("stream ended without data: [DONE]")
    return "".join(text), finish, usage


def sha(content, finish):
    return hashlib.sha256(json.dumps([content, finish]).encode()).hexdigest()


class BurstGate:
    """Client end of the mock's --burst-gate: arm before the burst, release once a 503 has been seen.

    The gate is the mock's own generation latch (tools/vj_mock_serve_main.cpp); this class only sends the signals.
    """

    def __init__(self, proc):
        self.proc = proc
        self.armed = False

    def _signal(self, sig):
        try:
            self.proc.send_signal(sig)
            return True
        except (ProcessLookupError, OSError):
            return False

    def arm(self):
        self.armed = self._signal(signal.SIGUSR2)

    def release(self):
        if self.armed:
            self.armed = False
            self._signal(signal.SIGUSR1)


class Report:
    def __init__(self):
        self.checks, self.facts = [], {}

    def check(self, name, ok, detail=""):
        self.checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(("  PASS " if ok else "  FAIL ") + name + (": " + detail if detail else ""), flush=True)
        return ok

    @property
    def ok(self):
        return all(c["ok"] for c in self.checks)


def run_health(cl, rep):
    st, body = cl.get("/health")
    doc = json.loads(body) if st == 200 else {}
    rep.check("health", st == 200 and doc.get("status") == "ok", body.decode(errors="replace")[:120])
    rep.facts["max_queue"] = doc.get("max_queue")
    st, body = cl.get("/v1/models")
    doc = json.loads(body) if st == 200 else {}
    ids = [m.get("id") for m in doc.get("data", [])]
    rep.check("models", st == 200 and len(ids) >= 1, "ids %s" % ids)
    return ids[0] if ids else None


def run_baseline(cl, rep, model):
    st, content, finish, usage = cl.chat({"model": model, "messages": MESSAGES, "max_tokens": 64, "temperature": 0})
    rep.check("baseline", st == 200 and content and finish in ("stop", "length"),
              "%r finish=%s usage=%s" % (content, finish, usage))
    st2, content2, finish2, _ = cl.chat({"model": model, "messages": MESSAGES, "max_tokens": 64, "temperature": 0,
                                         "stream": True})
    rep.check("baseline.stream_equals_nonstream", st2 == 200 and (content2, finish2) == (content, finish),
              "%r finish=%s" % (content2, finish2))
    rep.facts["reference_sha256"] = sha(content, finish)
    return sha(content, finish), usage


def run_concurrent(cl, rep, model, ref, clients, rounds, gate=None):
    stats = {"lock": threading.Lock(), "busy_503": 0, "busy_503_no_retry_after": 0, "busy_503_other": 0}
    results, errors = [], []
    lock = threading.Lock()
    # Every client fires its first request in the same instant: the burst -- not the thread-start order -- decides
    # how many requests the queue sees, so a small queue always overflows instead of being drained between arrivals.
    start = threading.Barrier(clients) if clients > 1 else None

    def worker():
        try:
            if start is not None:
                start.wait(timeout=60)
        except threading.BrokenBarrierError as e:
            with lock:
                errors.append(repr(e))
            return
        for _ in range(rounds):
            try:
                st, content, finish, _ = cl.chat({"model": model, "messages": MESSAGES, "max_tokens": 64,
                                                  "temperature": 0, "stream": True}, stats=stats)
                with lock:
                    results.append((st, sha(content, finish)))
            except Exception as e:  # noqa: BLE001 - recorded as a failure
                with lock:
                    errors.append(repr(e))

    t0 = time.time()
    ts = [threading.Thread(target=worker) for _ in range(clients)]
    if gate is not None:
        gate.arm()  # the mock now holds generations until we have seen a 503 and release it
    try:
        for t in ts:
            t.start()
        if gate is not None:
            deadline = time.time() + GATE_TIMEOUT_S
            while stats["busy_503"] == 0 and time.time() < deadline:
                if not any(t.is_alive() for t in ts):
                    break
                time.sleep(0.002)
    finally:
        if gate is not None:
            gate.release()
    for t in ts:
        t.join()
    dt = time.time() - t0
    good = sum(1 for st, h in results if st == 200 and h == ref)
    total = clients * rounds
    rep.facts["concurrent"] = {"requests": total, "ok": good, "busy_503_retries": stats["busy_503"],
                               "busy_503_missing_retry_after": stats["busy_503_no_retry_after"],
                               "busy_503_other": stats["busy_503_other"], "seconds": round(dt, 3)}
    rep.check("concurrent.sse_deterministic", good == total and not errors,
              "%d/%d streams hash to the reference, %d x 503 retried, %.2f s%s" %
              (good, total, stats["busy_503"], dt, (", errors: %s" % errors[:3]) if errors else ""))


def raw_stream_then_drop(host, port, model, rst):
    s = socket.create_connection((host, port), timeout=10)
    body = json.dumps({"model": model, "messages": MESSAGES, "max_tokens": 64, "stream": True}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
    got = b""
    while b"\"content\":\"" not in got.replace(b"\"content\":\"\"", b""):  # first non-empty delta
        chunk = s.recv(4096)
        if not chunk:
            break
        got += chunk
    if rst:  # SO_LINGER 0 -> RST instead of FIN
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    s.close()
    return b"200 OK" in got


def run_disconnects(cl, rep, model, ref, n):
    ok = [raw_stream_then_drop(cl.host, cl.port, model, rst=(i % 2 == 0)) for i in range(n)]
    deadline, in_flight = time.time() + 10, None
    while time.time() < deadline:
        st, body = cl.get("/health")
        in_flight = json.loads(body).get("in_flight") if st == 200 else None
        if in_flight == 0:
            break
        time.sleep(0.05)
    st, content, finish, _ = cl.chat({"model": model, "messages": MESSAGES, "max_tokens": 64, "stream": True})
    rep.check("disconnects", all(ok) and in_flight == 0 and st == 200 and sha(content, finish) == ref,
              "%d clients dropped mid-stream (%d RST), in_flight back to %s, next stream matches the reference" %
              (n, (n + 1) // 2, in_flight))


def run_stops(cl, rep, model, full):
    cases = []
    words = full.split(" ")
    if len(words) >= 3:
        cases.append(([" " + words[2]], " ".join(words[:2])))             # stop at a whole later token
    if len(full) > 12:
        mid = full[7:12]                                                  # spans token boundaries
        cases.append(([mid], full[:full.find(mid)]))
        cases.append((["zzz-not-present", mid, full[3:5]], full[:3]))     # several stops: earliest wins
    cases.append((["zzz-not-present"], full))
    all_ok, details = True, []
    for stops, want in cases:
        outs = []
        for stream in (False, True):
            st, content, finish, _ = cl.chat({"model": model, "messages": MESSAGES, "max_tokens": 64,
                                              "stop": stops, "stream": stream})
            outs.append((st, content, finish))
        expect_finish = "stop"
        good = all(o == (200, want, expect_finish) for o in outs) or (
            want == full and all(o[0] == 200 and o[1] == full for o in outs) and outs[0][2] == outs[1][2])
        all_ok &= good
        details.append("%r->%r%s" % (stops, outs[0][1], "" if good else " (stream %r)" % (outs[1],)))
    st, content, finish, usage = cl.chat({"model": model, "messages": MESSAGES, "max_tokens": 2})
    st2, content2, finish2, _ = cl.chat({"model": model, "messages": MESSAGES, "max_tokens": 2, "stream": True})
    length_ok = st == 200 and finish == "length" and (content2, finish2) == (content, finish) and \
        (usage or {}).get("completion_tokens") == 2
    rep.check("stops", all_ok, "; ".join(details))
    rep.check("max_tokens.length", length_ok, "%r finish=%s usage=%s" % (content, finish, usage))


def run_prefix(cl, rep, model, repeats=4):
    system = {"role": "system", "content": "You are a careful coding assistant. " * 40}
    hashes, prompt_tokens, cached = {}, {}, []
    for i in range(repeats):
        for tail in ("Write a unit test.", "Explain the bug."):
            msgs = [system, {"role": "user", "content": tail}]
            st, content, finish, usage = cl.chat({"model": model, "messages": msgs, "max_tokens": 32,
                                                  "stream": bool(i % 2), "stream_options": {"include_usage": True}})
            if st != 200:
                rep.check("prefix", False, "HTTP %s" % st)
                return
            hashes.setdefault(tail, set()).add(sha(content, finish))
            prompt_tokens.setdefault(tail, set()).add((usage or {}).get("prompt_tokens"))
            details = (usage or {}).get("prompt_tokens_details") or {}
            if "cached_tokens" in details:
                cached.append(details["cached_tokens"])
    same = all(len(v) == 1 for v in hashes.values()) and all(len(v) == 1 and None not in v for v in prompt_tokens.values())
    pt = {k: next(iter(v)) for k, v in prompt_tokens.items()}
    rep.facts["prefix"] = {"prompt_tokens": pt, "cached_tokens": cached or "not reported by this server"}
    rep.check("prefix.repeatable", same, "prompt_tokens %s, content identical across %d repeats (streaming and not); "
              "cached_tokens: %s" % (pt, repeats, cached if cached else "not reported by this server"))


def run_errors(cl, rep, model, ref):
    st1, _, _ = cl.post_raw("/v1/chat/completions", b"{not json")
    st2, _ = cl.get("/v1/nothing-here")
    st3, _, _ = cl.post_raw("/v1/chat/completions", json.dumps({"model": model, "messages": "x"}).encode())
    st, content, finish, _ = cl.chat({"model": model, "messages": MESSAGES, "max_tokens": 64})
    rep.check("errors", st1 == 400 and st2 == 404 and st3 == 400 and st == 200 and sha(content, finish) == ref,
              "malformed JSON %s, unknown path %s, bad messages %s, server still serving" % (st1, st2, st3))


def spawn(binary, extra, burst_gate=False):
    # A mock generation finishes in microseconds, so a fast runner drains the queue between two arrivals of the
    # burst and the queue-full 503 never happens. --burst-gate latches the mock's generations until the test has
    # seen the 503 and releases them (see BurstGate), which makes that overflow independent of runner speed.
    args = [binary, "--port", "0"]
    if burst_gate:
        args.append("--burst-gate")
    p = subprocess.Popen(args + list(extra), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    line = p.stdout.readline()
    if not line.startswith("listening on "):
        p.kill()
        raise SystemExit("server did not start: %r %s" % (line, p.stderr.read()))
    host, port = line.split()[-1].rsplit(":", 1)
    return p, host, int(port)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--url", help="base URL of a running server")
    g.add_argument("--spawn", metavar="BIN", help="start BIN --port 0 and test it (e.g. build/bin/vj_mock_serve)")
    ap.add_argument("--clients", type=int, default=24)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--disconnects", type=int, default=12)
    ap.add_argument("--spawn-arg", action="append", default=[], metavar="ARG",
                    help="extra argument for --spawn (repeatable), e.g. --spawn-arg=--max-queue --spawn-arg=2")
    ap.add_argument("--expect-backpressure", action="store_true",
                    help="require the concurrent burst to overflow the server queue: at least one 503 + Retry-After, "
                         "retried successfully (with --spawn the mock is started with --burst-gate, see spawn())")
    ap.add_argument("--json", action="store_true", help="print a JSON summary at the end")
    a = ap.parse_args(argv)
    proc = None
    gate = None
    if a.spawn:
        proc, host, port = spawn(a.spawn, a.spawn_arg, burst_gate=a.expect_backpressure)
        if a.expect_backpressure:
            gate = BurstGate(proc)
    else:
        u = urllib.parse.urlparse(a.url)
        host, port = u.hostname, u.port or 80
    rep = Report()
    try:
        cl = Client(host, port)
        model = run_health(cl, rep)
        ref, _ = run_baseline(cl, rep, model)
        _, full, _, _ = cl.chat({"model": model, "messages": MESSAGES, "max_tokens": 64})
        run_concurrent(cl, rep, model, ref, a.clients, a.rounds, gate=gate)
        if a.expect_backpressure:
            f = rep.facts["concurrent"]
            n = f["busy_503_retries"]
            rep.check("concurrent.backpressure",
                      n > 0 and f["busy_503_missing_retry_after"] == 0 and f["busy_503_other"] == 0,
                      "%d requests saw 503 + Retry-After and succeeded on retry (burst of %d clients against a "
                      "%s-slot queue; %d 503s without a usable Retry-After, %d not the queue-full error%s)" %
                      (n, a.clients, rep.facts.get("max_queue"), f["busy_503_missing_retry_after"], f["busy_503_other"],
                       "; mock --burst-gate" if gate is not None else ""))
        run_disconnects(cl, rep, model, ref, a.disconnects)
        run_stops(cl, rep, model, full)
        run_prefix(cl, rep, model)
        run_errors(cl, rep, model, ref)
    finally:
        if proc:
            proc.terminate()
            try:
                _, err = proc.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                _, err = proc.communicate()
            rep.facts["server_exit"] = proc.returncode
            rep.facts["server_stderr"] = err.strip()[-400:]
            # A sanitizer report or a crash in the server is a failure even if every HTTP check passed.
            rep.check("server.clean_exit", proc.returncode == 0 and "runtime error" not in err and "Sanitizer" not in err,
                      "exit %s; %s" % (proc.returncode, err.strip().splitlines()[-1] if err.strip() else ""))
    if a.json:
        print(json.dumps({"ok": rep.ok, "checks": rep.checks, "facts": rep.facts}, indent=2))
    print("api_stress_test: %d/%d checks passed" % (sum(c["ok"] for c in rep.checks), len(rep.checks)))
    print("PASS" if rep.ok else "FAIL")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
