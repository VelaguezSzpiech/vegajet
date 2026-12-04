#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""HTTP/SSE load balancer for parallel coding sub-agents in front of independent N=1 `vegajet serve` workers.

    swarm_router.py --listen 127.0.0.1:8090 --worker http://127.0.0.1:8081 --worker http://127.0.0.1:8082 \\
                    --worker http://127.0.0.1:8083 [--max-queue 64] [--queue-timeout 600] [--affinity-wait 0.25]

Each worker runs one generation at a time (one GPU or one TP group each), so the router never sends a worker a
second request while one is in flight; extra requests wait in one FIFO queue (bounded: beyond --max-queue the
client gets 503 + Retry-After, like `vegajet serve` itself).

Routing: requests of the same conversation (same messages except the last one) prefer the same worker
(rendezvous hashing over healthy workers), so the worker's KV / prefix state for that sub-agent stays warm. If
the preferred worker is busy the request waits up to --affinity-wait seconds for it, then takes any idle worker.

Streaming responses (text/event-stream) are relayed chunk by chunk. When the client goes away the upstream
connection is closed immediately, so the worker sees the disconnect and stops generating (vegajet serve does).
A worker that refuses connections or fails its /health probe is taken out of rotation until a probe succeeds;
a request that could not be delivered to a worker is retried on another one (never after bytes reached the client).

Endpoints: POST /v1/chat/completions (routed), GET /v1/models (any healthy worker), GET /health (router state).
Responses carry X-Swarm-Worker: <index>. Standard library only.

DP=N: PrefixRouter assigns a request to the replica that already holds the longest matching prefix of its prompt
(ties: least loaded, then lowest index, so the choice is deterministic). It is what a data-parallel deployment
needs, where every replica holds the whole model and the KV state is the only thing that differs. Import it, or run
the offline proof with no worker and no socket:

    python3 tools/swarm_router.py --selftest
"""
import argparse
import hashlib
import http.client
import http.server
import json
import re
import select
import socket
import sys
import threading
import time
import urllib.parse


class Worker:
    def __init__(self, index, url):
        u = urllib.parse.urlparse(url)
        if u.scheme != "http" or not u.hostname:
            raise ValueError("worker URL must be http://host:port: %r" % url)
        self.index, self.url, self.host, self.port = index, url, u.hostname, u.port or 80
        self.healthy, self.busy, self.served, self.failures = True, False, 0, 0

    def state(self):
        return {"index": self.index, "url": self.url, "healthy": self.healthy, "busy": self.busy,
                "served": self.served, "failures": self.failures}


class Pool:
    """One FIFO queue over N single-slot workers."""

    def __init__(self, urls, max_queue, affinity_wait):
        self.workers = [Worker(i, u) for i, u in enumerate(urls)]
        self.max_queue, self.affinity_wait = max_queue, affinity_wait
        self.cv = threading.Condition()
        self.next_ticket = self.serving = 0
        self.waiting = 0
        self.skipped = set()  # tickets that left the line before their turn

    def ranked(self, key):
        def score(w):
            return hashlib.sha256(("%s|%d" % (key, w.index)).encode()).digest()
        return sorted((w for w in self.workers if w.healthy), key=score, reverse=True)

    def acquire(self, key, timeout, gone=lambda: False):
        """Returns a worker (marked busy), None on timeout / client gone, or 'full' when the queue is full."""
        with self.cv:
            # Requests that an idle worker will take (possibly after the short affinity wait) are not "queued".
            idle = sum(1 for w in self.workers if w.healthy and not w.busy)
            if self.waiting - idle >= self.max_queue:
                return "full"
            ticket = self.next_ticket
            self.next_ticket += 1
            self.waiting += 1
            deadline = time.monotonic() + timeout
            first_turn = None
            try:
                while True:
                    while self.serving in self.skipped:
                        self.skipped.discard(self.serving)
                        self.serving += 1
                    now = time.monotonic()
                    if ticket == self.serving:
                        if first_turn is None:
                            first_turn = now
                        order = self.ranked(key)
                        idle = [w for w in order if not w.busy]
                        if order and not order[0].busy:
                            pick = order[0]
                        elif idle and now - first_turn >= self.affinity_wait:
                            pick = idle[0]
                        else:
                            pick = None
                        if pick is not None:
                            pick.busy = True
                            self.serving += 1
                            self.cv.notify_all()
                            return pick
                    if now >= deadline or gone():
                        if ticket == self.serving:
                            self.serving += 1
                        else:  # leave the line: later tickets must not wait for this one
                            self.skipped.add(ticket)
                        self.cv.notify_all()
                        return None
                    self.cv.wait(min(0.05, max(0.0, deadline - now)))
            finally:
                self.waiting -= 1

    def release(self, w, ok=True, unhealthy=False):
        with self.cv:
            w.busy = False
            if ok:
                w.served += 1
            else:
                w.failures += 1
            if unhealthy:
                w.healthy = False
            self.cv.notify_all()

    def mark(self, w, healthy):
        with self.cv:
            if w.healthy != healthy:
                w.healthy = healthy
                self.cv.notify_all()

    def snapshot(self):
        with self.cv:
            return [w.state() for w in self.workers], self.waiting


def affinity_key(doc):
    msgs = doc.get("messages") if isinstance(doc, dict) else None
    if not isinstance(msgs, list) or not msgs:
        return ""
    head = msgs[:-1] if len(msgs) > 1 else msgs[:1]
    return hashlib.sha256(json.dumps(head, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# Prefix affinity for DP=N
#
# A DP=N deployment (core/tp3_plan Mode::Dp) runs N whole-model replicas, each with its own KV / prefix state, and
# never moves activations between them. The only thing that decides what a request costs is how much of its prefix
# the assigned replica already holds, so this router assigns each request to the replica with the longest matching
# prefix. Ties (including "no replica holds any of it") go to the lowest replica index, so the same request stream in
# the same order always produces the same assignment. Standard library only; nothing here opens a socket.

def token_ids(text):
    """Token proxy for prefix matching.

    The router has no tokenizer, so text becomes a sequence of integer ids, one per word or punctuation mark. Two
    texts that share a literal prefix share an id prefix, which is the only property the matcher uses; a collision
    can only cost a re-prefill on the chosen replica, never a wrong answer.
    """
    return tuple(int.from_bytes(hashlib.sha256(w.encode()).digest()[:4], "big")
                 for w in re.findall(r"\w+|[^\w\s]", text))


def request_prefix(doc):
    """Id sequence for an OpenAI-style chat request: every message, roles included, in order.

    The whole prompt (not just the history) is used, because the prompt of this turn is a prefix of the prompt of the
    next turn: once a replica has served a conversation it holds its KV up to that point.
    """
    msgs = doc.get("messages") if isinstance(doc, dict) else None
    if not isinstance(msgs, list) or not msgs:
        return ()
    parts = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        parts.append(str(m.get("role", "")))
        content = m.get("content")
        parts.append(content if isinstance(content, str) else json.dumps(content, sort_keys=True))
    return token_ids("\n".join(parts))


class ReplicaPrefix:
    """What one replica has already prefilled: a trie over the token ids it has served."""

    def __init__(self, index, name=""):
        self.index = index
        self.name = name
        self.root = {}
        self.served = 0

    def remember(self, tokens):
        node = self.root
        for t in tokens:
            node = node.setdefault(t, {})
        self.served += 1

    def match(self, tokens):
        """Length of the longest prefix of `tokens` this replica already holds."""
        node, n = self.root, 0
        for t in tokens:
            nxt = node.get(t)
            if nxt is None:
                break
            node, n = nxt, n + 1
        return n


class PrefixRouter:
    """Longest-prefix-first assignment over N replicas (one replica per GPU).

    assign(tokens, load=None) -> (replica index, matched prefix length). Ties are broken by the lowest in-flight
    count when `load` is given (a list, one entry per replica), and always by the lowest index last, so the choice is
    a pure function of its arguments and the recorded state.
    """

    def __init__(self, replicas):
        self.replicas = [ReplicaPrefix(i, str(name)) for i, name in enumerate(replicas)]

    def __len__(self):
        return len(self.replicas)

    def assign(self, tokens, load=None):
        if not self.replicas:
            return -1, 0
        if load is not None and len(load) != len(self.replicas):
            raise ValueError("load must have one entry per replica")
        best_index, best_matched, best_key = -1, 0, None
        for r in self.replicas:
            matched = r.match(tokens)
            key = (matched, -(load[r.index] if load is not None else 0), -r.index)
            if best_key is None or key > best_key:
                best_key, best_index, best_matched = key, r.index, matched
        return best_index, best_matched

    def record(self, index, tokens):
        if 0 <= index < len(self.replicas):
            self.replicas[index].remember(tokens)

    def route(self, doc, load=None):
        tokens = request_prefix(doc)
        index, matched = self.assign(tokens, load)
        self.record(index, tokens)
        return index, matched

    def stats(self):
        return [{"index": r.index, "name": r.name, "served": r.served} for r in self.replicas]


def selftest():
    """Offline proof of the prefix router: no socket, no worker, no filesystem."""
    failures = []

    def check(ok, what):
        if not ok:
            failures.append(what)

    def chat(*turns):
        msgs = []
        for role, text in turns:
            msgs.append({"role": role, "content": text})
        return {"messages": msgs}

    r = PrefixRouter(["http://a", "http://b", "http://c"])
    check(len(r) == 3, "three replicas")

    # A fresh prompt has no match anywhere and goes to replica 0 every time (deterministic tie-break).
    first = chat(("user", "explain the placement planner"))
    for _ in range(3):
        check(PrefixRouter(["a", "b", "c"]).assign(request_prefix(first)) == (0, 0),
              "empty state always picks replica 0")
    r.route(first)
    check(r.replicas[0].served == 1, "replica 0 recorded the first request")

    # The same request again: replica 0 holds the whole prefix.
    idx, matched = r.assign(request_prefix(first))
    check(idx == 0 and matched == len(request_prefix(first)), "full prefix hit on replica 0")

    # A strict extension of a prompt only replica 1 has seen matches longer there than on replica 0.
    other = chat(("system", "you are a kernel engineer"), ("user", "how do I split 16 K groups"))
    r.record(1, request_prefix(other))
    longer = dict(other, messages=other["messages"] + [{"role": "user", "content": "and 48 V heads?"}])
    idx, matched = r.assign(request_prefix(longer))
    check(idx == 1, "longest prefix wins over the tie-break")
    check(matched == len(request_prefix(other)), "the whole previous prompt matched")

    # Deterministic across identical, independently built routers fed the same stream.
    stream = [first, other, longer, chat(("user", "unrelated question"))]
    a, b = PrefixRouter(["a", "b", "c"]), PrefixRouter(["a", "b", "c"])
    seq_a = [a.route(d) for d in stream]
    seq_b = [b.route(d) for d in stream]
    check(seq_a == seq_b, "same stream, same assignments")

    # Load tie-break: with equal prefixes the emptier replica wins; "explain the placement planner" now matches
    # replica 0 only, so use two replicas that both hold it.
    r2 = PrefixRouter(["a", "b"])
    p = request_prefix(first)
    r2.record(0, p)
    r2.record(1, p)
    check(r2.assign(p) == (0, len(p)), "equal prefixes fall to the lowest index")
    check(r2.assign(p, load=[5, 0]) == (1, len(p)), "equal prefixes fall to the least loaded replica")
    check(r2.assign(p, load=[0, 5]) == (0, len(p)), "and back when the load flips")

    # A shared boilerplate system prompt matches for every conversation, and the request still lands on the replica
    # that has gone furthest down that prefix.
    boiler = ("system", "Answer in terse engineering prose.")
    r3 = PrefixRouter(["a", "b"])
    r3.record(0, request_prefix(chat(boiler, ("user", "one"))))
    r3.record(1, request_prefix(chat(boiler, ("user", "two"), ("assistant", "ok"), ("user", "three"))))
    idx, _ = r3.assign(request_prefix(chat(boiler, ("user", "two"), ("assistant", "ok"), ("user", "four"))))
    check(idx == 1, "shared system prompt does not hide the deeper match")

    if failures:
        for what in failures:
            print("FAIL " + what)
        print("swarm_router --selftest: %d failure(s)" % len(failures))
        return 1
    print("swarm_router --selftest: prefix affinity over DP=N replicas OK (deterministic, offline)")
    return 0


def make_handler(pool, args):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "vegajet-swarm-router"

        def log_message(self, fmt, *a):  # quiet by default
            if args.verbose:
                sys.stderr.write("router: " + fmt % a + "\n")

        def send_json(self, code, obj, extra=None):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def client_gone(self):
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except OSError:
                return True

        def do_GET(self):
            if self.path == "/health":
                workers, waiting = pool.snapshot()
                up = sum(w["healthy"] for w in workers)
                self.send_json(200 if up else 503, {"status": "ok" if up == len(workers) else ("degraded" if up else "down"),
                                                    "workers": workers, "queued": waiting})
                return
            if self.path == "/v1/models":
                for w in pool.ranked(""):
                    try:
                        c = http.client.HTTPConnection(w.host, w.port, timeout=5)
                        c.request("GET", "/v1/models")
                        r = c.getresponse()
                        body = r.read()
                        c.close()
                        self.send_response(r.status)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("X-Swarm-Worker", str(w.index))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    except OSError:
                        pool.mark(w, False)
                self.send_json(503, {"error": {"message": "no healthy worker", "type": "unavailable"}}, {"Retry-After": "1"})
                return
            self.send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
                return
            try:
                n = int(self.headers.get("Content-Length", "-1"))
            except ValueError:
                n = -1
            if n < 0 or n > args.max_body:
                self.send_json(413 if n > args.max_body else 411, {"error": {"message": "bad Content-Length", "type": "invalid_request_error"}})
                self.close_connection = True
                return
            body = self.rfile.read(n)
            try:
                doc = json.loads(body)
            except ValueError:
                self.send_json(400, {"error": {"message": "invalid JSON", "type": "invalid_request_error"}})
                return
            key = affinity_key(doc)
            for _attempt in range(len(pool.workers) + 1):
                w = pool.acquire(key, args.queue_timeout, self.client_gone)
                if w == "full":
                    self.send_json(503, {"error": {"message": "router queue is full", "type": "server_busy"}}, {"Retry-After": "1"})
                    return
                if w is None:
                    if not self.client_gone():
                        self.send_json(503, {"error": {"message": "no worker became free in time", "type": "server_busy"}},
                                       {"Retry-After": "1"})
                    self.close_connection = True
                    return
                outcome = self.forward(w, body)
                if outcome != "retry":
                    return
            self.send_json(502, {"error": {"message": "no worker accepted the request", "type": "bad_gateway"}})

        def forward(self, w, body):
            up = http.client.HTTPConnection(w.host, w.port, timeout=args.upstream_timeout)
            try:
                up.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
                r = up.getresponse()
            except OSError:
                up.close()
                pool.release(w, ok=False, unhealthy=True)  # refused / reset before any response: try another
                return "retry"
            if r.status == 503:  # worker busy (someone else talks to it directly): give it back and retry
                r.read()
                up.close()
                pool.release(w, ok=False)
                time.sleep(0.05)
                return "retry"
            ctype = r.getheader("Content-Type", "application/json")
            ok = True
            try:
                if ctype.startswith("text/event-stream"):
                    self.send_response(r.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("X-Swarm-Worker", str(w.index))
                    self.end_headers()
                    self.close_connection = True
                    while True:
                        chunk = r.read1(65536)
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except OSError:  # client gone: drop upstream now so the worker cancels
                            ok = False
                            break
                else:
                    data = r.read()
                    self.send_response(r.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("X-Swarm-Worker", str(w.index))
                    self.end_headers()
                    self.wfile.write(data)
            except OSError:
                ok = False
            finally:
                try:
                    up.sock and up.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                up.close()
                pool.release(w, ok=ok)
            return "done"

    return Handler


def health_loop(pool, interval, stop):
    while not stop.wait(interval):
        for w in pool.workers:
            if w.busy and w.healthy:
                continue  # an N=1 worker answers /health while generating, but skip it to keep probes cheap
            try:
                c = http.client.HTTPConnection(w.host, w.port, timeout=2)
                c.request("GET", "/health")
                ok = c.getresponse().status == 200
                c.close()
            except OSError:
                ok = False
            pool.mark(w, ok)


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError, TimeoutError)):
            return  # client went away between keep-alive requests: nothing to report
        super().handle_error(request, client_address)


class Router:
    """Embeddable router (used by the tests): Router(args).start() / .stop(); .port is the bound port."""

    def __init__(self, args):
        self.pool = Pool(args.worker, args.max_queue, args.affinity_wait)
        host, port = args.listen.rsplit(":", 1)
        self.httpd = _Server((host, int(port)), make_handler(self.pool, args))
        self.port = self.httpd.server_address[1]
        self.stop_ev = threading.Event()
        self.threads = [threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True),
                        threading.Thread(target=health_loop, args=(self.pool, args.health_interval, self.stop_ev), daemon=True)]

    def start(self):
        for t in self.threads:
            t.start()
        return self

    def stop(self):
        self.stop_ev.set()
        self.httpd.shutdown()
        self.httpd.server_close()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", default="127.0.0.1:8090", help="host:port (port 0: ephemeral)")
    ap.add_argument("--worker", action="append", required=True, help="worker base URL (repeat once per worker)")
    ap.add_argument("--max-queue", type=int, default=64)
    ap.add_argument("--queue-timeout", type=float, default=600.0, help="seconds a request may wait for a worker")
    ap.add_argument("--affinity-wait", type=float, default=0.25, help="seconds to wait for the preferred worker")
    ap.add_argument("--health-interval", type=float, default=2.0)
    ap.add_argument("--upstream-timeout", type=float, default=900.0)
    ap.add_argument("--max-body", type=int, default=8 << 20)
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--selftest" in argv:  # offline proof of the prefix router; needs no worker, no socket
        return selftest()
    args = parse_args(argv)
    r = Router(args).start()
    print("swarm_router listening on %s (port %d), %d workers" % (args.listen, r.port, len(args.worker)), flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        r.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
