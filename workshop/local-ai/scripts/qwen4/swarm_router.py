#!/usr/bin/env python3
"""Qwen4 swarm router: one OpenAI-compatible endpoint in front of N single-card llama-server workers.
Prefix affinity: a conversation (hash of its first system+user message, or the request's "user" field) always
goes to the same worker, so that worker's prompt/prefix cache keeps hitting. New conversations go to the worker
with the fewest in-flight requests. Streams SSE through unchanged. Stdlib only.
usage: swarm_router.py --port 8100 --workers 8101,8102,8103"""
import argparse, hashlib, http.client, http.server, json, threading

LOCK = threading.Lock()
INFLIGHT = {}
AFFINITY = {}          # conversation key -> worker port (bounded LRU-ish)
MAX_AFF = 4096

def conv_key(body):
    try:
        d = json.loads(body or b"{}")
    except ValueError:
        return None
    if d.get("user"):
        return "u:" + str(d["user"])
    msgs = d.get("messages") or []
    head = [m for m in msgs if m.get("role") in ("system", "developer")][:1] + \
           [m for m in msgs if m.get("role") == "user"][:1]
    if not head:
        return None
    return "p:" + hashlib.sha1(json.dumps(head, sort_keys=True).encode()).hexdigest()

def pick(key, workers):
    with LOCK:
        w = AFFINITY.get(key) if key else None
        if w is None:
            w = min(workers, key=lambda p: INFLIGHT.get(p, 0))
            if key:
                if len(AFFINITY) >= MAX_AFF:
                    AFFINITY.pop(next(iter(AFFINITY)))
                AFFINITY[key] = w
        INFLIGHT[w] = INFLIGHT.get(w, 0) + 1
        return w

def done(w):
    with LOCK:
        INFLIGHT[w] -= 1

class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _proxy(self, method):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        if self.path in ("/health", "/v1/models") and method == "GET":
            w = self.server.workers[0]
        else:
            w = pick(conv_key(body), self.server.workers)
        try:
            c = http.client.HTTPConnection("127.0.0.1", w, timeout=3600)
            hdr = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length")}
            if body is not None:
                hdr["Content-Length"] = str(len(body))
            c.request(method, self.path, body, hdr)
            r = c.getresponse()
            self.send_response(r.status)
            chunked = r.getheader("Content-Length") is None
            for k, v in r.getheaders():
                if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                    self.send_header(k, v)
            self.send_header("X-Swarm-Worker", str(w))
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            else:
                self.send_header("Content-Length", r.getheader("Content-Length"))
            self.end_headers()
            while True:
                chunk = r.read1(65536) if chunked else r.read(65536)
                if not chunk:
                    break
                if chunked:
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()
            if chunked:
                self.wfile.write(b"0\r\n\r\n")
        except Exception as e:  # worker down / client gone
            try:
                self.send_error(502, f"worker {w}: {e}")
            except Exception:
                pass
        finally:
            if self.path not in ("/health", "/v1/models"):
                done(w)
    def do_GET(self): self._proxy("GET")
    def do_POST(self): self._proxy("POST")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8100); ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--workers", default="8101,8102,8103")
    a = ap.parse_args()
    s = http.server.ThreadingHTTPServer((a.host, a.port), H)
    s.workers = [int(p) for p in a.workers.split(",")]
    print(f"swarm router on {a.host}:{a.port} -> {s.workers}", flush=True)
    s.serve_forever()

if __name__ == "__main__":
    main()
