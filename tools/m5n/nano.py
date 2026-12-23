#!/usr/bin/env python3
"""Mistral 5 Nano: one engine that stays loaded, behind a local OpenAI-style address.

  nano.py serve [--lanes 4] [--port 8137] [--cache-mb 6144]    needs all three cards
  nano.py chat [--port 8137]                                   a chat in the terminal, needs no card
  nano.py ask "question"                                       one answer

Greedy decoding only: the same prompt always gives the same answer. The server listens on 127.0.0.1 only."""
import argparse, http.server, itertools, json, os, pathlib, signal, subprocess, sys, threading, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from m5n_tok import Tekken

MODEL = os.environ.get("VJ_NANO_MODEL", "models/mistral-nano")
TOKENIZER = os.environ.get("VJ_NANO_TOKENIZER", os.path.join(MODEL, "tekken.json"))


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        return "".join(p["text"] for p in content)
    raise ValueError("only text messages are supported")


def encode(tok, messages, effort):
    """The chat template of m5n_tok.encode_chat, for any number of turns."""
    s, system, turns = tok.special, [], []
    for m in messages:
        role, text = m["role"], text_of(m["content"])
        if role in ("system", "developer"):
            if turns:
                raise ValueError("a system message must come first")
            system.append(text)
        elif role in ("user", "assistant"):
            if (role == "user") != (len(turns) % 2 == 0):
                raise ValueError("user and assistant messages must alternate, user first")
            turns.append((text, m.get("token_ids")))
        else:
            raise ValueError("unknown role " + str(role))
    if len(turns) % 2 == 0:
        raise ValueError("the last message must be from the user")
    ids = [tok.bos]
    if system:
        ids += [s["[SYSTEM_PROMPT]"]] + tok.encode("\n\n".join(system)) + [s["[/SYSTEM_PROMPT]"]]
    ids += [s["[MODEL_SETTINGS]"]] + tok.encode(json.dumps({"reasoning_effort": effort})) + [s["[/MODEL_SETTINGS]"]]
    for i, (text, known) in enumerate(turns):
        if i % 2 == 0:
            ids += [s["[INST]"]] + tok.encode(text) + [s["[/INST]"]]
        else:  # an answer goes back in as the tokens the model wrote, if the client kept them
            body = [int(t) for t in known] if known else tok.encode(text)
            if s["[THINK]"] in body and s["[/THINK]"] not in body:  # cut off while thinking: close it
                body = [t for t in body if t != tok.eos] + [s["[/THINK]"]]
            ids += body if body and body[-1] == tok.eos else body + [tok.eos]
    return ids


def message(tok, out):
    """The tokens of an answer as a chat message. Only the special tokens count as marks, not the same letters in a text.
    Cut off while thinking: all of it is reasoning, there is no answer yet."""
    begin, end = tok.special["[THINK]"], tok.special["[/THINK]"]
    body, think = out[:-1] if out[-1] == tok.eos else out, []
    if body[:1] == [begin]:
        n = body.index(end) if end in body else len(body)
        think, body = body[1:n], body[n + 1:]
    msg = {"role": "assistant", "content": tok.decode(body), "token_ids": out}
    if think:
        msg["reasoning_content"] = tok.decode(think)
    return msg


class Engine:
    def __init__(self, a):
        cmd = [a.engine, "--gguf", a.model, "--devices", "0,1,2", "--shortlist", "262144", "--serve", "--spec", "mtp",
               "--prompt-cache", str(a.cache_mb), "--eos", str(a.tok.eos)]
        if a.lanes > 1:
            cmd += ["--lanes", str(a.lanes)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.wait, self.lock, self.pipe, self.count, self.room, self.alive = {}, threading.Lock(), threading.Lock(), itertools.count(1), 0, True
        try:
            for line in self.p.stdout:
                if line.startswith("VJ_M5N_READY "):
                    self.room = json.loads(line.split(" ", 1)[1])["positions"]
                    break
            else:
                raise SystemExit("the engine ended before it was ready")
        except BaseException:  # also a stop while the model loads: never leave the engine behind
            self.p.terminate()
            if self.p.wait() == 4:
                raise SystemExit(4)
            raise
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        try:
            for line in self.p.stdout:
                if line.startswith(("VJ_M5N_RESULT ", "VJ_M5N_ERROR ")):
                    d = json.loads(line.split(" ", 1)[1])
                    with self.lock:
                        w = self.wait.pop(d["id"], None)
                    if w:
                        w[1].update(d)
                        w[0].set()
        finally:
            self.close()

    def close(self):
        with self.lock:
            self.alive = False
            for ev, d in self.wait.values():
                d["error"] = "the engine has stopped"
                ev.set()
            self.wait.clear()

    def run(self, ids, max_new):
        w = (threading.Event(), {})
        with self.lock:
            if not self.alive:
                raise RuntimeError("the engine has stopped")
            n = next(self.count)
            self.wait[n] = w
        try:  # not under `lock`: the reader needs that one, and the engine may be waiting for the reader
            with self.pipe:
                self.p.stdin.write(json.dumps({"id": n, "ids": ids, "max_new": max_new}) + "\n")
                self.p.stdin.flush()
        except (OSError, ValueError):
            with self.lock:
                self.wait.pop(n, None)
            raise RuntimeError("the engine has stopped")
        w[0].wait()
        if "error" in w[1]:
            raise RuntimeError(w[1]["error"])
        return w[1]


def serve(a):
    a.tok = tok = Tekken(a.tokenizer)
    if os.path.isdir(a.model):
        a.model = str(next(pathlib.Path(a.model).glob("*.g" "guf")))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print("loading the model, about 2.5 minutes ...", flush=True)
    engine = Engine(a)
    slots = threading.BoundedSemaphore(48)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 600  # of a silent connection

        def allowed(self):
            """Programs on this computer only: a web page in a browser sends an Origin, a rebound name another Host."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host in ("127.0.0.1", "localhost") and not self.headers.get("Origin"):
                return True
            self.close_connection = True
            self.send(403, {"error": {"message": "only for programs on this computer"}})
            return False

        def log_message(self, *_):
            pass

        def send(self, code, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.allowed():
                return
            if self.path == "/v1/models":
                return self.send(200, {"object": "list", "data": [{"id": "mistral-5-nano", "object": "model"}]})
            self.send(404, {"error": {"message": "unknown path"}})

        def do_POST(self):
            if not self.allowed():
                return
            if not slots.acquire(blocking=False):
                self.close_connection = True
                return self.send(503, {"error": {"message": "too many requests are waiting"}})
            try:
                self.answer()
            finally:
                slots.release()

        def answer(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 < n <= 16 << 20:
                    raise ValueError("a request needs a body of at most 16 MB")
                q = json.loads(self.rfile.read(n))
                if self.path != "/v1/chat/completions":
                    return self.send(404, {"error": {"message": "unknown path"}})
                ids = encode(tok, q["messages"], q.get("reasoning_effort") or "high")
                room = engine.room - len(ids)
                if room < 1:
                    raise ValueError(f"the prompt has {len(ids)} tokens, a chat holds {engine.room}")
                want = q.get("max_completion_tokens") or q.get("max_tokens") or 4096
                r = engine.run(ids, max(1, min(int(want), room)))
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                self.close_connection = True
                return self.send(400, {"error": {"message": f"{type(e).__name__}: {e}"}})
            except RuntimeError as e:
                return self.send(503, {"error": {"message": str(e)}})
            out = r["ids"]
            msg = message(tok, out)
            base = {"id": f"nano-{r['id']}", "model": "mistral-5-nano", "created": 0}
            finish = "stop" if out[-1] == tok.eos else "length"
            usage = {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out),
                     "prompt_tokens_details": {"cached_tokens": r.get("cached_tokens", 0)}}
            if q.get("stream"):  # the whole answer in one piece, for clients that only stream
                parts = [{**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": msg, "finish_reason": None}]},
                         {**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage}]
                return self.send(200, b"".join(b"data: " + json.dumps(p).encode() + b"\n\n" for p in parts) + b"data: [DONE]\n\n", "text/event-stream")
            self.send(200, {**base, "object": "chat.completion", "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage,
                            "timings": {"prefill_ms": r["prefill_ms"], "decode_ms": r["decode_ms"], "drafted": r["drafted"], "accepted": r["accepted"]}})

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 64

    try:
        with Server(("127.0.0.1", a.port), Handler) as s:
            print(f"ready: http://127.0.0.1:{a.port}/v1  ({a.lanes} chat(s) at once, {engine.room} tokens each)", flush=True)
            threading.Thread(target=lambda: (engine.p.wait(), s.shutdown()), daemon=True).start()
            s.serve_forever()
            raise SystemExit(f"the engine ended by itself, code {engine.p.wait()}")
    except KeyboardInterrupt:
        pass
    finally:  # the engine frees the cards in order; it needs a moment
        engine.p.terminate()
        code = engine.p.wait()
        if code not in (0, 130, 143, -signal.SIGINT, -signal.SIGTERM):  # 4: the cards were not released in order
            print(f"the engine ended with code {code}", file=sys.stderr)
            sys.exit(code if code > 0 else 1)


def post(port, messages):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps({"messages": messages}).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r) as f:
            return json.load(f)
    except urllib.error.HTTPError as e:
        raise SystemExit("error: " + json.load(e)["error"]["message"])
    except urllib.error.URLError:
        raise SystemExit(f"no server on port {port}; start it with: nano.py serve")


def show(d):
    m, u, t = d["choices"][0]["message"], d["usage"], d["timings"]
    print(m["content"].strip() or "(no answer)")
    if d["choices"][0]["finish_reason"] == "length":
        print("\n[cut off: the limit of tokens was reached" + ("" if m["content"].strip() else " while the model was still thinking") + "]")
    n = u["completion_tokens"]
    speed = f", {(n - 1) / t['decode_ms'] * 1000:.0f} tok/s" if n > 1 and t["decode_ms"] else ""
    print(f"\n[{u['prompt_tokens']} prompt tokens, {u['prompt_tokens_details']['cached_tokens']} from the cache, read in {t['prefill_ms']:.0f} ms; {n} written{speed}]")
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8137)
    sub = p.add_subparsers(dest="what", required=True)
    v = sub.add_parser("serve")
    v.add_argument("--lanes", type=int, default=4, choices=range(1, 5))
    v.add_argument("--cache-mb", type=int, default=6144)
    v.add_argument("--engine", default=str(HERE / "vj_m5n_engine"))
    v.add_argument("--model", default=MODEL)
    v.add_argument("--tokenizer", default=TOKENIZER)
    sub.add_parser("chat")
    sub.add_parser("ask").add_argument("text")
    a = p.parse_args()
    if a.what == "serve":
        return serve(a)
    if a.what == "ask":
        return show(post(a.port, [{"role": "user", "content": a.text}]))
    talk = []
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            return print()
        if line:
            talk.append({"role": "user", "content": line})
            talk.append(show(post(a.port, talk)))


if __name__ == "__main__":
    main()
