#!/usr/bin/env python3
"""Mistral 5 Nano on this workstation: one engine that stays loaded, behind a local OpenAI-style address.

  nano.py serve [--lanes 4] [--port 8137] [--cache-mb 6144]    inside a gpuq job with all three cards
  nano.py chat [--port 8137]                                   a chat in the terminal, needs no card
  nano.py ask "question"                                       one answer

Greedy decoding. Batch shapes can affect close decisions. The server listens on 127.0.0.1 only."""
import array, functools, argparse, http.server, itertools, json, os, pathlib, signal, subprocess, sys, threading, urllib.request
import re, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from m5n_tok import Tekken

# Direct invocations default to the public checkout layout, like vegajet-run.
WEIGHTS = pathlib.Path(os.environ.get("VEGAJET_HOME") or HERE.parents[1]) / "weights" / "mistral-nano"
MODEL = os.environ.get("VEGAJET_NANO_MODEL") or str(WEIGHTS)
TOKENIZER = os.environ.get("VEGAJET_NANO_TOKENIZER") or str(WEIGHTS / "tekken.json")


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


def answer_parts(tok, out):
    """Split generated IDs on special tokens. An unfinished thought has no visible text."""
    begin, end = tok.special["[THINK]"], tok.special["[/THINK]"]
    body, think = out[:-1] if out[-1] == tok.eos else out, []
    if body[:1] == [begin]:
        n = body.index(end) if end in body else len(body)
        think, body = body[1:n], body[n + 1:]
    return think, body


def message(tok, out):
    think, body = answer_parts(tok, out)
    msg = {"role": "assistant", "content": tok.decode(body), "token_ids": out}
    if think:
        msg["reasoning_content"] = tok.decode(think)
    return msg


def prefix_path(binary,model_path,lanes):
    import hashlib
    engine = pathlib.Path(binary).resolve()
    model = pathlib.Path(model_path).stat()
    key = hashlib.sha256(repr(("prefix-v1",model.st_dev,model.st_ino,model.st_size,model.st_mtime_ns,model.st_ctime_ns,lanes)).encode())
    for path in [engine,*sorted(engine.parent.glob("long20_*.co"))]:
        key.update(path.name.encode())
        key.update(hashlib.sha256(path.read_bytes()).digest())
    path = f"/dev/shm/m5n-{os.getuid()}-{key.hexdigest()}.prefix"
    return path


def loaded_r5d(ready, overlay_requested):
    arm = ready.get("nano_r5d")  # stdout READY from the native loader, not a filename/arg
    if arm not in (None, "off"):
        if not isinstance(arm, str) or not re.fullmatch(r"(?:0\.85|1\.0):(?:subspace|nearest):[a-f0-9]{64}", arm):
            raise ValueError("Invalid native Nano R5d identity")
    if overlay_requested != (arm is not None and arm != "off"):
        raise ValueError("Requested Nano R5d state differs from the native loader; rebuild or select the correct engine")
    return arm


def check_r5d(q, arm):
    if arm not in (None, "off") and "nano_r5d" not in q:
        raise ValueError("This experimental server requires its exact nano_r5d identity")
    if "nano_r5d" in q and (arm is None or q["nano_r5d"] != arm):
        raise ValueError("Requested Nano R5d identity differs from the running server")
    if arm not in (None, "off") and ("concise_scale" in q or q.get("nano_weights", "original") != "original"):
        raise ValueError("R5d cannot be combined with Concise or alternative weights")


class Engine:
    def __init__(self, a):
        cmd = [a.engine, "--gguf", a.model, "--devices", "0,1,2", "--shortlist", "262144", "--serve", "--spec", "mtp",
               "--prompt-cache", str(a.cache_mb), "--eos", str(a.tok.eos)]
        if a.share_prefix:
            cmd += ["--share-prefix"]
        if a.retain_two:
            cmd += ["--retain-two"]
        if a.draft_map:
            cmd += ["--draft-map", a.draft_map]
        if a.wide_verify:
            cmd += ["--wide-verify"]
        self.archive=None
        self.send_tail=False
        self.tail_ok=False
        self.wire_id,self.wire_tokens=0,[]
        self.wire=False
        if a.independent:
            if a.archive or a.prefix_cache or a.save_prefix or not a.swarm:
                raise SystemExit("independent requires swarm without shared snapshots")
            cmd += ["--max-k",str(a.depth)]
        if a.archive:
            path=pathlib.Path(a.archive)
            if not (a.share_prefix and a.retain_two and a.wide_verify and a.lanes==10 and path.name==pathlib.Path(prefix_path(HERE/"../../../work/wave/vj_m5n_engine",a.model,8)).name):
                raise SystemExit("archive needs verified model and ten shared lanes")
            with path.open('rb') as f:
                f.seek(24)
                self.archive=array.array('i')
                self.archive.fromfile(f,249984)
            cmd += ["--snapshot",str(path),"--max-k",str(a.depth)]
        elif a.prefix_cache or a.save_prefix:
            path = prefix_path(a.engine,a.model,a.lanes)
            print("RAM prefix",path,flush=True)
            cmd += ["--snapshot",path]
            if a.save_prefix:
                cmd += ["--save-prefix"]
        if a.lanes > 1:
            cmd += ["--lanes", str(a.lanes)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.wait, self.lock, self.pipe, self.count, self.room, self.alive = {}, threading.Lock(), threading.Lock(), itertools.count(1), 0, True
        try:
            for line in self.p.stdout:
                if line.startswith("VJ_M5N_READY "):
                    ready = json.loads(line.split(" ", 1)[1])
                    self.r5d = loaded_r5d(ready, bool(os.environ.get("VJ_NANO_R5D_OVERLAY")))
                    if self.r5d is not None:
                        if ready.get("lanes") != a.lanes:
                            raise ValueError("Native lane count differs from requested Nano qualification profile")
                        if a.profile is not None and ready.get("native_profile") != a.profile:
                            raise ValueError("Native precision build differs from the requested Nano profile")
                    self.wire = a.independent and json.loads(line.split(" ",1)[1]).get("wire_prefix",False)
                    self.tail_ok = bool(self.archive) and json.loads(line.split(" ",1)[1]).get("tail_ok",False)
                    self.room = json.loads(line.split(" ", 1)[1])["positions"]
                    if getattr(a, "ctx", None) is not None:
                        if a.ctx > self.room:
                            raise SystemExit(f"requested context {a.ctx} exceeds engine capacity {self.room}")
                        self.room = a.ctx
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
                        w[1]["done_ns"] = time.monotonic_ns()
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
                if self.send_tail:
                    ids=ids[249984:]
                request={"id": n, "ids": ids, "max_new": max_new}
                # Compare the complete token prefix under the pipe lock. A
                # different system message or edited document sends full IDs.
                if self.wire:
                    count=len(self.wire_tokens)
                    if count and len(ids)>count and ids[:count]==self.wire_tokens:
                        request.update(base=self.wire_id,ids=ids[count:])
                    elif len(ids)>8192:
                        self.wire_id=n
                        self.wire_tokens=ids[:(len(ids)-1)//1024*1024]
                self.p.stdin.write(json.dumps(request,separators=(",",":")) + "\n")
                self.p.stdin.flush()
                w[1]["sent_ns"] = time.monotonic_ns()
        except (OSError, ValueError):
            with self.lock:
                self.wait.pop(n, None)
            raise RuntimeError("the engine has stopped")
        w[0].wait()
        if "error" in w[1]:
            raise RuntimeError(w[1]["error"])
        if self.tail_ok and w[1].get("cached_tokens",0)>=249984:
            self.send_tail=True
        return w[1]


def serve(a):
    a.tok = tok = Tekken(a.tokenizer)
    if os.path.isdir(a.model):
        a.model = str(next(pathlib.Path(a.model).glob("*.gguf")))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print("loading the model, about 2.5 minutes ...", flush=True)
    engine = Engine(a)
    if a.swarm:
        # Pi resends entire messages on every turn. Only cache bounded text,
        # and return fresh lists because encode() appends chat delimiters.
        original = tok.encode
        common = ""
        if engine.archive is not None:
            # Tekken never joins a newline to a following ASCII letter.
            parts = list(engine.archive)
            if tok.special["[INST]"] in parts:
                text = tok.decode(parts[parts.index(tok.special["[INST]"])+1:])
                cut = text.rfind("\n")+1
                if cut > 8192:
                    common = text[:cut]
                    head = array.array("I",original(common))
        # Different tasks on a long document can arrive together. Single-flight
        # only the immutable text encoding. Device caches remain lane-private.
        doc_lock = threading.Lock()
        @functools.lru_cache(maxsize=10)
        def document(text):
            return array.array("I", original(text))
        @functools.lru_cache(maxsize=32 if engine.room > 8192 else 128)
        def cached(text):
            if common and text.startswith(common):
                tail = text[len(common):]
                if tail[:1].isascii() and tail[:1].isalpha():
                    return head + array.array("I", original(tail))
            if a.independent and len(text)>8192:
                cut=text.rfind("\n")+1
                if cut>8192 and text[cut:cut+1].isascii() and text[cut:cut+1].isalpha():
                    with doc_lock:
                        prefix=document(text[:cut])
                    return prefix + array.array("I",original(text[cut:]))
            return array.array("I", original(text))
        tok.encode = lambda text: list(cached(text)) if len(text) <= (1048576 if engine.room > 8192 else 32768) else original(text)
    # Standalone invocations keep their historical waiting room. The unified
    # launcher requests a strict (possibly smaller) active admission ceiling.
    slots = threading.BoundedSemaphore(a.max_concurrent_requests or 48)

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
            # Attach loaded-weight identity to the model listing just before serialization.
            if code == 200 and self.path == "/v1/models" and engine.r5d is not None:
                for item in body["data"]:
                    item["nano_r5d"] = engine.r5d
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
                # The older eight-chat service advertises the same model and context.
                # Let clients verify the running profile before sending any text.
                model = {"id": "mistral-5-nano", "object": "model", "context_length": engine.room,
                         "lanes": a.lanes, "independent": a.independent, "profile": a.profile,
                         "max_concurrent_requests": a.max_concurrent_requests or a.lanes}
                return self.send(200, {"object": "list", "data": [model]})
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
                check_r5d(q, engine.r5d)
                if "nano_profile" in q and q["nano_profile"] != a.profile:
                    raise ValueError("the requested Nano profile differs from the running server")
                ids = encode(tok, q["messages"], q.get("reasoning_effort") or ("low" if a.swarm else "high"))
                if engine.archive is not None and (len(ids)<=249984 or array.array("i",ids[:249984])!=engine.archive):
                    raise ValueError("this ten-lane server requires the matching 249984-token archive")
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
            if engine.r5d is not None:
                base["nano_r5d"] = engine.r5d
            finish = "stop" if out[-1] == tok.eos else "length"
            usage = {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out),
                     "prompt_tokens_details": {"cached_tokens": r.get("cached_tokens", 0)}}
            if a.metrics:
                # Count the actual IDs. Decoding and then tokenizing a truncated
                # byte sequence or a different valid BPE split can change the count.
                metrics = {
                    "id": r["id"], "prompt": len(ids), "cached": r.get("cached_tokens", 0),
                    "generated": len(out), "visible": len(answer_parts(tok, out)[1]),
                    "finish": finish, **{k: r[k] for k in (
                        "prefill_ms", "decode_ms", "drafted", "accepted", "sent_ns", "done_ns",
                        "lane", "lanes", "chunk", "k_hist", "steps_by_rows") if k in r}
                }
                if engine.r5d is not None:
                    metrics["nano_r5d"] = engine.r5d
                sys.stdout.write("NANO_METRICS " + json.dumps(metrics) + "\n")
                sys.stdout.flush()
            if q.get("stream"):  # the whole answer in one piece, for clients that only stream
                parts = [{**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": msg, "finish_reason": None}]},
                         {**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage}]
                return self.send(200, b"".join(b"data: " + json.dumps(p).encode() + b"\n\n" for p in parts) + b"data: [DONE]\n\n", "text/event-stream")
            self.send(200, {**base, "object": "chat.completion", "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage,
                            "timings": {"prefill_ms": r["prefill_ms"], "decode_ms": r["decode_ms"], "drafted": r["drafted"], "accepted": r["accepted"]}})

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 64

        def handle_error(self, request, client_address):
            # A coordinator can cancel many streams while the engine exits.
            if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
                return
            super().handle_error(request, client_address)

    try:
        with Server(("127.0.0.1", a.port), Handler) as s:
            print(f"ready: http://127.0.0.1:{a.port}/v1  ({a.lanes} chat(s) at once, {engine.room} tokens each)", flush=True)
            threading.Thread(target=lambda: (engine.p.wait(), s.shutdown()), daemon=True).start()
            s.serve_forever()
            raise SystemExit(f"the engine ended by itself, code {engine.p.wait()}")
    except KeyboardInterrupt:
        pass
    finally:  # the engine frees the cards in order; it needs a moment
        # Idle EOF lets the scheduler publish its thermal and split counters.
        with engine.lock:
            busy = bool(engine.wait)
            engine.alive = False
        if not busy:
            try:
                engine.p.stdin.close()
                engine.p.wait(timeout=4)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                pass
        if engine.p.poll() is None:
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
    v.add_argument("--profile", choices=("q8", "turbo"), help="production launcher label for /v1/models")
    v.add_argument("--lanes", type=int, default=4, choices=range(1, 9))
    v.add_argument("--max-concurrent-requests", type=int, help="admit at most this many requests; excess returns 503")
    v.add_argument("--ctx", type=int, help="cap each chat at this many tokens (must fit the engine)")
    v.add_argument("--independent", action="store_true", help="ten private GPU contexts on the packed build")
    v.add_argument("--archive", help="NVMe shared prefix for the ten-lane build")
    v.add_argument("--depth",type=int,choices=(0,1,2,3),default=1)
    v.add_argument("--prefix-cache",action="store_true",help="restore matching 249984-token RAM checkpoint")
    v.add_argument("--save-prefix",action="store_true",help="also publish first 249984-token checkpoint in owner-only RAM")
    v.add_argument("--wide-verify",action="store_true",help="probe two-pass confidence-ranked MTP verification")
    v.add_argument("--draft-map", help="sorted frequency shortlist for the MTP screen")
    v.add_argument("--share-prefix", action="store_true", help="copy only exact matching checkpoints across lanes")
    v.add_argument("--retain-two", action="store_true", help="hold two evicted prefix checkpoints in host RAM")
    v.add_argument("--metrics", action="store_true", help="log counts and timings without message text")
    v.add_argument("--swarm", action="store_true", help="eight or ten chats, low reasoning effort and exact message token cache")
    v.add_argument("--cache-mb", type=int, default=6144)
    v.add_argument("--engine", default=str(HERE / "vj_m5n_engine"))
    v.add_argument("--model", default=MODEL)
    v.add_argument("--tokenizer", default=TOKENIZER)
    sub.add_parser("chat")
    sub.add_parser("ask").add_argument("text")
    a = p.parse_args()
    if a.what == "serve":
        if a.ctx is not None and a.ctx <= 0:
            p.error("--ctx must be positive")
        if not a.depth and not a.independent:
            p.error("raw swarm comparison requires the independent build")
        if a.swarm:
            a.lanes = 10 if a.archive or a.independent else 8
        elif a.lanes > 4:
            p.error("use the swarm launcher for eight lanes")
        if a.max_concurrent_requests is not None and not 1 <= a.max_concurrent_requests <= a.lanes:
            p.error("--max-concurrent-requests must fit the number of physical lanes")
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
