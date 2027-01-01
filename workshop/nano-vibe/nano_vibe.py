#!/usr/bin/env python3
"""Mistral 5 Nano on this workstation: one engine that stays loaded, behind a local OpenAI-style address.

  nano.py serve [--lanes 4] [--port 8137] [--cache-mb 6144]    inside a gpuq job with all three cards
  nano.py chat [--port 8137]                                   a chat in the terminal, needs no card
  nano.py ask "question"                                       one answer

Greedy decoding. Batch shapes can affect close decisions. The server listens on 127.0.0.1 only."""
import array, functools, argparse, http.server, itertools, json, os, pathlib, signal, subprocess, sys, threading, urllib.request
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from m5n_tok import Tekken
from v15_protocol import is_v15_request, normalize_tools, encode_v15, message_v15

MODEL = "/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4"
TOKENIZER = "/srv/dev-bulk/builds/m5n/engine/work/tekken.json"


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
            if known is not None and (not isinstance(known, list) or
                    any(type(t) is not int or not 0 <= t < 262144 for t in known)):
                raise ValueError("invalid assistant token_ids")
            body = known.copy() if known else tok.encode(text)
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


def stream_chunks(base, msg, finish, usage):
    """The two SSE payloads sent for both legacy and native completions."""
    return [
        {**base, "object": "chat.completion.chunk",
         "choices": [{"index": 0, "delta": msg, "finish_reason": None}]},
        {**base, "object": "chat.completion.chunk",
         "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage},
    ]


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


FAST_PROFILES = ("fast", "fast-turbo", "fast-turbo-max")
STAGED_PROFILES = ("swarm-stage", "swarm-stage-turbo", "swarm-turbo-max")
ADAPTER_SHA = "96f2893034c59200f943d3805657f2a84f1c17979de5229a387f33af2c01cd01"
HERETIC = "/srv/ai/models/mistral/nemochonk-nano-95b-heretic-q8-mxfp4/NemoChonk-Nano-95B-A7B-Heretic-Q8_0.gguf"
FAST_LIMITS = {"1": 1048576, "2": 1048576, "3": 524288, "4": 262144}


def fast_admit(active, prompt_tokens, requested):
    """Reserve one short slot or one aligned pair. Never resize another request."""
    width = len(active) + 1
    if width > 4:
        raise RuntimeError("Nano fast is busy with four chats. Use nano-swarm for 5–10 workers.")
    limit = FAST_LIMITS[str(width)]
    if not 0 < prompt_tokens < limit or requested < 1:
        raise ValueError(f"{width} active chat(s) allow {limit} positions including output")
    generated = min(requested, limit - prompt_tokens)
    positions = [*active.values(), prompt_tokens + generated]
    if sum(1 + (n > 524288) for n in positions) > 4:
        raise RuntimeError("A long chat is using the space this request needs. Wait for it to finish.")
    return generated


def checked_scale(v):
    if type(v) not in (int, float) or not 0 <= v <= 1 or 0 < v <= 2.0**-150:
        raise ValueError("concise_scale must be a number in [0,1]")
    return float(v)


def request_scale(q, profile, default):
    """The alias selects a resident adapter. Never switch target weights."""
    aliases = [profile + "-concise"] if profile else []
    if profile in ("swarm-stage", "swarm-stage-turbo"):
        aliases.append(profile.replace("-stage", "") + "-concise")
    requested = q.get("nano_profile", profile)
    if requested != profile and requested not in aliases:
        raise ValueError("the requested Nano profile differs from the running server")
    model = q.get("model")
    named = model == "mistral-5-nano-concise" or any(model == "nano-" + alias for alias in aliases)
    if isinstance(model, str) and model.startswith("nano-") and model.endswith("-concise") and not named:
        raise ValueError("the concise model alias differs from the running server")
    concise = requested in aliases or named
    if default is None and (concise or "concise_scale" in q):
        raise ValueError("this engine has no resident concise adapter")
    v = q.get("concise_scale", .85 if concise else default)
    return 0.0 if default is None else checked_scale(v)


def request_effort(query, swarm):
    """Keep the production default while allowing Vibe's explicit setting."""
    return query.get("reasoning_effort") or ("low" if swarm else "high")


def check_backend(profile, ready):
    """Fail before advertising a scale or transport unavailable in the loaded binary."""
    fast = profile in FAST_PROFILES
    if not fast and profile not in STAGED_PROFILES:
        raise RuntimeError("Unknown adapter profile")
    if (ready.get("fast_arena"), ready.get("lanes"), ready.get("positions")) != (
            (1, 4, 1048576) if fast else (0, 10, 250880)):
        raise RuntimeError("Nano server geometry mismatch")
    if (ready.get("concise_sha256") != ADAPTER_SHA
            or ready.get("int8_rows") != int("turbo" in profile)
            or ready.get("tail_permille") != (100 if profile.endswith("-max") else 0)):
        raise RuntimeError("Nano engine and advertised profile differ")


def models(profile, lanes, independent, room, concise=None, weights=None):
    model = {"id": "mistral-5-nano", "object": "model", "context_length": room,
             "lanes": lanes, "independent": independent, "profile": profile}
    if profile in FAST_PROFILES:
        if (lanes, independent, room) != (4, True, 1048576):
            raise RuntimeError("Fast server geometry mismatch")
        model["context_limits"] = FAST_LIMITS.copy()
    if profile in STAGED_PROFILES and (lanes, independent, room) != (10, True, 250880):
        raise RuntimeError("Staged swarm geometry mismatch")
    if weights:
        model["weights"] = weights
    if concise is not None:
        model["concise"] = {"alias": profile+"-concise", "default_scale": checked_scale(concise),
                            "scale": .85, "think_only": True, "fingerprint": ADAPTER_SHA[:16]}
    return {"object": "list", "data": [model]}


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
        self.fast = a.profile in FAST_PROFILES
        self.active = {}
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
                    self.wire = a.independent and json.loads(line.split(" ",1)[1]).get("wire_prefix",False)
                    self.tail_ok = bool(self.archive) and json.loads(line.split(" ",1)[1]).get("tail_ok",False)
                    ready = json.loads(line.split(" ", 1)[1])
                    self.room = ready["positions"]
                    if a.profile in FAST_PROFILES + STAGED_PROFILES or a.concise_scale is not None:
                        check_backend(a.profile, ready)
                    if self.fast:
                        if ready["lanes"] != a.lanes or not ready.get("fast_arena"):
                            raise SystemExit("fast profile needs its four-lane engine")
                        models(a.profile, a.lanes, a.independent, self.room)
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
                        self.active.pop(d["id"], None)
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
            self.active.clear()

    def run(self, ids, max_new, concise_scale=0):
        scale = checked_scale(concise_scale)
        w = (threading.Event(), {})
        with self.lock:
            if not self.alive:
                raise RuntimeError("the engine has stopped")
            n = next(self.count)
            if getattr(self,"fast",False):
                max_new = fast_admit(self.active, len(ids), max_new)
                self.active[n] = len(ids) + max_new
            self.wait[n] = w
        try:  # not under `lock`: the reader needs that one, and the engine may be waiting for the reader
            with self.pipe:
                if self.send_tail:
                    ids=ids[249984:]
                request={"id": n, "ids": ids, "max_new": max_new}
                if scale:
                    request["concise_scale"] = scale
                # Compare the complete token prefix under the pipe lock. A
                # different system message or edited document sends full IDs.
                if self.wire:
                    count=len(self.wire_tokens)
                    if count and len(ids)>count and ids[:count]==self.wire_tokens:
                        request.update(base=self.wire_id,ids=ids[count:])
                    elif len(ids)>8192:
                        # A partial write may have displaced the old peer base.
                        # Publish a new prefix only after flushing a full request.
                        self.wire_id,self.wire_tokens=0,[]
                self.p.stdin.write(json.dumps(request,separators=(",",":")) + "\n")
                self.p.stdin.flush()
                if self.wire and "base" not in request and len(ids)>8192:
                    self.wire_id=n
                    self.wire_tokens=ids[:(len(ids)-1)//1024*1024]
                w[1]["sent_ns"] = time.monotonic_ns()
        except (OSError, ValueError):
            with self.lock:
                self.wait.pop(n, None)
                self.active.pop(n, None)
            raise RuntimeError("the engine has stopped")
        w[0].wait()
        if "error" in w[1]:
            # This thread is independent from the stdout drain. Do not clear
            # a successful replacement submitted after a failing full request.
            with self.pipe:
                if n==self.wire_id or ("invalid prefix reference" in w[1]["error"] and
                                       self.wire_id==request.get("base")):
                    self.wire_id,self.wire_tokens=0,[]
            raise RuntimeError(w[1]["error"])
        if self.tail_ok and w[1].get("cached_tokens",0)>=249984:
            self.send_tail=True
        return w[1]


def check_weights(request, loaded):
    if request.get("nano_weights", "original") != loaded:
        raise ValueError("the requested weights differ from the loaded model")


def weights_label(model):
    # Both the configured stable paths and the engine input can be symlinks.
    path = pathlib.Path(model).resolve()
    if path == pathlib.Path(HERETIC).resolve():
        return "heretic"
    original = pathlib.Path(MODEL) / "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf"
    return "original" if path == original.resolve() else "custom"


def serve(a):
    a.tok = tok = Tekken(a.tokenizer)
    if os.path.isdir(a.model):
        (model,) = pathlib.Path(a.model).glob("*.gguf")
        a.model = str(model)
    weights = weights_label(a.model)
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
        @functools.lru_cache(maxsize=4 if engine.fast else 10)
        def document(text):
            return array.array("I", original(text))
        @functools.lru_cache(maxsize=8 if engine.fast else 32 if engine.room > 8192 else 128)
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
        tok.encode = lambda text: list(cached(text)) if len(text) <= (16 << 20 if engine.fast else 1048576 if engine.room > 8192 else 32768) else original(text)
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
                # The older eight-chat service advertises the same model and context.
                # Let clients verify the running profile before sending any text.
                return self.send(200, models(a.profile, a.lanes, a.independent, engine.room, a.concise_scale, weights))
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
                profile = self.headers.get("X-Nano-Profile")
                if profile and profile != a.profile:
                    raise ValueError(f"the requested Nano profile {profile!r} differs from the running server {a.profile!r}")
                scale = request_scale(q, a.profile, a.concise_scale)
                check_weights(q, weights)
                v15 = is_v15_request(q, native=bool(profile))
                choice = q.get("tool_choice")
                if v15 and choice not in (None, "auto"):
                    raise ValueError("Nano-Vibe supports tool_choice='auto' only")
                parallel = True
                effort = request_effort(q, a.swarm)
                if v15:
                    parallel = q.get("parallel_tool_calls", True)
                    if type(parallel) is not bool:
                        raise ValueError("parallel_tool_calls must be a boolean")
                    tools = normalize_tools(q.get("tools"))
                    ids = encode_v15(tok, q["messages"], tools=tools, effort=effort,
                                     response_format=q.get("response_format"))
                else:
                    tools = []
                    ids = encode(tok, q["messages"], effort)
                if engine.archive is not None and (len(ids)<=249984 or array.array("i",ids[:249984])!=engine.archive):
                    raise ValueError("this ten-lane server requires the matching 249984-token archive")
                room = engine.room - len(ids)
                if room < 1:
                    raise ValueError(f"the prompt has {len(ids)} tokens, a chat holds {engine.room}")
                want = q.get("max_completion_tokens") or q.get("max_tokens") or (16384 if v15 else 4096)
                r = engine.run(ids, max(1, min(int(want), room)), scale)
                out = r["ids"]
                if v15:
                    msg, finish = message_v15(tok, out, r["id"],
                                              [tool["function"]["name"] for tool in tools], parallel)
                else:
                    msg = message(tok, out)
                    finish = "stop" if out[-1] == tok.eos else "length"
            except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
                self.close_connection = True
                return self.send(400, {"error": {"message": f"{type(e).__name__}: {e}"}})
            except RuntimeError as e:
                return self.send(503, {"error": {"message": str(e)}})
            base = {"id": f"nano-{r['id']}", "model": "mistral-5-nano", "created": 0}
            if a.concise_scale is not None:
                base["concise_scale"] = scale
            usage = {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out),
                     "prompt_tokens_details": {"cached_tokens": r.get("cached_tokens", 0)}}
            if a.metrics:
                # Generated IDs are exact. Tool-aware visible prose is
                # re-encoded because native call markers are not visible text.
                metrics = {
                    "id": r["id"], "prompt": len(ids), "cached": r.get("cached_tokens", 0),
                    "generated": len(out),
                    "visible": len(tok.encode(msg.get("content") or "")) if v15 else len(answer_parts(tok, out)[1]),
                    "finish": finish,
                    **({"tool_calls": len(msg.get("tool_calls") or [])} if v15 else {}),
                    **{k: r[k] for k in (
                        "prefill_ms", "decode_ms", "drafted", "accepted", "sent_ns", "done_ns",
                        "lane", "lanes", "chunk", "k_hist", "steps_by_rows") if k in r}
                }
                sys.stdout.write("NANO_METRICS " + json.dumps(metrics) + "\n")
                sys.stdout.flush()
            if q.get("stream"):  # the whole answer in one piece, for clients that only stream
                parts = stream_chunks(base, msg, finish, usage)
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
            detail = f"{a.profile} positions by chat count {FAST_LIMITS}" if engine.fast else f"{a.lanes} chat(s) at once, {engine.room} tokens each"
            print(f"ready: http://127.0.0.1:{a.port}/v1  ({detail})", flush=True)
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
    v.add_argument("--profile", choices=("q8", "turbo", *FAST_PROFILES, *STAGED_PROFILES), help="production launcher label for /v1/models")
    v.add_argument("--lanes", type=int, default=4, choices=(*range(1, 9), 10))
    v.add_argument("--independent", action="store_true", help="ten private GPU contexts on the packed build")
    v.add_argument("--archive", help="NVMe shared prefix for the ten-lane build")
    v.add_argument("--depth",type=int,choices=(0,1,2,3,7),default=1)
    v.add_argument("--prefix-cache",action="store_true",help="restore matching 249984-token RAM checkpoint")
    v.add_argument("--save-prefix",action="store_true",help="also publish first 249984-token checkpoint in owner-only RAM")
    v.add_argument("--wide-verify",action="store_true",help="probe two-pass confidence-ranked MTP verification")
    v.add_argument("--draft-map", help="sorted frequency shortlist for the MTP screen")
    v.add_argument("--share-prefix", action="store_true", help="copy only exact matching checkpoints across lanes")
    v.add_argument("--retain-two", action="store_true", help="hold two evicted prefix checkpoints in host RAM")
    v.add_argument("--metrics", action="store_true", help="log counts and timings without message text")
    v.add_argument("--swarm", action="store_true", help="eight or ten chats, low reasoning effort and exact message token cache")
    v.add_argument("--cache-mb", type=int, default=6144)
    v.add_argument("--concise-scale", type=float, help="resident rdsm adapter, scale 0..1 during thinking")
    v.add_argument("--engine", default=str(HERE / "vj_m5n_engine"))
    v.add_argument("--model", default=MODEL)
    v.add_argument("--tokenizer", default=TOKENIZER)
    sub.add_parser("chat")
    sub.add_parser("ask").add_argument("text")
    a = p.parse_args()
    if a.what == "serve":
        if a.concise_scale is not None and (not a.independent or a.profile not in FAST_PROFILES + STAGED_PROFILES
                                            or not 0 <= a.concise_scale <= 1 or 0 < a.concise_scale <= 2.0**-150):
            p.error("the concise adapter needs independent lanes and a scale in [0,1]")
        if not a.depth and not a.independent:
            p.error("raw swarm comparison requires the independent build")
        if a.lanes == 10 and not (a.swarm and (a.archive or a.independent)):
            p.error("ten lanes require an independent or archive swarm")
        if a.profile in FAST_PROFILES:
            if a.lanes!=4 or not (a.swarm and a.independent and a.retain_two and a.share_prefix and a.wide_verify):
                p.error("fast needs four independent lanes with prefix sharing and retention")
        elif a.profile in STAGED_PROFILES:
            if a.lanes!=10 or not (a.swarm and a.independent and a.retain_two and a.share_prefix and a.wide_verify):
                p.error("staged swarm needs independent lanes, prefix sharing and retention")
            a.lanes = 10
        elif a.swarm:
            a.lanes = 10 if a.archive or a.independent else 8
        elif a.lanes > 4:
            p.error("use the swarm launcher for eight lanes")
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
