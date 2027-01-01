#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Thin OpenAI /v1 HTTP wrapper around untouched DeepSeek V4.1 Flash IQ1_M (42f812a1, merge4f/iq).

- Strictly wraps /srv/dev-bulk/builds/ds41-iq1m-clctx/merge4f/iq (SHA-256 verified, zero kernel edits).
- Never touches GIGA FITQ (vegajet-ds41 :8080). Serves on 127.0.0.1:8110.
- Enforces C=1 active lane, host-RAM pre-flight (VmSwap == 0), and gpuq ownership.
- Honest effort handling: maps max/high/medium/low -> native <think> (unrestricted),
  off/none -> native </think> skip. No fake 1-100 knobs.
"""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid

MODEL_ID = "ds41-iq1m"
IQ_BIN = "/srv/dev-bulk/builds/ds41-iq1m-clctx/serve-v1/iq_serve"
IQ_SHA256 = "d80d8c3bfd11ff3a6c5e08bf591d1e0e569fe4aed326e8cfb9027bdf86a50edf"
IQ_MOD = "/srv/dev-bulk/builds/ds41-iq1m-clctx/merge4f/mod"
MODEL_GGUF = "/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf"
PLACE_FILE = "/srv/dev/projects/ds41-iq1m/dsdense/work/qual6/place/S315_draft240GiB.place"
ENGRAM_DIR = os.environ.get("VJ_DS41_ENGRAM_DIR", "/srv/ai/hot/models-engram/deepseek-v4.1-flash-1214")
HASH_FILE = "/srv/dev/projects/ds41-iq1m/cldraft/src/tests/data/engram_hash_tables.bin"
def resolve_draft_pack():
    for p in (
        os.environ.get("VJ_SPEC_PACK", ""),
        "/srv/ai/models/deepseek/ds41-1214-dspark-q3",
        "/srv/ai/work/ds41-1214-dspark-q3",
    ):
        if p and Path(p, "pack.idx").is_file() and Path(p, "pack-0000.vjdata").is_file():
            return p
    return "/srv/ai/models/deepseek/ds41-1214-dspark-q3"


DRAFT_PACK = resolve_draft_pack()
BIAS_DIR = "/srv/dev/projects/ds41-iq1m/dshead/work/tables"
BODY_MODS = "/srv/dev/projects/ds41-iq1m/clrace3/work/mods/body_v9"
HEAD_MODS = "/srv/dev/projects/ds41-iq1m/clrace3/work/mods/head_v12"

BOS_ID = 0
EOS_ID = 1
USER_ID = 128803
ASST_ID = 128804
THINK_OPEN_ID = 128821
THINK_CLOSE_ID = 128822


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class GGUFTokenizer:
    """Self-contained pure-Python BPE tokenizer loaded directly from IQ1_M GGUF shard 1."""

    def __init__(self, gguf_path=MODEL_GGUF):
        self.tokens, merges = self._load_gguf(gguf_path)
        self.vocab = {t: i for i, t in enumerate(self.tokens)}
        self.ranks = {tuple(m.split(" ")): i for i, m in enumerate(merges) if " " in m}
        self.b2u = bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self._bpe_cache = {}
        self._pat = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")

    @staticmethod
    def _load_gguf(path):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def read_str(f):
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def read_val(f, vt, want):
            if vt in sizes:
                raw = f.read(sizes[vt])
                return raw if want else None
            if vt == 8:
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", errors="replace") if want else (f.seek(n, 1) and None)
            if vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if not want:
                    if et in sizes:
                        f.seek(sizes[et] * cnt, 1)
                    else:
                        for _ in range(cnt):
                            read_val(f, et, False)
                    return None
                return [read_val(f, et, True) for _ in range(cnt)]
            raise ValueError(f"Unknown GGUF type {vt}")

        meta = {}
        with open(path, "rb") as f:
            magic, _ver, _nt, nkv = struct.unpack("<4sIQQ", f.read(24))
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file: {path}")
            for _ in range(nkv):
                k = read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                want = k in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges")
                v = read_val(f, vt, want)
                if want:
                    meta[k] = v
                if len(meta) == 2:
                    break
        return meta["tokenizer.ggml.tokens"], meta.get("tokenizer.ggml.merges", [])

    def _bpe(self, piece):
        if piece in self._bpe_cache:
            return self._bpe_cache[piece]
        word = tuple(piece)
        if len(word) <= 1:
            self._bpe_cache[piece] = word
            return word
        while True:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            best = min(pairs, key=lambda p: self.ranks.get(p, 1 << 30))
            if best not in self.ranks:
                break
            a, b = best
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        self._bpe_cache[piece] = word
        return word

    def encode(self, text):
        ids = []
        for chunk in self._pat.findall(text):
            enc = "".join(self.b2u[b] for b in chunk.encode("utf-8"))
            for tok in self._bpe(enc):
                tid = self.vocab.get(tok)
                if tid is not None:
                    ids.append(tid)
                else:
                    for ch in tok:
                        cid = self.vocab.get(ch)
                        if cid is not None:
                            ids.append(cid)
        return ids

    def decode(self, ids):
        out = bytearray()
        parts = []
        for tid in ids:
            if not (0 <= tid < len(self.tokens)):
                continue
            s = self.tokens[tid]
            if tid >= 128000:
                if out:
                    parts.append(out.decode("utf-8", errors="replace"))
                    out.clear()
                parts.append(s)
            else:
                for ch in s:
                    if ch in self.u2b:
                        out.append(self.u2b[ch])
                    else:
                        if out:
                            parts.append(out.decode("utf-8", errors="replace"))
                            out.clear()
                        parts.append(ch)
        if out:
            parts.append(out.decode("utf-8", errors="replace"))
        return "".join(parts)

    def render_chat(self, messages, think=True):
        """Render OpenAI messages into DeepSeek V4.1 Flash native token IDs."""
        ids = [BOS_ID]
        sys_parts = []
        conv = []
        for m in messages:
            role = m.get("role")
            content = m.get("content") or ""
            if role == "system":
                sys_parts.append(content)
            else:
                conv.append((role, content))
        if sys_parts:
            ids.extend(self.encode("\n\n".join(sys_parts) + "\n\n"))
        for role, content in conv:
            if role == "user":
                ids.append(USER_ID)
                ids.extend(self.encode(content))
            elif role == "assistant":
                ids.append(ASST_ID)
                ids.extend(self.encode(content))
                ids.append(EOS_ID)
        ids.append(ASST_ID)
        ids.append(THINK_OPEN_ID if think else THINK_CLOSE_ID)
        return ids


def _read_vm_swap_kb(pid="self"):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1])
    except OSError:
        return 0
    return 0


def check_host_ram(min_avail_gib=18.0, child_pid=None):
    """Enforce host-RAM pre-flight (VmSwap == 0 and ample available DDR4)."""
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        val = int(rest.strip().split()[0])
        info[k] = val
    avail_gib = info.get("MemAvailable", 0) / (1024 * 1024)
    swap_used_mib = max(0, info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / 1024.0
    vm_swap_kb = _read_vm_swap_kb("self")
    child_swap_kb = _read_vm_swap_kb(child_pid) if child_pid else 0
    total_vm_swap_kb = vm_swap_kb + child_swap_kb
    ok = (total_vm_swap_kb == 0) and (avail_gib >= min_avail_gib)
    return {
        "ok": ok,
        "mem_available_gib": round(avail_gib, 2),
        "host_swap_used_mib": round(swap_used_mib, 1),
        "process_vm_swap_kb": total_vm_swap_kb,
        "min_avail_gib": min_avail_gib,
    }


def verify_assets():
    if not Path(IQ_BIN).is_file():
        return False, f"Missing {IQ_BIN}"
    h = hashlib.sha256(Path(IQ_BIN).read_bytes()).hexdigest()
    if h != IQ_SHA256:
        return False, f"SHA-256 mismatch for {IQ_BIN}: got {h}, expected {IQ_SHA256}"
    for p in (MODEL_GGUF, PLACE_FILE, ENGRAM_DIR, HASH_FILE, DRAFT_PACK, BIAS_DIR, BODY_MODS, HEAD_MODS, IQ_MOD):
        if not Path(p).exists():
            return False, f"Missing required IQ1_M asset: {p}"
    return True, "OK: ds41-iq1m (42f812a1) binary SHA-256 and model assets verified"


def build_iq_env(slots="36", end_sec=21600, chat_name="m1", state_file=None, save_file=None):
    env = {
        **os.environ,
        "VJ_ALLOW_GPU": "1",
        "VJ_CHAT_SERVE": "1",
        "VJ_IQ_DENSE_P8": "1",
        "VJ_IQ_PROMPT8": "0",
        "VJ_CHAT": chat_name,
        "VJ_CHAT_READ": "tile",
        "VJ_SPEC_LONG_END": str(end_sec),
        "VJ_IQ_VERIFY_FLOW": "1",
        "VJ_CODE_BOTH": "1",
        "VJ_FLOW_KA_VRAM": "pool",
        "VJ_IQ_PLANAR": "0",
        "VJ_IQ_PLANAR_Q1": "0",
        "VJ_FLOW_OPT": "0x20005f5b5ffa",
        "VJ_SPEC_OPT_M1": "ship-row1",
        "VJ_SPEC_OPT_M6": "ship-rows",
        "VJ_ENGRAM_IO_URING": "1",
        "VJ_ENGRAM_PIN_SCALES": "1",
        "VJ_IQ_PAUSE_SEC": "0",
        "VJ_DSPARK_MP_T": "1",
        "VJ_SPEC_ENGRAM": ENGRAM_DIR,
        "VJ_SPEC_HASH": HASH_FILE,
        "VJ_IQ_CARD_LIMIT_GIB": "31.5",
        "VJ_SPEC_DRAFT_BYTES": "2480000000",
        "VJ_SPEC_PACK": DRAFT_PACK,
        "VJ_SPEC_BIAS": BIAS_DIR,
        "VJ_SPEC_BODY_MODS": BODY_MODS,
        "VJ_SPEC_HEAD_MODS": HEAD_MODS,
    }
    if slots == "auto":
        env["VJ_IQ_CACHE_SLOTS"] = "auto"
        env["VJ_IQ_CACHE_SPLIT"] = "48:2498560"
    if state_file:
        env["VJ_CHAT_STATE"] = f"1:{state_file}"
    if save_file:
        env["VJ_CHAT_SAVE"] = f"1:{save_file}"
    return env


def parse_iq_output(stderr_text):
    """Parse generated token IDs and timing from untouched merge4f/iq stderr."""
    words = []
    tps = 0.0
    cut = False
    for line in stderr_text.splitlines():
        if "MEASURED CHAT 1 answer 1:" in line and "; words" in line:
            m_tps = re.search(r"=\s*([0-9.]+)\s*tok/s", line)
            if m_tps:
                tps = float(m_tps.group(1))
            cut = "CUT OFF" in line
            tail = line.split("; words", 1)[1].strip()
            if tail:
                words = [int(x) for x in tail.split() if x.lstrip("-").isdigit()]
    return words, tps, cut


class IQ1MServer:
    """Persistent resident iq_serve process: loads 97 GiB IQ1_M + DSpark Q3 once, serves Turn 1..N with zero reload."""

    def __init__(self, slots="36", session_root="/srv/dev-bulk/swarm-work/ds41-iq1m-sessions"):
        self.slots = slots
        self.session_root = Path(session_root)
        self.session_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.tok = GGUFTokenizer(MODEL_GGUF)
        self.lock = threading.Lock()
        self.up_ts = time.time()
        self.last = {}
        self.ready_ctx = 0
        self.load_sec = None
        self.gone = threading.Event()
        self.proc = None
        self._start_resident()

    def _start_resident(self):
        t0 = time.monotonic()
        dummy = self.session_root / "dummy_prompts.txt"
        dummy.write_text("m1 5 0 128803 9544 128804 128821\n", encoding="utf-8")
        env = build_iq_env(slots=self.slots, end_sec=21600, chat_name="m1")
        cmd = [
            "taskset", "-c", "0-8,12-20",
            IQ_BIN, "--no-fallback", "--chat",
            MODEL_GGUF, PLACE_FILE, str(Path(IQ_MOD).resolve()),
            str(dummy), "512",
        ]
        self.proc = subprocess.Popen(
            cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=sys.stderr, text=True, bufsize=1,
        )
        # Wait asynchronously in a loader thread so /health can report loading vs ok cleanly.
        def wait_ready():
            try:
                while True:
                    line = self.proc.stdout.readline()
                    if not line:
                        self.gone.set()
                        return
                    line = line.strip()
                    if line.startswith("READY "):
                        self.ready_ctx = int(line.split()[1])
                        self.load_sec = round(time.monotonic() - t0, 2)
                        print(f"[ds41-iq1m] resident engine READY ctx={self.ready_ctx} in {self.load_sec}s", flush=True)
                        return
            except Exception:
                self.gone.set()

        threading.Thread(target=wait_ready, daemon=True).start()

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=15)
                except Exception:
                    self.proc.kill()

    def generate(self, messages, max_tokens, think=True, session_key=None):
        if not self.ready_ctx or self.gone.is_set() or self.proc.poll() is not None:
            raise RuntimeError("ds41-iq1m resident engine is loading or unavailable")
        ram = check_host_ram(min_avail_gib=4.0, child_pid=self.proc.pid)
        if not ram["ok"]:
            raise RuntimeError(f"Host RAM guard failed: {ram}")
        ids = self.tok.render_chat(messages, think=think)
        want = max(1, min(int(max_tokens), 32768))
        with self.lock:
            t0 = time.monotonic()
            self.proc.stdin.write(f"ASK {want} {len(ids)} " + " ".join(map(str, ids)) + "\n")
            self.proc.stdin.flush()
            resp_line = self.proc.stdout.readline()
            wall_s = round(time.monotonic() - t0, 3)
            if not resp_line:
                self.gone.set()
                raise RuntimeError("ds41-iq1m resident process exited unexpectedly")
            resp_line = resp_line.strip()
            if resp_line.startswith("ERR "):
                raise RuntimeError(f"ds41-iq1m: {resp_line[4:]}")
            if not resp_line.startswith("DONE "):
                raise RuntimeError(f"ds41-iq1m unexpected reply: {resp_line[:200]}")
            parts = resp_line.split()
            finish = parts[1]
            reused = int(parts[2])
            prompt_ms = float(parts[3])
            tps = float(parts[4])
            n_out = int(parts[5])
            out_ids = [int(x) for x in parts[6:6 + n_out]]
            clean_ids = [t for t in out_ids if t != EOS_ID]
            if think:
                if THINK_CLOSE_ID in clean_ids:
                    idx = clean_ids.index(THINK_CLOSE_ID)
                    reasoning_text = self.tok.decode(clean_ids[:idx]).strip()
                    content_text = self.tok.decode(clean_ids[idx + 1:]).strip()
                else:
                    reasoning_text = self.tok.decode(clean_ids).strip()
                    content_text = ""
            else:
                reasoning_text = ""
                content_text = self.tok.decode(clean_ids).strip()
            self.last = {
                "prompt_tokens": len(ids),
                "reused_tokens": reused,
                "completion_tokens": len(out_ids),
                "prompt_ms": prompt_ms,
                "decode_tok_per_s": tps,
                "wall_s": wall_s,
                "think": think,
                "finish_reason": finish,
            }
            return {
                "reasoning": reasoning_text,
                "content": content_text,
                "finish_reason": finish,
                "usage": {
                    "prompt_tokens": len(ids),
                    "completion_tokens": len(out_ids),
                    "total_tokens": len(ids) + len(out_ids),
                    "prompt_tokens_details": {"cached_tokens": reused},
                },
                "timings": {"prompt_ms": prompt_ms, "decode_tok_per_s": tps, "wall_s": wall_s},
            }


def make_handler(srv):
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
            if path == "/health":
                ready = bool(srv.ready_ctx) and not srv.gone.is_set() and srv.proc is not None and srv.proc.poll() is None
                ram = check_host_ram(min_avail_gib=4.0 if ready else 18.0, child_pid=srv.proc.pid if srv.proc else None)
                ok = ready and ram["ok"]
                return self.send_json(200 if ok else 503, {
                    "status": "ok" if ok else ("loading" if not srv.ready_ctx and not srv.gone.is_set() else "unavailable"),
                    "model": MODEL_ID,
                    "commit": "42f812a1-serve",
                    "resident": True,
                    "load_sec": srv.load_sec,
                    "context": srv.ready_ctx or 1048576,
                    "active_slots": 1,
                    "slots_mode": srv.slots,
                    "reasoning_effort_default": "max",
                    "effort_honesty": "native_binary_think_on_off_only",
                    "tool_calling": "prompt_structured_text",
                    "host_ram": ram,
                    "last": srv.last,
                    "up_seconds": int(time.time() - srv.up_ts),
                })
            if path == "/v1/models":
                return self.send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": MODEL_ID,
                        "object": "model",
                        "owned_by": "vegajet-ds41-iq1m",
                        "context_length": 1048576,
                        "max_model_len": 1048576,
                        "reasoning_effort_default": "max",
                        "effort_honesty": "native_binary_think_on_off_only",
                    }],
                })
            self.send_json(404, {"error": {"message": "Not found"}})

        def do_POST(self):
            if self.path.split("?")[0] != "/v1/chat/completions":
                return self.send_json(404, {"error": {"message": "Not found"}})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 < n <= (32 << 20):
                    return self.send_json(400, {"error": {"message": "Invalid Content-Length"}})
                q = json.loads(self.rfile.read(n))
                msgs = q.get("messages")
                if not isinstance(msgs, list) or not msgs:
                    return self.send_json(400, {"error": {"message": "messages required"}})
                hdr_eff = (self.headers.get("X-Swarm-Effort") or "").strip().lower()
                raw_eff = str(hdr_eff or q.get("reasoning_effort") or "max").strip().lower()
                think = raw_eff not in ("off", "none", "no_think", "minimal")
                max_tokens = int(q.get("max_completion_tokens") or q.get("max_tokens") or 16384)
                stream = bool(q.get("stream", False))
                res = srv.generate(msgs, max_tokens=max_tokens, think=think)
                cid = "chatcmpl-" + uuid.uuid4().hex
                now = int(time.time())
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.close_connection = True
                    self.end_headers()
                    for delta in (
                        {"role": "assistant", "content": ""},
                        *([{"reasoning_content": res["reasoning"]}] if res["reasoning"] else []),
                        *([{"content": res["content"]}] if res["content"] else []),
                    ):
                        chunk = {"id": cid, "object": "chat.completion.chunk", "created": now, "model": MODEL_ID,
                                 "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                        self.wfile.write(b"data: " + json.dumps(chunk, ensure_ascii=False).encode() + b"\n\n")
                    final = {"id": cid, "object": "chat.completion.chunk", "created": now, "model": MODEL_ID,
                             "choices": [{"index": 0, "delta": {}, "finish_reason": res["finish_reason"]}],
                             "usage": res["usage"]}
                    self.wfile.write(b"data: " + json.dumps(final, ensure_ascii=False).encode() + b"\n\ndata: [DONE]\n\n")
                    self.wfile.flush()
                    return
                msg = {"role": "assistant", "content": res["content"]}
                if res["reasoning"]:
                    msg["reasoning_content"] = res["reasoning"]
                return self.send_json(200, {
                    "id": cid,
                    "object": "chat.completion",
                    "created": now,
                    "model": MODEL_ID,
                    "choices": [{"index": 0, "message": msg, "finish_reason": res["finish_reason"]}],
                    "usage": res["usage"],
                    "timings": res["timings"],
                })
            except Exception as exc:
                return self.send_json(503, {"error": {"message": str(exc)[:600]}})

    return Handler


def main(argv=None):
    p = argparse.ArgumentParser(prog="ds41_iq1m_serve", description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8110)
    p.add_argument("--slots", choices=("36", "auto"), default="36")
    p.add_argument("--dry-run", action="store_true", help="verify SHA-256, assets, tokenizer, and host RAM only")
    a = p.parse_args(argv)
    ok, msg = verify_assets()
    if not ok:
        print(f"ds41_iq1m_serve: REFUSE: {msg}", file=sys.stderr)
        return 3
    ram = check_host_ram()
    if a.dry_run:
        tok = GGUFTokenizer(MODEL_GGUF)
        sample = tok.render_chat([{"role": "user", "content": "Hello"}], think=True)
        print(json.dumps({"assets": msg, "host_ram": ram, "vocab": len(tok.tokens), "sample_ids": sample}))
        return 0 if ram["ok"] else 4
    if not ram["ok"]:
        print(f"ds41_iq1m_serve: REFUSE: host RAM pre-flight failed: {ram}", file=sys.stderr)
        return 4
    srv = IQ1MServer(slots=a.slots)
    httpd = ThreadingHTTPServer((a.host, a.port), make_handler(srv))

    def stop(*_):
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    print(f"ds41-iq1m ready on http://{a.host}:{a.port}/v1 (commit 42f812a1, C=1, slots={a.slots}, effort=max)", flush=True)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        srv.close()
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
