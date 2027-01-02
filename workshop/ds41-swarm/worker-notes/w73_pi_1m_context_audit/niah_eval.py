#!/usr/bin/env python3
"""
niah_eval.py -- live Needle-In-A-Haystack (NIAH) recall harness for VegaJet / DeepSeek-V4.1-Flash-1214.

Supports the 32K, 128K, 512K and 1M context windows (default: 32768,131072,524288,1048576) against a
`vegajet serve` endpoint. Standard library only; CPU-side prompt construction is offline-safe and
`--dry-run` performs no network or GPU work.

Typical live run (loads the pack once under gpuq with --ctx 1048576 and runs all four sizes):

  python3 niah_eval.py --ctxs 32768,131072,524288,1048576 --depths 0.1,0.5,0.9 \
      --out-dir /srv/dev-bulk/vj-ds41-swarm/w73_pi_1m_context_audit/niah_results

Attach to an already running server:

  python3 niah_eval.py --base-url http://127.0.0.1:18080 --ctxs 1048576 --depths 0.5

Offline self-test (no server, prints tokenizer counts only):

  python3 niah_eval.py --dry-run --ctxs 32768,131072,524288,1048576 --depths 0.5

Notes for the 3x MI50 rig (see HANDOFF.md / rig policy):
  * The script launches `gpuq run --cards 0,1,2 ...` by default (use --no-gpuq to run vegajet directly).
  * It defaults VEGAJET_DS41_VERIFY=0 and VEGAJET_SPEC_CASCADE=0 so the measured path is the lossless
    Raw M=1 spine (104.99 tok/s). Override with --env KEY=VALUE if you want the promoted verify stack.
  * A --cooldown (default 4 s) separates long requests to protect card 48's VrMem1 clock-pin trip.
  * Prompts are capped so JSON body < --max-body-mib (server default request body limit is 8 MiB) and
    an HTTP 400 "context" response automatically shrinks the haystack by 1% and retries (a 400 is rejected
    before prefill, so the retry is cheap).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# --------------------------------------------------------------------------------------------- tokenizer
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class ByteBpe:
    """Minimal byte-level BPE matching the DeepSeek V3/V4 tokenizer.json model for plain ASCII prompts."""

    _PRE = re.compile(
        r"[0-9]{1,3}"
        r"|[!" + re.escape("#$%&'()*+,-./:;<=>?@[\\]^_`{|}~") + r"][A-Za-z]+"
        r"|[^\r\n0-9A-Za-z ]?[A-Za-z]+"
        r"| ?[^\s0-9A-Za-z]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )

    def __init__(self, path: Path):
        j = json.loads(path.read_text())
        self.vocab = j["model"]["vocab"]
        model_merges = j["model"].get("merges", [])
        self.ranks = {}
        for i, m in enumerate(model_merges):
            if isinstance(m, str):
                a, b = m.split(" ")
            else:
                a, b = m[0], m[1]
            self.ranks[(a, b)] = i
        # added tokens (BOS/EOS): kept by string for counting only; plain ASCII text never contains them.
        self.added = {t["content"]: int(t["id"]) for t in j.get("added_tokens", []) if "content" in t}
        self.byte_map = _bytes_to_unicode()
        self.bos = self.added.get("<｜begin▁of▁sentence｜>")
        self.cache = {}

    def _bpe(self, word: str):
        hit = self.cache.get(word)
        if hit is not None:
            return hit
        parts = tuple(word)
        while len(parts) > 1:
            best = None
            best_i = -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, best_i = r, i
            if best is None:
                break
            merged = []
            i = 0
            while i < len(parts):
                if i < len(parts) - 1 and self.ranks.get((parts[i], parts[i + 1])) == best:
                    merged.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = tuple(merged)
        self.cache[word] = parts
        return parts

    def encode(self, text: str, add_bos: bool = True):
        ids = [self.bos] if add_bos and self.bos is not None else []
        for piece in self._PRE.findall(text):
            chars = "".join(self.byte_map[b] for b in piece.encode("utf-8"))
            for tok in self._bpe(chars):
                ids.append(self.vocab.get(tok, -1))
        return ids

    def count(self, text: str, add_bos: bool = True) -> int:
        return len(self.encode(text, add_bos=add_bos))


class HeuristicCounter:
    """Fallback when tokenizer.json is absent: ~3.9 chars/token for English + 1 BOS."""

    def count(self, text: str, add_bos: bool = True) -> int:
        return (1 if add_bos else 0) + max(1, int(round(len(text) / 3.9)))


def load_counter(path: Path | None):
    if path is not None and path.is_file():
        try:
            return ByteBpe(path)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[niah] WARNING: tokenizer.json load failed ({exc}); using heuristic counter", file=sys.stderr)
    return HeuristicCounter()


# --------------------------------------------------------------------------------------------- prompts
FILLER_UNIT = (
    "The harbor town woke slowly under a pale gray sky, its narrow streets carrying the smell of salt and fresh bread. "
    "Fishermen stacked their nets along the stone quay while shopkeepers swept last night's rain toward the gutters. "
    "A few children chased a stray dog past the old clock tower, laughing as the bell struck seven over the roofs. "
    "In the market square a woman arranged baskets of apples and pears beside jars of dark honey and folded linen. "
    "Each morning the same small rituals returned, steady and familiar, and the town felt sure that nothing unusual "
    "would visit it before evening came again.\n"
)

NEEDLE_TEMPLATE = (
    "The special magic number for the city of {city} is {key}. Remember this number carefully, because it will be "
    "needed later.\n"
)

QUESTION_TEMPLATE = (
    "\nQuestion: What is the special magic number for the city of {city}? Answer with the number only.\nAnswer:"
)

CITIES = [
    "Alderwick", "Briarford", "Cindermouth", "Dunmarrow", "Eastmere", "Fallowhill", "Glimmerbay", "Harrowgate",
    "Ironhollow", "Junipervale", "Kestrelreach", "Larkenmoor", "Mistford", "Northwatch", "Oakenshore", "Pinecrest",
]


def parse_size(text: str) -> int:
    t = text.strip().upper().replace("_", "")
    mult = 1
    if t.endswith("K"):
        mult, t = 1024, t[:-1]
    elif t.endswith("M"):
        mult, t = 1024 * 1024, t[:-1]
    return int(float(t) * mult)


def build_prompt(unit: str, unit_tokens: int, needle: str, needle_tokens: int, question: str, question_tokens: int,
                 target_prompt_tokens: int, depth: float):
    """Assemble unit*ins + needle + unit*(nrep-ins) + question such that token estimate <= target."""
    bos = 1
    room = target_prompt_tokens - bos - needle_tokens - question_tokens
    nrep = max(1, room // max(1, unit_tokens))
    ins = int(round(depth * nrep))
    ins = max(0, min(nrep, ins))
    prompt = unit * ins + needle + unit * (nrep - ins) + question
    est = bos + nrep * unit_tokens + needle_tokens + question_tokens
    return prompt, est, nrep, ins


def post_completion(base_url: str, prompt: str, max_tokens: int, timeout: float | None, model: str = "ds41"):
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/completions", data=payload,
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
        return {"ok": True, "status": 200, "json": json.loads(raw.decode("utf-8")), "wall_s": time.monotonic() - t0}
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:
            pass
        return {"ok": False, "status": e.code, "body": body, "wall_s": time.monotonic() - t0}


# --------------------------------------------------------------------------------------------- server
def wait_health(port: int, host: str, proc, deadline_s: float, srv_log: Path | None):
    url = f"http://{host}:{port}/health"
    t0 = time.monotonic()
    while time.monotonic() - t0 < deadline_s:
        if proc is not None and proc.poll() is not None:
            tail = ""
            if srv_log and srv_log.exists():
                tail = "\n".join(srv_log.read_text(errors="replace").splitlines()[-12:])
            raise RuntimeError(f"server exited early rc={proc.returncode}\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2.0)
    return False


def launch_server(args, ctx: int, out_dir: Path):
    port = args.port
    srv_log_path = out_dir / f"_server_ctx{ctx}.log"
    srv_log = open(srv_log_path, "w")
    env = dict(os.environ)
    env.setdefault("HOME", "$HOME")
    env["VJ_ALLOW_GPU"] = "1"
    env["VEGAJET_VRAM_ARENA_GIB"] = str(args.arena_gib)
    env.setdefault("VEGAJET_DS41_VERIFY", "0")       # certifies the lossless Raw M=1 spine
    env.setdefault("VEGAJET_SPEC_CASCADE", "0")
    for kv in args.env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            env[k] = v
    vegajet = args.vegajet
    serve_cmd = [
        vegajet, "serve", args.pack,
        "--tp", str(args.tp),
        "--ctx", str(ctx),
        "--hsaco-dir", args.hsaco_dir,
        "--host", args.host,
        "--port", str(port),
    ]
    if args.serve_raw:
        serve_cmd.append("--raw")
    serve_cmd += args.serve_arg
    if args.no_gpuq:
        cmd = serve_cmd
    else:
        cmd = [
            "gpuq", "run", "--cards", args.cards, "--wait", "30",
            "--max-sec", str(args.server_max_sec), "--purpose", f"niah-{ctx}",
            "--",
        ] + serve_cmd
    print(f"[niah] launching (ctx={ctx}, port={port}): {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=srv_log, stderr=subprocess.STDOUT,
                            preexec_fn=os.setsid if hasattr(os, "setsid") else None)
    return proc, srv_log, srv_log_path, port


def stop_server(proc, srv_log):
    if proc is None:
        return
    try:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGINT) if hasattr(os, "killpg") else proc.send_signal(signal.SIGINT)
            except Exception:
                proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL) if hasattr(os, "killpg") else proc.kill()
                except Exception:
                    proc.kill()
                proc.wait(timeout=10)
    finally:
        try:
            srv_log.close()
        except Exception:
            pass


# --------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="VegaJet DS4.1 Needle-In-A-Haystack recall harness")
    ap.add_argument("--pack", default="$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d")
    ap.add_argument("--vegajet", default="/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vegajet")
    ap.add_argument("--hsaco-dir", default="/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco")
    ap.add_argument("--tokenizer-json", default="")
    ap.add_argument("--ctxs", default="32768,131072,524288,1048576",
                    help="comma list of context sizes (e.g. 32K,128K,512K,1M or 32768,131072,524288,1048576)")
    ap.add_argument("--depths", default="0.1,0.5,0.9", help="needle depth fractions inside the haystack (0..1)")
    ap.add_argument("--trials", type=int, default=1, help="independent needle/key trials per (ctx, depth)")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--target-frac", type=float, default=0.995,
                    help="fraction of (ctx - max_tokens - 16) used as the prompt token target (default 0.995)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--filler-file", default="", help="optional text file used as the repeated haystack unit")
    ap.add_argument("--base-url", default="", help="attach to an existing server instead of launching one")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--cards", default="0,1,2")
    ap.add_argument("--tp", type=int, default=3)
    ap.add_argument("--arena-gib", type=float, default=30.5)
    ap.add_argument("--no-gpuq", action="store_true", help="invoke vegajet serve directly (no gpuq wrapper)")
    ap.add_argument("--raw", dest="serve_raw", action="store_true",
                    help="pass --raw to serve (do not auto-apply the promoted lossless stack)")
    ap.add_argument("--serve-arg", action="append", default=[], help="extra argument passed verbatim to serve")
    ap.add_argument("--env", action="append", default=[], help="extra KEY=VALUE environment for serve")
    ap.add_argument("--ready-timeout", type=float, default=900.0, help="seconds to wait for /health")
    ap.add_argument("--server-max-sec", type=int, default=86400, help="gpuq --max-sec budget for the server lease")
    ap.add_argument("--request-timeout", type=float, default=0.0,
                    help="per-request timeout seconds (0 = wait without limit; 1M prefill can take hours)")
    ap.add_argument("--cooldown", type=float, default=4.0, help="seconds between requests (rig thermal policy)")
    ap.add_argument("--max-body-mib", type=float, default=7.5,
                    help="reduce haystack if the JSON request would exceed this size (server default limit 8 MiB)")
    ap.add_argument("--out-dir", default="/srv/dev-bulk/vj-ds41-swarm/w73_pi_1m_context_audit/niah_results")
    ap.add_argument("--dry-run", action="store_true", help="build prompts and report token counts only; no server")
    ap.add_argument("--model", default="ds41")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    tok_path = Path(args.tokenizer_json) if args.tokenizer_json else Path(args.pack) / "tokenizer.json"
    counter = load_counter(tok_path if tok_path.is_file() else None)
    exact_tok = isinstance(counter, ByteBpe)
    print(f"[niah] tokenizer: {'tokenizer.json byte-BPE' if exact_tok else 'heuristic ~3.9 chars/token'}"
          + (f" ({tok_path})" if exact_tok else ""), flush=True)

    unit = Path(args.filler_file).read_text() if args.filler_file else FILLER_UNIT
    if not unit.endswith("\n"):
        unit += "\n"
    unit_tokens = max(1, counter.count(unit, add_bos=False))

    ctxs = [parse_size(x) for x in args.ctxs.split(",") if x.strip()]
    depths = [float(x) for x in args.depths.split(",") if x.strip()]
    rng = random.Random(args.seed)

    # (ctx, depth, trial) trial specs are built lazily so a huge 1M prompt string is not kept in memory.
    def spec_for(ctx: int, depth: float, trial: int):
        r = random.Random((args.seed, ctx, int(round(depth * 1000)), trial).__hash__() & 0xFFFFFFFF)
        city = r.choice(CITIES)
        key = f"{r.randint(100000, 999999)}"
        needle = NEEDLE_TEMPLATE.format(city=city, key=key)
        question = QUESTION_TEMPLATE.format(city=city)
        return city, key, needle, question

    prompt_target_max = 0
    for ctx in ctxs:
        limit = ctx - args.max_tokens - 16
        if limit < 512:
            raise SystemExit(f"context {ctx} too small for max_tokens {args.max_tokens}")
        prompt_target_max = max(prompt_target_max, int(limit * args.target_frac))

    if args.dry_run:
        for ctx in ctxs:
            limit = int((ctx - args.max_tokens - 16) * args.target_frac)
            for depth in depths:
                city, key, needle, question = spec_for(ctx, depth, 0)
                nt = counter.count(needle, add_bos=False)
                qt = counter.count(question, add_bos=False)
                prompt, est, nrep, ins = build_prompt(unit, unit_tokens, needle, nt, question, qt, limit, depth)
                body = len(json.dumps({"prompt": prompt, "max_tokens": args.max_tokens}).encode())
                print(f"[dry-run] ctx={ctx:>7} depth={depth:.2f} target={limit:>7} est_prompt_tokens={est:>7} "
                      f"reps={nrep} needle_rep={ins} chars={len(prompt)} body={body/1048576:.2f}MiB key={key}")
                if body > args.max_body_mib * 1048576:
                    print(f"[dry-run] WARNING: body exceeds --max-body-mib ({args.max_body_mib} MiB)")
        return 0

    results = []
    proc = srv_log = srv_log_path = None
    port = args.port
    base_url = args.base_url
    attached = bool(base_url)
    launched_ctx = None
    try:
        if not attached:
            launched_ctx = max(ctxs)
            proc, srv_log, srv_log_path, port = launch_server(args, launched_ctx, out_dir)
            base_url = f"http://{args.host}:{port}"
            if not wait_health(port, args.host, proc, args.ready_timeout, srv_log_path):
                raise RuntimeError(f"server did not become healthy within {args.ready_timeout:.0f}s "
                                   f"(log: {srv_log_path})")
            print(f"[niah] server ready at {base_url} (ctx={launched_ctx})", flush=True)
        else:
            healthy = False
            try:
                with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=5) as r:
                    healthy = r.status == 200
            except Exception:
                healthy = False
            if not healthy:
                print(f"[niah] WARNING: {base_url}/health did not answer; continuing anyway", file=sys.stderr)

        for ctx in ctxs:
            limit = int((ctx - args.max_tokens - 16) * args.target_frac)
            if attached and launched_ctx is None and limit > ctx:
                limit = max(512, ctx - args.max_tokens - 16)
            for depth in depths:
                for trial in range(args.trials):
                    city, key, needle, question = spec_for(ctx, depth, trial)
                    nt = counter.count(needle, add_bos=False)
                    qt = counter.count(question, add_bos=False)
                    prompt, est, nrep, ins = build_prompt(unit, unit_tokens, needle, nt, question, qt, limit, depth)
                    # keep the JSON request under the server's body limit
                    shrunk = 0
                    while True:
                        body_len = len(json.dumps({"prompt": prompt, "max_tokens": args.max_tokens}).encode())
                        if body_len <= args.max_body_mib * 1048576 or nrep <= 16:
                            break
                        scale = max(0.5, (args.max_body_mib * 1048576) / max(1, body_len) * 0.98)
                        nrep2 = max(16, int(nrep * scale))
                        ins = max(0, min(nrep2, int(round(depth * nrep2))))
                        prompt = unit * ins + needle + unit * (nrep2 - ins) + question
                        nrep, est, shrunk = nrep2, 1 + nrep2 * unit_tokens + nt + qt, shrunk + 1

                    # POST; retry with a 1% smaller haystack if the server rejects the tokenized size as too long
                    for attempt in range(4):
                        r = post_completion(base_url, prompt, args.max_tokens,
                                            None if args.request_timeout <= 0 else args.request_timeout, args.model)
                        if r["ok"]:
                            break
                        body = r.get("body", "")
                        if r["status"] == 400 and ("context" in body.lower() or "too long" in body.lower()):
                            nrep = max(16, int(nrep * 0.99))
                            ins = max(0, min(nrep, int(round(depth * nrep))))
                            prompt = unit * ins + needle + unit * (nrep - ins) + question
                            est = 1 + nrep * unit_tokens + nt + qt
                            continue
                        break
                    if not r["ok"]:
                        rec = {"ctx": ctx, "depth": depth, "trial": trial, "city": city, "key": key,
                               "ok": False, "error": f"HTTP {r['status']}: {r.get('body', '')[:400]}",
                               "wall_s": round(r["wall_s"], 3)}
                        results.append(rec)
                        print(f"[niah] FAIL ctx={ctx} depth={depth:.2f} trial={trial}: {rec['error']}", flush=True)
                        if args.cooldown > 0:
                            time.sleep(args.cooldown)
                        continue

                    j = r["json"]
                    text = ""
                    try:
                        text = j["choices"][0]["text"]
                    except Exception:
                        pass
                    usage = j.get("usage", {}) if isinstance(j, dict) else {}
                    actual_pt = int(usage.get("prompt_tokens", 0) or 0)
                    actual_ct = int(usage.get("completion_tokens", 0) or 0)
                    nums = re.findall(r"\d{6,}", text)
                    recall = key in text
                    hit_first = bool(nums) and nums[0] == key
                    rec = {
                        "ctx": ctx, "depth": depth, "trial": trial, "city": city, "key": key,
                        "ok": recall, "first_number_match": hit_first,
                        "response": text[:200], "numbers": nums[:4],
                        "prompt_tokens_est": est, "prompt_tokens": actual_pt, "completion_tokens": actual_ct,
                        "wall_s": round(r["wall_s"], 3), "body_mib": round(len(json.dumps({"prompt": prompt}).encode()) / 1048576, 2),
                    }
                    if actual_pt and abs(actual_pt - limit) / max(1, limit) > 0.05:
                        print(f"[niah] note ctx={ctx}: actual prompt_tokens {actual_pt} differs from target {limit} "
                              f"by >5% (est {est})", file=sys.stderr)
                    results.append(rec)
                    print(f"[niah] {'PASS' if recall else 'MISS'} ctx={ctx} depth={depth:.2f} trial={trial} "
                          f"prompt_tokens={actual_pt or '?'} est={est} reply={text[:60]!r} wall={r['wall_s']:.1f}s",
                          flush=True)
                    if args.dry_run is False:
                        (out_dir / "results.json").write_text(json.dumps({
                            "pack": args.pack, "vegajet": args.vegajet, "ctx_max": launched_ctx,
                            "results": results,
                        }, indent=2))
                    if args.cooldown > 0:
                        time.sleep(args.cooldown)
    finally:
        stop_server(proc, srv_log)

    # summary
    total = len(results)
    passed = sum(1 for r in results if r.get("ok"))
    print(f"\n[niah] SUMMARY: {passed}/{total} recall" + (f" (results: {out_dir/'results.json'})" if not args.dry_run else ""))
    by_ctx: dict[int, list[dict]] = {}
    for r in results:
        by_ctx.setdefault(int(r["ctx"]), []).append(r)
    for ctx in sorted(by_ctx):
        rows = by_ctx[ctx]
        okn = sum(1 for r in rows if r.get("ok"))
        pt = [r.get("prompt_tokens", 0) for r in rows if r.get("prompt_tokens")]
        pts = f" prompt_tokens={max(pt)}" if pt else ""
        print(f"  ctx={ctx:>8}: {okn}/{len(rows)} recall{pts}")
    return 0 if passed == total and total > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
