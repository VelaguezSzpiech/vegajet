#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Delegate tasks to local Qwen4-35B-A3B (127.0.0.1:8090). No external provider or auto-start."""
import argparse
import concurrent.futures
import contextlib
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from effort import VALID_EFFORTS, canonicalize_messages, normalize_effort, translate_payload

import workload
_SERVER = {}

MODEL = "qwen4-35b-a3b"
ROOT = ("127.0.0.1", int(os.environ.get("QWEN4_PORT", "8090")))
LIMIT = 32 << 20
SYSTEM = workload.WORKER_PROMPT
BUDGET, BUDGET_MAX = 16384, 65536


def request(path, payload=None, headers=None, timeout=None):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if body and len(body) > LIMIT:
        raise ValueError("Request exceeds 32 MiB.")
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    t = timeout if timeout is not None else (1800 if body else 4)
    if body:
        return workload.post("qwen4", _SERVER, ROOT, path, payload, hdrs, LIMIT, t)
    with contextlib.closing(http.client.HTTPConnection(*ROOT, timeout=t)) as conn:
        conn.request("POST" if body else "GET", path, body, hdrs)
        resp = conn.getresponse()
        raw = resp.read(LIMIT + 1)
        if resp.status != 200:
            try:
                reason = json.loads(raw).get("error", {}).get("message", resp.reason)
            except (ValueError, AttributeError):
                reason = resp.reason
            raise RuntimeError(f"HTTP {resp.status}: {str(reason)[:400]}")
        return json.loads(raw)


def ready(wait=0):
    deadline = time.monotonic() + wait
    while True:
        try:
            health = request("/health", timeout=4)
            models = request("/v1/models", timeout=4)
            break
        except (OSError, RuntimeError, http.client.HTTPException) as exc:
            left = deadline - time.monotonic()
            if left <= 0:
                raise RuntimeError(
                    f"Qwen4 unavailable on {ROOT[0]}:{ROOT[1]}. Check gpuq status. "
                    "If idle, start vegajet-qwen4 --effort xhigh once and wait for ready."
                ) from exc
            time.sleep(min(left, 2))
    data = models.get("data") if isinstance(models, dict) else None
    m = data[0] if isinstance(data, list) and data else {}
    if health.get("model") != MODEL:
        raise RuntimeError(f"Unexpected model on {ROOT[0]}:{ROOT[1]}: {health.get('model')}")
    return {
        "id": MODEL,
        "context_length": m.get("context_length") or 262144,
        "active_cap": 16,
        "max_parked": 30,
        "health": health,
    }


def session_dir(name):
    key = hashlib.sha256(json.dumps([os.getcwd(), MODEL, name]).encode()).hexdigest()
    d = Path.home() / ".local" / "state" / "qwen4-delegate" / key
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    return d


@contextlib.contextmanager
def history(directory, lane):
    if directory is None:
        yield []
        return
    path = directory / f"{lane}.json"
    with path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This session lane is already in use") from None
        turns = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        orig = len(turns)
        yield turns
        if len(turns) == orig:
            return
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as f:
            tmp = Path(f.name)
            try:
                json.dump(turns, f, ensure_ascii=False)
                f.flush()
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)


def worker(task, directory, context, args):
    lane = task["lane"]
    eff = normalize_effort(args.effort, default="max")
    try:
        with history(directory, lane) as turns:
            user = {"role": "user", "content": context + task["prompt"]}
            messages = canonicalize_messages([{"role": "system", "content": args.system}, *turns, user])
            payload = translate_payload(
                "qwen4",
                {"model": MODEL, "messages": messages, "max_tokens": args.max_tokens, "temperature": 0},
                effort=eff,
            )
            result = request("/v1/chat/completions", payload, headers={"X-Swarm-Effort": eff})
            choice = result["choices"][0]
            msg = choice["message"]
            text = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            finish = choice.get("finish_reason")
            reply = {
                "lane": lane,
                "text": text,
                "reasoning_chars": len(reasoning),
                "finish_reason": finish,
                "effort": eff,
                "swarm_metrics": result.get("swarm_metrics"),
                "usage": result.get("usage", {}),
                "timings": result.get("timings", {}),
            }
            if not text.strip():
                reply["error"] = "No visible answer. Allow more output."
            elif finish == "stop":
                turns.extend([user, {"role": "assistant", "content": text}])
            return reply
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, http.client.HTTPException) as exc:
        return {"lane": lane, "error": str(exc)[:500]}


def main(argv=None):
    p = argparse.ArgumentParser(prog="qwen4-delegate", description=__doc__, allow_abbrev=False)
    p.add_argument("prompt", nargs="?", help="single task (default: stdin)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="check Qwen4 health only")
    mode.add_argument("--batch", action="store_true", help='read {"tasks":[{"lane":1,"prompt":"..."}]} on stdin')
    p.add_argument("--context", metavar="FILE", help="prepend UTF-8 material to every task (- for stdin)")
    p.add_argument("--session", metavar="NAME", help="resume each lane in this directory")
    p.add_argument("--lane", type=int, default=1)
    p.add_argument("--effort", choices=VALID_EFFORTS, default=os.environ.get("SWARM_EFFORT", "max"))
    p.add_argument("--max-tokens", type=int, default=BUDGET)
    p.add_argument("--system", default=SYSTEM)
    p.add_argument("--json", action="store_true")
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args(argv)
    try:
        info = ready(a.wait)
        _SERVER.update(info)
        if a.status:
            print(json.dumps(info))
            return 0
        if a.prompt is None and not a.batch and sys.stdin.isatty():
            p.error("provide a prompt or pipe input on stdin")
        data = json.load(sys.stdin) if a.batch else {"tasks": [{"lane": a.lane, "prompt": a.prompt if a.prompt is not None else sys.stdin.read()}]}
        tasks = data["tasks"]
        context = ""
        if a.context is not None:
            context = sys.stdin.read() if a.context == "-" else Path(a.context).read_text(encoding="utf-8")
            if context.strip():
                context += "\n\n"
        directory = session_dir(a.session) if a.session else None
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(tasks), 16)) as pool:
            replies = [j.result() for j in [pool.submit(worker, t, directory, context, a) for t in tasks]]
        if a.batch or a.json:
            print(json.dumps({"model": MODEL, "effort": a.effort, "replies": replies}, ensure_ascii=False))
        else:
            r = replies[0]
            if r.get("text"):
                print(r["text"])
            if r.get("error"):
                print(r["error"], file=sys.stderr)
        return int(any("error" in r or r.get("finish_reason") != "stop" for r in replies))
    except (OSError, RuntimeError, ValueError, KeyError, http.client.HTTPException) as exc:
        print(f"qwen4-delegate: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
