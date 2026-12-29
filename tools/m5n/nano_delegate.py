#!/usr/bin/env python3
"""Delegate text to one or up to ten local Nano workers. No external provider or auto-start."""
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

MODEL = "mistral-5-nano"
ROOT = ("127.0.0.1", 8137)
LIMIT = 16 << 20
SYSTEM = "You are a prose assistant. Give the requested answer directly."
BUDGET, BUDGET_MAX = 16384, 65536  # generated tokens including reasoning, the server clamps to free context
FINISH = "Stop reasoning. Using what you worked out above, write the final answer now."
FINISH_BUDGET = 4096


def request(path, payload=None):
    """Fixed loopback socket. Never forward a prompt through a proxy or redirect."""
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    if body and len(body) > LIMIT:
        raise ValueError("Request exceeds 16 MiB. Shorten the material or start a fresh session.")
    with contextlib.closing(http.client.HTTPConnection(*ROOT, timeout=1800 if body else 4)) as conn:
        conn.request("POST" if body else "GET", path, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read(LIMIT + 1)
        if response.status != 200:
            try:
                reason = json.loads(raw)["error"]["message"]
            except (KeyError, TypeError, ValueError):
                reason = response.reason
            raise RuntimeError(f"HTTP {response.status}: {str(reason)[:400]}")
        if len(raw) > LIMIT:
            raise ValueError("Unexpected response size")
        return json.loads(raw)


def ready(wait=0):
    deadline = time.monotonic() + wait
    while True:
        try:
            server = request("/v1/models")
            break
        except (OSError, http.client.HTTPException) as exc:
            left = deadline - time.monotonic()
            if left <= 0:
                raise RuntimeError("Nano unavailable on 127.0.0.1:8137. Check gpuq status. "
                                   "If idle, start nano-swarm once and wait for ready.") from exc
            time.sleep(min(left, 2))
    data = server.get("data") if isinstance(server, dict) else None
    m = data[0] if isinstance(data, list) and len(data) == 1 else None
    if not (isinstance(m, dict) and m.get("id") == MODEL and m.get("context_length") == 250880
            and m.get("lanes") == 10 and m.get("independent") is True
            and m.get("profile") in ("q8", "turbo")):
        raise RuntimeError("Port 8137 does not advertise an optimized ten-slot Nano profile. "
                           "Check the server terminal and gpuq status before starting another job.")
    return {k: m[k] for k in ("id", "profile", "lanes", "context_length")}


def tasks_from(data):
    if not isinstance(data, dict) or set(data) != {"tasks"}:
        raise ValueError('Expected {"tasks":[{"lane":1,"prompt":"..."}]}')
    tasks = data["tasks"]
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= 10:
        raise ValueError("Provide 1 to 10 tasks")
    lanes = set()
    for task in tasks:
        if not isinstance(task, dict) or set(task) != {"lane", "prompt"}:
            raise ValueError("Each task needs just lane and prompt")
        lane = task["lane"]
        if type(lane) is not int or not 1 <= lane <= 10 or lane in lanes:
            raise ValueError("Each lane must be a distinct integer from 1 to 10")
        if not isinstance(task["prompt"], str) or not task["prompt"].strip():
            raise ValueError(f"Lane {lane} needs a nonempty prompt")
        lanes.add(lane)
    return tasks


def session_dir(name, profile):
    # Harnesses sharing HOME, cwd, profile and name intentionally share the same lanes.
    if not name or not name.strip():
        raise ValueError("Use a nonempty session name")
    key = hashlib.sha256(json.dumps([os.getcwd(), profile, name]).encode()).hexdigest()
    directory = Path.home() / ".local" / "state" / "nano-delegate" / key
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory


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
        if not isinstance(turns, list) or len(turns) % 2 or not all(
                isinstance(t, dict) and set(t) == {"role", "content"}
                and t["role"] == ("user", "assistant")[i % 2] and isinstance(t["content"], str)
                for i, t in enumerate(turns)):
            raise ValueError("Invalid history. Use a fresh session name.")
        original_size = len(turns)
        yield turns
        if len(turns) == original_size:
            return
        # A retry after a failed or capped request must see the previous good state.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as f:
            tmp = Path(f.name)
            try:
                json.dump(turns, f, ensure_ascii=False)
                f.flush()
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)


def worker(task, directory, context, max_tokens, profile):
    lane = task["lane"]
    try:
        with history(directory, lane) as turns:
            user = {"role": "user", "content": context + task["prompt"]}
            messages = [{"role": "system", "content": SYSTEM}, *turns, user]

            def ask(messages, budget):
                result = request("/v1/chat/completions", {
                    "model": MODEL, "nano_profile": profile, "reasoning_effort": "low",
                    "max_completion_tokens": budget, "messages": messages})
                choice = result["choices"][0]
                text, finish = choice["message"]["content"], choice["finish_reason"]
                if result["model"] != MODEL or not isinstance(text, str) or finish not in ("length", "stop"):
                    raise ValueError("Unexpected Nano response")
                return choice["message"], {"lane": lane, "text": text, "finish_reason": finish,
                                           "usage": result["usage"], "timings": result["timings"]}

            message, reply = ask(messages, max_tokens)
            if reply["finish_reason"] == "length" and not reply["text"].strip() and message.get("token_ids"):
                # The limit fell inside the reasoning. The server closes the thought when its
                # token IDs come back, so the work is kept and only the answer is still missing.
                first = reply["usage"]
                try:
                    _, second = ask([*messages, {"role": "assistant", "content": "", "token_ids": message["token_ids"]},
                                     {"role": "user", "content": FINISH}], min(max_tokens, FINISH_BUDGET))
                    if second["text"].strip():
                        reply = {**second, "thinking_capped": True, "first_usage": first}
                except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, http.client.HTTPException) as exc:
                    reply["retry_error"] = str(exc)[:500]
            text, finish = reply["text"], reply["finish_reason"]
            if not text.strip():
                reply["error"] = "No visible answer. Shorten the input or allow more output."
            elif finish == "stop":
                turns.extend([user, {"role": "assistant", "content": text}])
        return reply
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, http.client.HTTPException) as exc:
        return {"lane": lane, "error": str(exc)[:500]}


def main(argv=None):
    p = argparse.ArgumentParser(prog="nano-delegate", description=__doc__, allow_abbrev=False)
    p.add_argument("prompt", nargs="?", help="single task (default: plain text on stdin)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="check the model, profile and slot count only")
    mode.add_argument("--batch", action="store_true", help='read {"tasks":[{"lane":1,"prompt":"..."}]} on stdin')
    p.add_argument("--context", metavar="FILE", help="prepend this UTF-8 material to every task (- for stdin)")
    p.add_argument("--session", metavar="NAME", help="resume each lane in this directory and profile (default: stateless)")
    p.add_argument("--lane", type=int, help="lane for a single task (default: 1)")
    p.add_argument("--turbo", action="store_true", help="require the nano-swarm-turbo server instead of Q8")
    p.add_argument("--json", action="store_true", help="include lane, finish reason, token counts and timings (automatic for batches)")
    p.add_argument("--wait", type=int, default=0, metavar="SEC", help="wait for a loading server (0 to 1800)")
    p.add_argument("--max-tokens", type=int, default=BUDGET,
                   help=f"generation budget, including reasoning (default {BUDGET}, at most {BUDGET_MAX})")
    a = p.parse_args(argv)
    if a.status and (a.batch or a.prompt is not None or a.context or a.session or a.lane is not None):
        p.error("--status takes no tasks")
    if a.batch and (a.prompt is not None or a.lane is not None):
        p.error("provide all batch tasks through stdin")
    if a.context == "-" and a.prompt is None:
        p.error("when --context reads stdin, give one prompt as an argument")
    if not 0 <= a.wait <= 1800 or not 1 <= a.max_tokens <= BUDGET_MAX:
        p.error(f"expected --wait 0..1800 and --max-tokens 1..{BUDGET_MAX}")
    try:
        if not a.status:
            if a.prompt is None and sys.stdin.isatty():
                p.error("provide a prompt or pipe input on stdin")
            data = json.load(sys.stdin) if a.batch else {"tasks": [{
                "lane": a.lane if a.lane is not None else 1,
                "prompt": a.prompt if a.prompt is not None else sys.stdin.read()}]}
            tasks = tasks_from(data)
        info = ready(a.wait)
        if a.status:
            print(json.dumps(info))
            return int(a.turbo and info["profile"] != "turbo")
        expected = "turbo" if a.turbo else "q8"
        if info["profile"] != expected:
            raise RuntimeError(f"Server is {info['profile']}, requested {expected}. "
                               "Use --turbo only for an intentional Turbo request.")
        context = ""
        if a.context is not None:
            context = sys.stdin.read() if a.context == "-" else Path(a.context).read_text(encoding="utf-8")
            if not context.strip():
                raise ValueError("Empty context. Check the source material.")
            context += "\n\n"
        directory = session_dir(a.session, expected) if a.session is not None else None
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            jobs = [pool.submit(worker, task, directory, context, a.max_tokens, expected) for task in tasks]
            replies = [job.result() for job in jobs]
        if a.batch or a.json:
            print(json.dumps({"profile": expected, "replies": replies}, ensure_ascii=False))
        else:
            reply = replies[0]
            if reply.get("text"):
                print(reply["text"])
            if reply.get("finish_reason") == "length":
                print("Nano reached its output limit. The answer is incomplete.", file=sys.stderr)
            if "error" in reply:
                print(reply["error"], file=sys.stderr)
        return int(any("error" in r or r["finish_reason"] != "stop" for r in replies))
    except (OSError, RuntimeError, ValueError, http.client.HTTPException) as exc:
        print(f"nano-delegate: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
