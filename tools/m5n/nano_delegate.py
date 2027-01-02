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
import re
from pathlib import Path
import sys
import tempfile
import time

_shared = Path(__file__).resolve().parents[1] / "swarm"
if not (_shared / "workload.py").is_file():
    _shared = Path(__file__).resolve().parent
sys.path.insert(0,str(_shared))
import workload
_SERVER = {}

MODEL = "mistral-5-nano"
ROOT = ("127.0.0.1", 8137)
LIMIT = 16 << 20
SYSTEM = workload.WORKER_PROMPT
BUDGET, BUDGET_MAX = 16384, 65536  # generated tokens including reasoning, the server clamps to free context
FINISH = "Stop reasoning. Using what you worked out above, write the final answer now."
FINISH_BUDGET = 4096


def request(path, payload=None):
    """Fixed loopback socket. Never forward a prompt through a proxy or redirect."""
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    if body and len(body) > LIMIT:
        raise ValueError("Request exceeds 16 MiB. Shorten the material or start a fresh session.")
    if body:
        return workload.post("nano", _SERVER, ROOT, path, payload, {"Content-Type":"application/json"}, LIMIT, 1800)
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


FAST = ("fast", "fast-turbo", "fast-turbo-max")
STAGED = ("swarm-stage", "swarm-stage-turbo", "swarm-turbo-max")
ALIASES = {"swarm-concise": "swarm-stage", "swarm-turbo-concise": "swarm-stage-turbo"}
PROFILES = FAST + STAGED + tuple(p + "-concise" for p in FAST + STAGED) + tuple(ALIASES)


def select(profile, turbo=False):
    if not profile:
        return "turbo" if turbo else "q8"
    return ALIASES.get(profile, profile.removesuffix("-concise"))


def r5d_fields(expected, info, profile=None, heretic=False, concise=None):
    actual = info.get("nano_r5d")
    if expected is None:
        if actual not in (None, "off"):
            raise ValueError("R5d is active: supply --r5d-arm from your compiler report, or choose the base server")
        return {"nano_r5d": "off"} if actual == "off" else {}
    if not isinstance(expected, str) or (expected != "off" and not re.fullmatch(r"(?:0\.85|1\.0):(?:subspace|nearest):[a-f0-9]{64}", expected)):
        raise ValueError("Invalid --r5d-arm: use off or the compiler's nano_r5d string")
    if expected != actual:
        raise ValueError("Server has no matching verified Nano R5d identity")
    if expected != "off" and (heretic or concise is not None or (profile or "").endswith("-concise")):
        raise ValueError("R5d is distinct from Concise and alternative weights; do not combine them")
    return {"nano_r5d": expected}


def options(profile, scale, heretic, info):
    if not profile:
        if scale is not None or heretic:
            raise ValueError("Select an explicit Fast or staged profile for custom weights or Concise")
        return {}
    if scale is None and profile.endswith("-concise"):
        scale = .85
    if scale is not None:
        if not 0 <= scale <= 1 or 0 < scale <= 2.0**-150:
            raise ValueError("The Concise scale must be representable between 0 and 1")
        adapter = info.get("concise")
        if not (isinstance(adapter, dict) and adapter.get("think_only") is True
                and adapter.get("fingerprint") == "96f2893034c59200"):
            raise ValueError("The running server has no matching Concise adapter")
    weights = "heretic" if heretic else "original"
    if info.get("weights", "original") != weights:
        raise ValueError(f"Server has {info.get('weights', 'original')} weights. Select the matching server and --heretic only intentionally.")
    fields = {"nano_weights": weights} if "weights" in info else {}
    if scale is not None:
        fields["concise_scale"] = scale
    return fields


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
    if not (isinstance(m, dict) and m.get("id") == MODEL and m.get("independent") is True
            and type(m.get("lanes")) is int):
        raise RuntimeError("Expected an independent Nano server on port 8137")
    extra = {k: m[k] for k in ("weights", "concise", "max_concurrent_requests", "nano_r5d") if k in m}
    if m.get("profile") in FAST:
        limits = m.get("context_limits")
        # Three chats use the half-million partition, not the two-chat limit.
        if not (m["lanes"] == 4 and isinstance(limits, dict)
                and all(type(limits.get(str(n))) is int for n in range(1, 5))
                and limits["1"] == limits["2"] == 1048576 and limits["3"] == 524288
                and 262144 <= limits["4"] <= 524288):
            raise RuntimeError("Invalid four-lane Nano fast context_limits")
        return {k: m[k] for k in ("id", "profile", "lanes", "context_limits")} | extra
    ctx = m.get("context_length")
    # The R5d qualification launcher can intentionally cap a verified packed
    # service at 250000. Preserve the stricter golden/legacy profile contract.
    long_context = ctx == 250880 or ("nano_r5d" in m and type(ctx) is int and 250000 <= ctx <= 250880)
    if not (m.get("profile") in ("q8", "turbo", *STAGED) and m["lanes"] == 10 and long_context):
        raise RuntimeError("Expected an optimized ten-slot Nano profile")
    return {k: m[k] for k in ("id", "profile", "lanes", "context_length")} | extra


def tasks_from(data, capacity=10):
    if not isinstance(data, dict) or set(data) != {"tasks"}:
        raise ValueError('Expected {"tasks":[{"lane":1,"prompt":"..."}]}')
    tasks = data["tasks"]
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= capacity:
        raise ValueError(f"Provide 1 to {capacity} tasks" + ("; use nano-swarm for 5–10" if capacity == 4 else ""))
    lanes = set()
    for task in tasks:
        if not isinstance(task, dict) or set(task) != {"lane", "prompt"}:
            raise ValueError("Each task needs just lane and prompt")
        lane = task["lane"]
        if type(lane) is not int or not 1 <= lane <= capacity or lane in lanes:
            raise ValueError(f"Each lane must be a distinct integer from 1 to {capacity}")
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


def normalize_effort(effort):
    v = (effort or "max").strip().lower()
    if v in ("max", "xhigh"):
        return "max"
    if v in ("high", "medium", "low"):
        return v
    if v in ("off", "none", "no_think", "minimal"):
        return "none"
    raise ValueError(f"Unsupported effort {effort!r}; choose max, high, medium, low, or off")


def worker(task, directory, context, max_tokens, profile, fields=None, effort="max", system=SYSTEM):
    lane = task["lane"]
    wire_effort = normalize_effort(effort)
    try:
        with history(directory, lane) as turns:
            user = {"role": "user", "content": context + task["prompt"]}
            messages = [{"role": "system", "content": system}, *turns, user]

            def ask(messages, budget):
                result = request("/v1/chat/completions", {
                    "model": MODEL, "nano_profile": profile, "reasoning_effort": wire_effort,
                    "max_completion_tokens": budget, "messages": messages, **(fields or {})})
                if fields and "nano_r5d" in fields and result.get("nano_r5d") != fields["nano_r5d"]:
                    raise ValueError("Response did not attest the requested Nano R5d identity")
                choice = result["choices"][0]
                text, finish = choice["message"]["content"], choice["finish_reason"]
                if result["model"] != MODEL or not isinstance(text, str) or finish not in ("length", "stop"):
                    raise ValueError("Unexpected Nano response")
                return choice["message"], {"lane": lane, "text": text, "finish_reason": finish,
                                           "swarm_metrics": result.get("swarm_metrics"), "usage": result["usage"], "timings": result["timings"]}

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
    profiles = p.add_mutually_exclusive_group()
    profiles.add_argument("--profile", choices=PROFILES, help="pin the matching Fast or staged swarm profile")
    p.add_argument("--heretic", action="store_true", help="require the separate opt-in Heretic model")
    p.add_argument("--r5d-arm", help="pin a compiled R5d arm: off or the nano_r5d string from its compiler JSON")
    p.add_argument("--concise-scale", type=float, help="per-request thought adapter scale from 0 to 1")
    profiles.add_argument("--turbo", action="store_true", help="require the nano-swarm-turbo server instead of Q8")
    p.add_argument("--json", action="store_true", help="include lane, finish reason, token counts and timings (automatic for batches)")
    p.add_argument("--wait", type=int, default=0, metavar="SEC", help="wait for a loading server (0 to 1800)")
    p.add_argument("--system", default=SYSTEM, help="override the default worker instructions")
    p.add_argument("--effort", choices=("max", "high", "medium", "low", "off"), default=os.environ.get("SWARM_EFFORT", "max"),
                   help="reasoning effort per request (default max; live-changeable without restart)")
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
    expected = select(a.profile, a.turbo)
    try:
        if not a.status:
            if a.prompt is None and sys.stdin.isatty():
                p.error("provide a prompt or pipe input on stdin")
            data = json.load(sys.stdin) if a.batch else {"tasks": [{
                "lane": a.lane if a.lane is not None else 1,
                "prompt": a.prompt if a.prompt is not None else sys.stdin.read()}]}
            tasks = tasks_from(data, 4 if expected in FAST else 10)
        info = ready(a.wait)
        _SERVER.update(info)
        if a.status:
            print(json.dumps(info))
            if (a.turbo or a.profile) and info["profile"] != expected:
                return 1
            if a.r5d_arm is not None or a.profile or a.heretic or a.concise_scale is not None:
                try:
                    r5d_fields(a.r5d_arm, info, a.profile, a.heretic, a.concise_scale)
                    options(a.profile, a.concise_scale, a.heretic, info)
                except ValueError:
                    return 1
            return 0
        if info["profile"] != expected:
            raise RuntimeError(f"Server is {info['profile']}, requested {expected}. "
                               "Use the matching --profile or --turbo only intentionally.")
        pin = r5d_fields(a.r5d_arm, info, a.profile, a.heretic, a.concise_scale)
        fields = options(a.profile, a.concise_scale, a.heretic, info) | pin
        if a.r5d_arm is not None and len(tasks) > info.get("max_concurrent_requests", info["lanes"]):
            raise ValueError("R5d trial exceeds the active admission limit; queued work is not simultaneous")
        context = ""
        if a.context is not None:
            context = sys.stdin.read() if a.context == "-" else Path(a.context).read_text(encoding="utf-8")
            if not context.strip():
                raise ValueError("Empty context. Check the source material.")
            context += "\n\n"
        identity = expected + ("-heretic" if a.heretic else "")
        if pin.get("nano_r5d", "off") != "off":
            identity += ":r5d:" + pin["nano_r5d"]
        directory = session_dir(a.session, identity) if a.session is not None else None
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            jobs = [pool.submit(worker, task, directory, context, a.max_tokens, expected, fields, a.effort, a.system) for task in tasks]
            replies = [job.result() for job in jobs]
        if a.batch or a.json:
            result = {"profile": expected, "replies": replies}
            if fields:
                result.update(fields)
            if expected in FAST:
                # Advertised ceiling, not a reservation: the server tokenizes and admits.
                result["context_length"] = info["context_limits"][str(len(tasks))]
            print(json.dumps(result, ensure_ascii=False))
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
