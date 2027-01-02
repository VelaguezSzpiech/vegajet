#!/usr/bin/env python3
# Historical 150 W-era campaign; not current rig policy. See RIG-POLICY.md.
"""Isolated Strata config trial: bounded transient unit, guarded telemetry, correctness + perf probes, verdict.
bench_record run --kind config-test: --config TRIALJSON --out RUN_DIR (both already exist). Writes
RUN_DIR/{telemetry.jsonl,verdict.json,requests/*.json}. Refuses an existing trial unit/container, an active
production strata-coder.service, latches or a bad preflight; never clears a latch. Prefill/decode tps come
from the trial log, not token count / total time. No gain claims."""
import argparse, json, os, re, signal, socket, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path

UNIT = CONTAINER = "strata-trial-203a98"
PORT = 18081
SERVER = "$HOME/src/strata-0.2.12/.venv/bin/python"
CWD = "$HOME/src/strata-0.2.12"
RUN_ROOT = "$HOME/local-ai/run"
TRIPPED, NO_GPU_STOP, HEARTBEAT = (f"{RUN_ROOT}/{n}" for n in ("TRIPPED", "NO-GPU-STOP", "heartbeat"))
CAP_W, CUT_J, CUT_OTHER, FAN_MIN, HB_MAX_S = 150.0, 85.0, 75.0, 500, 5.0
C_BUSY, C_SCLK, C_MCLK, C_S = 90, 1000.0, 400.0, 5
READY_S, WORK_S = 90.0, 200.0
LONG_RECORDS = 1000  # baseline 6526 tokens / 200 records => 1000 records ≈ 32.6k tokens
LONG_CONTEXT_QUERY = (17, 503, 997)  # retrieval records: beginning / middle / end
RUNTIME_MAX_S, LONG_WORK_S, LONG_RUNTIME_MAX_S = 240, 360.0, 400
SOAK_WORK_S, SOAK_RUNTIME_MAX_S, SOAK_RECORDS, SOAK_MAX_TOKENS = 840.0, 880, 1000, 512
MAX_GAP_S = 3.0
BASE = f"http://127.0.0.1:{PORT}"
KEYS = ("edge", "junction", "hbm", "power", "sclk", "mclk", "busy", "vrgfx", "vrsoc", "vrmem", "rpm")
LOG_RE = re.compile(r"strata serve: prompt (?P<prompt>\d+) tokens = \d+ reused \+ \d+ read in \d+ ms "
                    r"\((?P<prefill>[\d.]+) tok/s\), (?P<generated>\d+) generated in \d+ ms \((?P<decode>[\d.]+) tok/s\)")
CORR_PROMPT = ('Return only a JSON object and nothing else. It must have exactly these five fields and no others: '
               '"add" = 1234 + 5678, "mul" = 12 * 34, "c1" = "strata", "c2" = 203, "c3" = 98.')
CORR_EXPECTED = {"add": 6912, "mul": 408, "c1": "strata", "c2": 203, "c3": 98}


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def safety_reason(sample, cap, hb_age, latch, pin):
    """(reason, pin): None reason = healthy; pin counts consecutive clock-collapse seconds, never waived."""
    if sample is None:
        return "telemetry read failed", 0
    edge, junction, hbm, power, sclk, mclk, busy, vrgfx, vrsoc, vrmem, rpm = sample
    if cap != CAP_W:
        return f"power cap {cap} W != {CAP_W}", 0
    if junction >= CUT_J:
        return f"junction {junction:.0f} C >= {CUT_J:.0f}", 0
    if max(edge, hbm, vrgfx, vrsoc, vrmem) >= CUT_OTHER:
        return f"temperature >= {CUT_OTHER:.0f} C", 0
    if rpm < FAN_MIN:
        return f"fan {rpm} RPM < {FAN_MIN}", 0
    if hb_age > HB_MAX_S:
        return f"guard heartbeat stale ({hb_age:.1f} s)", 0
    if latch:
        return "guard latch present", 0
    pin = pin + 1 if busy >= C_BUSY and sclk <= C_SCLK and mclk <= C_MCLK else 0
    if pin >= C_S:
        return "clock collapse (busy/clocks pinned)", pin
    return None, pin


def phase_pin(state, pin):
    """Clock-collapse seconds only accumulate during prefill; decode runs at low clocks by design,
    so a decode-phase low-clock sample must never advance the trip counter."""
    return 0 if not state.get("prefill_count", 0) else pin


def parse_correctness(text, expected):
    """Require exactly the requested JSON; reject surrounding prose or extra objects."""
    try:
        obj = json.loads(text.strip())
    except ValueError:
        return None
    return obj if obj == expected else None


def cleanup(unit=UNIT, container=CONTAINER):
    """Stop only owned names; return errors so failed cleanup cannot be a passing trial."""
    errors = []
    for args in (["systemctl", "--user", "stop", unit], ["sudo", "-n", "docker", "rm", "-f", container]):
        try:
            result = subprocess.run(args, capture_output=True, text=True, timeout=20)
            detail = (result.stderr or "") + (result.stdout or "")
            if result.returncode and not any(s in detail.lower() for s in ("not loaded", "not found", "no such container")):
                errors.append(detail.strip() or f"{args[0]} exit{result.returncode}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append(str(exc))
    return errors


def _guard():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import guard
    return guard


def sh_out(args, timeout=10):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "").strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, str(exc)


def read_cap(hwmon):
    try:
        return int(Path(hwmon, "power1_cap").read_text().strip()) / 1e6
    except (OSError, ValueError):
        return None


def hb_age():
    try:
        return time.time() - os.stat(HEARTBEAT).st_mtime
    except OSError:
        return float("inf")


def latch_present():
    return os.path.exists(TRIPPED) or os.path.exists(NO_GPU_STOP)

def emergency_stop(state):
    if not state.get("owned"):
        return
    for cmd in (["systemctl", "--user", "stop", "--no-block", UNIT],
                ["sudo", "-n", "docker", "rm", "-f", CONTAINER]):
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"emergency stop error: {exc}", flush=True)


def preflight_reason(cfg):
    if not os.path.isfile(SERVER):
        return f"server python missing: {SERVER}"
    if (cfg.get("env") or {}).get("STRATA_CONTAINER_NAME") != CONTAINER:
        return f"config env STRATA_CONTAINER_NAME must be exactly {CONTAINER}"
    code, out = sh_out(["systemctl", "--user", "show", "-p", "LoadState", "--value", UNIT])
    if out == "loaded":
        return f"unit {UNIT} already exists"
    if code != 0:
        return f"cannot query systemd user manager ({out})"
    if sh_out(["systemctl", "--user", "is-active", "strata-coder.service"])[1] == "active":
        return "production strata-coder.service is active"
    code, out = sh_out(["sudo", "-n", "docker", "ps", "-a", "--filter", f"name=^/{CONTAINER}$", "--format", "{{.Names}}"])
    if code != 0:
        return f"cannot verify container state ({out})"
    if out:
        return f"container {CONTAINER} already exists"
    if latch_present():
        return "guard latch present (TRIPPED/NO-GPU-STOP): refusing"
    hwmon, _ = _guard().find_mi50()
    if not hwmon:
        return "MI50 (0x66a1) hwmon not found"
    cap = read_cap(hwmon)
    if cap is None:
        return "power cap unreadable"
    if cap != CAP_W:
        return f"power cap {cap} W != {CAP_W} W"
    code, active = sh_out(["systemctl", "is-active", "mi50-guard", "coolercontrold"])
    if code or active.splitlines() != ["active", "active"]:
        return "guard or cooling service inactive"
    reason, _ = safety_reason(_guard().read_sample(hwmon, _guard().find_mi50()[1]), cap, hb_age(), latch_present(), 0)
    if reason:
        return reason
    try:
        socket.create_connection(("127.0.0.1", PORT), 1).close()
        return f"port {PORT} already in use"
    except OSError:
        return None


def telemetry_loop(state, hwmon, devdir, path):
    guard, pin = _guard(), 0

    def write_sample(assess=True):
        nonlocal pin
        sample, hb, cap = guard.read_sample(hwmon, devdir), hb_age(), read_cap(hwmon)
        pin = phase_pin(state, pin)
        reason, pin = safety_reason(sample, cap, hb, latch_present(), pin) if assess else (None, pin)
        if assess and time.monotonic() - state["t0"] >= state.get("work_s", WORK_S):
            reason = "independent work deadline"
        f.write(json.dumps({"ts": round(time.time(), 3), "phase": state["phase"], "reason": reason,
                            "cap_w": cap, "pin_s": pin, "hb_age_s": round(hb, 2),
                            "sample": dict(zip(KEYS, sample)) if sample else None}) + "\n")
        f.flush()
        return reason

    try:
        with open(path, "a", encoding="utf-8") as f:
            while not state["stop"].is_set():
                reason = write_sample()
                if reason:
                    state["fail"] = reason
                state["monitor_ready"].set()
                if reason:
                    emergency_stop(state)
                    return
                state["stop"].wait(1.0)
            # One final sample after stop so the last request's end is bracketed by telemetry
            # (required for the energy integration's "no extrapolate" endpoint coverage).
            write_sample(assess=False)
    except Exception as exc:
        state["fail"] = f"monitor failed: {exc}"
        state["monitor_ready"].set()
        emergency_stop(state)


def launch(cfg_path, runtime_max=RUNTIME_MAX_S):
    cmd = ["systemd-run", "--user", "--unit=" + UNIT, "--collect",
           f"--property=RuntimeMaxSec={runtime_max}", "--property=Restart=no",
           "--working-directory=" + CWD, SERVER, "-m", "serve.server",
           "--engine", "strata", "--config", cfg_path, "--port", str(PORT)]
    try:
        r = subprocess.run(cmd, env={**os.environ, "STRATA_CONTAINER_NAME": CONTAINER},
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"systemd-run failed: {exc}"
    return None if r.returncode == 0 else f"systemd-run failed: {(r.stderr or r.stdout).strip()}"


def post_get(url, payload=None, timeout=10.0):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def stream_chat(url, payload, deadline, on_first=None):
    """SSE stream: TTFT from the first content delta; usage from the final chunk when the server provides it."""
    payload = {**payload, "return_progress": True}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    out = {"text": "", "ttft": None, "usage": None, "finish": None, "deadline": False, "completed": False}
    out["prompt_progress"], out["engine_timings"] = [], None
    with urllib.request.urlopen(req, timeout=min(90.0, max(2.0, deadline - t0))) as r:
        for raw in r:
            if time.monotonic() > deadline:
                out["deadline"] = True
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                out["completed"] = out["finish"] in ("stop", "length")
                break
            try:
                obj = json.loads(body)
            except ValueError:
                continue
            if isinstance(obj.get("prompt_progress"), dict):
                out["prompt_progress"].append({"epoch_s": time.time(), "mono_s": time.monotonic(), **obj["prompt_progress"]})
            if isinstance(obj.get("timings"), dict):
                out["engine_timings"] = obj["timings"]
            choices = obj.get("choices") or []
            delta = (choices[0].get("delta") or {}) if choices else {}
            if obj.get("usage"):
                out["usage"] = obj["usage"]
            if choices and choices[0].get("finish_reason") is not None:
                out["finish"] = choices[0]["finish_reason"]
                out["completed"] = out["finish"] in ("stop", "length")
            chunk = delta.get("content") or ""
            if chunk and out["ttft"] is None:
                out["ttft"] = round(time.monotonic() - t0, 3)
                if on_first:
                    on_first()
            out["text"] += chunk
    out["wall"] = round(time.monotonic() - t0, 3)
    return out


def wait_ready(state, t0):
    state["phase"] = "waiting-ready"
    started = time.monotonic()
    while True:
        if state["fail"]:
            return state["fail"]
        if time.monotonic() - t0 > READY_S:
            return "API not ready within 90 s"
        _, out = sh_out(["systemctl", "--user", "is-active", UNIT], 5)
        if time.monotonic() - started > 5 and out not in ("active", "activating"):
            return "trial unit exited before the API was ready"
        try:
            if post_get(BASE + "/health", timeout=2.0).get("loaded"):
                return None
        except (OSError, ValueError, urllib.error.URLError, urllib.error.HTTPError):
            pass
        state["stop"].wait(1.0)


def status_check(cfg, verdict):
    st = post_get(BASE + "/v1/status", timeout=5.0)
    verdict["status"] = {"concurrency": st.get("concurrency"), "context": st.get("context")}
    parallel = int(cfg.get("parallel") or 1)
    serving = (st.get("concurrency") or {}).get("serving")
    if parallel >= 2 and (serving is None or serving < 2):
        return f"config parallel={parallel} but runtime concurrency fell back to {serving}"
    args = cfg.get("args") or []
    expected = next((args[i + 1] for i, a in enumerate(args[:-1]) if a == "--max-context"),
                    next((a.split("=", 1)[1] for a in args if a.startswith("--max-context=")), None))
    native = (st.get("context") or {}).get("native")
    if expected and native is not None and int(native) < int(expected):
        return f"runtime context {native} < configured --max-context {expected}"
    return None


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")


def gen_prompt(kind, records=200):
    """Two repeatable ~4K-token prompts: fixed numbered records; the real token count comes from response/log."""
    head = {"text": "You are a records assistant. The list below is a numbered catalogue of inventory records in a "
                    "fixed format. Continue it with the next records, numbered from 201 onward, keeping the exact "
                    "same format, and output only the records.",
            "code": "You are a code assistant. The file below builds a fixed, numbered list of records. Continue "
                    "the Python lines with the next records, numbered from 201 onward, keeping the exact same "
                    "format, and output only the lines."}[kind]
    if kind == "text":
        lines = [f"record {i}: item alpha-{i:03d}, quantity {i * 7 % 100}, price {3 + i * 0.5:.2f}, "
                 f"status {'shipped' if i % 2 else 'pending'}, warehouse {'west' if i % 3 else 'east'}."
                 for i in range(1, records + 1)]
    else:
        lines = [f"data.append(Record(id={i}, name='alpha-{i:03d}', value={i * 3}, "
                 f"kind='{'gen' if i % 2 else 'raw'}', note='row {i}'))" for i in range(1, records + 1)]
    return head + "\n" + "\n".join(lines) + "\n"


def long_context_prompt(records=LONG_RECORDS):
    """Deterministic ~32k-token retrieval gate: 1000 numbered records with a known key/value formula,
    then ask for exact JSON for three records (beginning/middle/end)."""
    head = ("You are given a numbered catalogue of records in a fixed format. Each record lists a key "
            "and a value computed by a fixed formula. Answer only with the requested JSON object.")
    lines = [f"record {i}: key={i * 17 + 1}; value={i * i}; item alpha-{i:03d}, quantity {i * 7 % 100}, "
             f"price {3 + i * 0.5:.2f}, status {'shipped' if i % 2 else 'pending'}, "
             f"warehouse {'west' if i % 3 else 'east'}." for i in range(1, records + 1)]
    ask = ('Return a JSON object with exactly three fields and no others: "r17", "r503", "r997". '
           'Each value must be an object with exactly two fields "key" and "value" copied from the '
           'corresponding record above.')
    return head + "\n" + "\n".join(lines) + "\n" + ask + "\n"


def long_context_expected(ids=LONG_CONTEXT_QUERY):
    return {f"r{i}": {"key": i * 17 + 1, "value": i * i} for i in ids}


def parse_long_context(text):
    """Exact retrieval of three records; limited functional coverage, not a general quality proof."""
    try:
        obj = json.loads((text or "").strip())
    except ValueError:
        return None
    return obj if obj == long_context_expected() else None


def soak_prompt(n, records=SOAK_RECORDS):
    """Exact old thermal-harness sequence: 1000 unique 'Record n-i' rows queried serially (max_tokens 512, temp 0)."""
    context = "\n".join(f"Record {n}-{i}: key={i * 17 + n}; value={i * i + n}; "
                        f"explain sorting and indexing this record." for i in range(records))
    return context + "\nExplain an indexing design for this dataset, with worked examples."


def log_tail(path, offset):
    """(new_offset, parsed timing lines appended since offset); None path/offset skips log metrics."""
    if path is None or offset is None:
        return None, []
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data, offset = f.read(), f.tell()
    except OSError:
        return offset, []
    return offset, [m.groupdict() for m in LOG_RE.finditer(data.decode("utf-8", "replace"))]


def log_size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return None


def correctness(cfg, state, out_dir, t0, verdict):
    state["phase"] = "correctness"
    payload = {"model": cfg.get("model_name") or "strata", "messages": [{"role": "user", "content": CORR_PROMPT}],
               "temperature": 0, "max_tokens": 80, "stream": False}
    s = time.monotonic()
    try:
        resp = post_get(BASE + "/v1/chat/completions", payload,
                        min(60.0, max(2.0, t0 + state.get("work_s", WORK_S) - s)))
    except (OSError, ValueError, urllib.error.URLError, urllib.error.HTTPError) as exc:
        return f"correctness request failed: {exc}"
    content = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    passed = parse_correctness(content, CORR_EXPECTED) is not None
    verdict["quality_pass"] = passed
    verdict["correctness"] = {"passed": passed, "content": content, "usage": resp.get("usage"),
                              "wall_s": round(time.monotonic() - s, 3)}
    save_json(Path(out_dir, "requests", "correctness.json"),
              {"request": payload, "response": resp, "wall_s": verdict["correctness"]["wall_s"]})
    return None if passed else "correctness output did not match the required JSON exactly"


def one_perf(cfg, out_dir, t0, kind, prompt, state, max_tokens=256):
    payload = {"model": cfg.get("model_name") or "strata", "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": max_tokens, "stream": True}
    if t0 + state.get("work_s", WORK_S) - time.monotonic() < 5:
        return {"kind": kind, "request": payload, "deadline_skip": True}
    pending = True
    with state["phase_lock"]:
        state["prefill_count"] += 1
        state["phase"] = "perf-prefill"
    def first_content():
        nonlocal pending
        with state["phase_lock"]:
            if pending:
                state["prefill_count"] -= 1
                pending = False
                state["phase"] = "perf-prefill" if state["prefill_count"] else "perf-decode"
    start_mono, start_epoch = time.monotonic(), time.time()
    try:
        res = stream_chat(BASE + "/v1/chat/completions", payload,
                          t0 + state.get("work_s", WORK_S), first_content)
        error = None
    except (OSError, ValueError, urllib.error.URLError, urllib.error.HTTPError) as exc:
        res, error = {}, f"{type(exc).__name__}: {exc}"
    finally:
        first_content()
    end_mono, end_epoch = time.monotonic(), time.time()
    rec = {"kind": kind, "request": payload, "ttft_s": res.get("ttft"), "wall_s": res.get("wall"),
           "start_mono_s": start_mono, "end_mono_s": end_mono,
           "start_epoch_s": start_epoch, "end_epoch_s": end_epoch,
           "received_chars": len(res.get("text") or ""), "received_text": res.get("text"),
           "usage": res.get("usage"), "finish_reason": res.get("finish"),
           "deadline_hit": res.get("deadline"), "completed": res.get("completed", False), "error": error}
    rec["prompt_progress"] = res.get("prompt_progress", [])
    rec["engine_timings"] = res.get("engine_timings")
    save_json(Path(out_dir, "requests", f"perf-{kind}.json"), rec)
    return rec


def perf(cfg, state, out_dir, t0, verdict, long_context=False, soak_seconds=0):
    state["phase_lock"] = threading.Lock()
    state["prefill_count"] = 0
    if soak_seconds > 0:
        return soak_perf(cfg, state, out_dir, t0, verdict, soak_seconds)
    parallel = int(cfg.get("parallel") or 1)
    state["phase"] = "perf-paired" if parallel >= 2 else "perf-single"
    jobs = [("text", long_context_prompt() if long_context else gen_prompt("text")),
            ("code", gen_prompt("code"))]
    off, s = log_size(cfg.get("log")), time.monotonic()
    out, threads = {}, []
    for kind, prompt in jobs:
        th = threading.Thread(target=lambda k=kind, p=prompt: out.update({k: one_perf(cfg, out_dir, t0, k, p, state)}))
        th.start()
        threads.append(th)
        if parallel < 2:
            th.join()
    for th in threads:
        th.join()
    recs = [out[k] for k, _ in jobs]
    off, lines = log_tail(cfg.get("log"), off)
    if long_context:
        text_rec = recs[0]
        text_rec["long_context_expected"] = long_context_expected()
        text_rec["long_context_got"] = parse_long_context(text_rec.get("received_text"))
        text_rec["long_context_pass"] = text_rec["long_context_got"] == text_rec["long_context_expected"]
        verdict["notes"].append("long-context text request uses a deterministic 1000-record retrieval gate "
                                "(limited functional coverage, not a general quality proof)")
    if parallel >= 2:
        pair = {"mode": "paired", "aggregate_wall_s": round(time.monotonic() - s, 3),
                "sum_request_wall_s": round(sum(r.get("wall_s") or 0 for r in recs), 3),
                "log_timings": lines, "requests": recs}
        verdict["perf"] = [pair]
        verdict["notes"].append(f"parallel={parallel}: paired aggregate {pair['aggregate_wall_s']} s vs "
                                f"{pair['sum_request_wall_s']} s summed request latencies; not a single-client baseline")
    else:
        for i, r in enumerate(recs):
            r["log_timings"] = lines[i] if i < len(lines) else None
        verdict["perf"] = recs
    state["phase"] = "verdict"
    if any(r.get("error") or r.get("deadline_skip") or not r.get("completed") or not r.get("received_chars") for r in recs):
        return "incomplete or failed performance response"
    if not lines:
        return "missing engine performance timings"
    if any(r.get("deadline_hit") for r in recs):
        return "perf request hit the work deadline"
    if long_context and not recs[0].get("long_context_pass"):
        return "long-context retrieval gate failed"
    return state["fail"]


def soak_perf(cfg, state, out_dir, t0, verdict, soak_seconds):
    """Serial soak requests until >= soak_seconds of actual load; the in-flight request finishes."""
    state["phase"] = "perf-soak"
    off = log_size(cfg.get("log"))
    load_start = time.monotonic()
    recs, n = [], 0
    while not state["fail"] and time.monotonic() - load_start < soak_seconds:
        rec = one_perf(cfg, out_dir, t0, f"soak-{n}", soak_prompt(n), state, max_tokens=SOAK_MAX_TOKENS)
        recs.append(rec)
        n += 1
        if rec.get("error") or rec.get("deadline_skip") or not rec.get("completed"):
            break
    off, lines = log_tail(cfg.get("log"), off)
    for i, r in enumerate(recs):
        r["log_timings"] = lines[i] if i < len(lines) else None
    verdict["perf"] = recs
    state["phase"] = "verdict"
    verdict["notes"].append(f"soak: {len(recs)} serial requests targeting >= {soak_seconds} s load, "
                            f"aggregate wall {round(time.monotonic() - load_start, 3)} s")
    if any(r.get("error") or r.get("deadline_skip") or not r.get("completed") or not r.get("received_chars") for r in recs):
        return "incomplete or failed soak request"
    if not lines:
        return "missing engine performance timings"
    if any(r.get("deadline_hit") for r in recs):
        return "soak request hit the work deadline"
    return state["fail"]


def telemetry_health(path):
    if not os.path.exists(path):
        return {"samples": 0}
    recs = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    out = {"samples": len(recs), "fail_reason": next((r["reason"] for r in recs if r["reason"]), None),
           "pin_max_s": max((r.get("pin_s") or 0 for r in recs), default=0)}
    for key in KEYS:
        vals = [r["sample"][key] for r in recs if r.get("sample")]
        if vals:
            out[f"{key}_max"] = max(vals)
    rpm = [r["sample"]["rpm"] for r in recs if r.get("sample")]
    if rpm:
        out["rpm_min"] = min(rpm)
    return out


def _load_power_series(path):
    """Ascending [(ts, watts), ...] of GPU power samples from a telemetry.jsonl."""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            sample = rec.get("sample")
            if not sample:
                continue
            ts, watts = rec.get("ts"), sample.get("power")
            if ts is None or watts is None:
                continue
            out.append((ts, watts))
    out.sort()
    return out


def _integrate_power(samples, t0, t1, max_gap_s=MAX_GAP_S):
    """Trapezoidal GPU power (W) -> joules over [t0, t1]. Returns (joules, reason).
    Requires a sample at/before each endpoint and at/after each endpoint so both endpoints are
    linearly interpolated (never extrapolated); rejects a raw telemetry gap > max_gap_s."""
    if t1 < t0:
        return None, "request end precedes start"
    if len(samples) < 2:
        return None, "fewer than two telemetry samples"
    if samples[0][0] > t0:
        return None, "request start precedes first telemetry sample (would extrapolate)"
    if samples[-1][0] < t1:
        return None, "request end follows last telemetry sample (would extrapolate)"

    # Bracket indices: samples[lo] <= t0 < samples[lo+1], samples[hi-1] < t1 <= samples[hi].
    lo = 0
    while lo + 1 < len(samples) and samples[lo + 1][0] <= t0:
        lo += 1
    hi = len(samples) - 1
    while hi - 1 >= 0 and samples[hi - 1][0] >= t1:
        hi -= 1
    # No raw telemetry hole larger than max_gap_s across the bracketed window.
    for i in range(lo + 1, hi + 1):
        gap = samples[i][0] - samples[i - 1][0]
        if gap > max_gap_s:
            return None, f"telemetry gap {gap:.2f} s exceeds {max_gap_s} s"

    def power_at(t):
        for i in range(1, len(samples)):
            if samples[i][0] >= t:
                a, b = samples[i - 1], samples[i]
                return a[1] + (t - a[0]) / (b[0] - a[0]) * (b[1] - a[1]) if b[0] > a[0] else b[1]
        return samples[-1][1]

    pts = [(t0, power_at(t0))]
    pts.extend((ts, w) for ts, w in samples if t0 < ts < t1)
    pts.append((t1, power_at(t1)))
    dedup, seen = [], set()
    for ts, w in sorted(pts):
        if ts in seen:
            continue
        seen.add(ts)
        dedup.append((ts, w))
    joules = sum((dedup[i][1] + dedup[i - 1][1]) * 0.5 * (dedup[i][0] - dedup[i - 1][0])
                 for i in range(1, len(dedup)))
    return round(joules, 3), None


def _attach_request_energy(rec, samples, max_gap_s=MAX_GAP_S):
    t0, t1 = rec.get("start_epoch_s"), rec.get("end_epoch_s")
    if t0 is None or t1 is None:
        rec["gpu_energy_j"], rec["gpu_energy_reason"] = None, "request timestamps missing"
        return
    joules, reason = _integrate_power(samples, t0, t1, max_gap_s)
    rec["gpu_energy_j"], rec["gpu_energy_reason"] = joules, reason
    lt = rec.get("log_timings") or {}
    prompt = int(lt["prompt"]) if lt.get("prompt") else None
    generated = int(lt["generated"]) if lt.get("generated") else None
    rec["prompt_tokens"], rec["generated_tokens"] = prompt, generated
    rec["prompt_tokens_per_gpu_j"] = round(prompt / joules, 3) if (joules and prompt is not None) else None
    rec["generated_tokens_per_gpu_j"] = round(generated / joules, 3) if (joules and generated is not None) else None


def attach_energy(perf, telemetry_path, max_gap_s=MAX_GAP_S):
    """Attach GPU-only energy (trapezoidal power integration) + engine tokens-per-joule to perf records.
    Single/soak entries are request dicts; a paired entry reports aggregate energy on the pair window
    because its requests overlap and cannot be attributed individually."""
    samples = _load_power_series(telemetry_path)
    for entry in perf:
        if "requests" in entry:  # paired mode
            reqs = entry["requests"]
            starts = [r.get("start_epoch_s") for r in reqs if r.get("start_epoch_s") is not None]
            ends = [r.get("end_epoch_s") for r in reqs if r.get("end_epoch_s") is not None]
            if starts and ends:
                entry["gpu_energy_j"], entry["gpu_energy_reason"] = _integrate_power(
                    samples, min(starts), max(ends), max_gap_s)
            else:
                entry["gpu_energy_j"], entry["gpu_energy_reason"] = None, "request timestamps missing"
            for r in reqs:
                r["gpu_energy_j"], r["gpu_energy_reason"] = None, \
                    "paired requests overlap; aggregate energy on the pair record"
        else:  # single/soak request record
            _attach_request_energy(entry, samples, max_gap_s)
    return perf


def mode_budget(long_context=False, soak_seconds=0):
    """(work_s, runtime_max_s) for a trial mode: soak > long-context > default.
    Single source of truth for the trial envelope; campaign code reads this so runner drift raises
    instead of silently overrunning the outer deadline."""
    if soak_seconds > 0:
        return SOAK_WORK_S, SOAK_RUNTIME_MAX_S
    if long_context:
        return LONG_WORK_S, LONG_RUNTIME_MAX_S
    return WORK_S, RUNTIME_MAX_S


def run(cfg_path, out_dir, long_context=False, soak_seconds=0):
    t0 = time.monotonic()
    work_s, runtime_max = mode_budget(long_context, soak_seconds)
    state = {"fail": None, "phase": "preflight", "stop": threading.Event(), "owned": False,
             "t0": t0, "monitor_ready": threading.Event(), "work_s": work_s}
    verdict = {"unit": UNIT, "port": PORT, "config": cfg_path,
               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "outcome": None, "quality_pass": None, "reason": None, "telemetry_health": None,
               "correctness": None, "perf": [], "status": None, "timings": {}, "notes": []}
    telemetry_thread, code, reason = None, 1, None
    try:
        try:
            cfg = json.loads(Path(cfg_path).read_text())
        except (OSError, ValueError) as exc:
            reason = f"config unreadable: {exc}"
        if not reason:
            reason = preflight_reason(cfg)
        if not reason:
            hwmon, devdir = _guard().find_mi50()
            state["phase"] = "starting"
            telemetry_thread = threading.Thread(target=telemetry_loop,
                                                args=(state, hwmon, devdir, os.path.join(out_dir, "telemetry.jsonl")),
                                                daemon=True)
            telemetry_thread.start()
            if not state["monitor_ready"].wait(5) or state["fail"]:
                reason = state["fail"] or "monitor not ready"
            else:
                reason = launch(cfg_path, runtime_max)
                # Own (and later clean up) the transient only when its creation is verified:
                # systemd-run exit 0. A failed launch never marks ownership, so cleanup cannot
                # stop a pre-existing unit/container that raced in after preflight.
                state["owned"] = reason is None
                reason = reason or state["fail"]
        if not reason:
            reason = wait_ready(state, t0)
            verdict["timings"]["ready_s"] = round(time.monotonic() - t0, 3)
        if not reason:
            reason = status_check(cfg, verdict)
        if not reason:
            reason = correctness(cfg, state, out_dir, t0, verdict) or state["fail"]
        if not reason:
            reason = perf(cfg, state, out_dir, t0, verdict, long_context, soak_seconds)
        if not reason and time.monotonic() > t0 + state["work_s"]:
            reason = "work deadline exceeded"
        if not reason:
            verdict["outcome"], code = "pass", 0
    except KeyboardInterrupt:
        reason, verdict["outcome"] = "aborted by signal", "aborted"
    except Exception as exc:
        reason = f"runner error: {type(exc).__name__}: {exc}"
    finally:
        state["stop"].set()
        if telemetry_thread:
            telemetry_thread.join(2)
        cleanup_errors = cleanup() if state["owned"] else []
        try:
            attach_energy(verdict["perf"], os.path.join(out_dir, "telemetry.jsonl"))
        except Exception as exc:
            reason = f"energy measurement failed: {type(exc).__name__}: {exc}"
            verdict["outcome"], code = "fail", 1
        if cleanup_errors:
            reason = "cleanup failed: " + "; ".join(cleanup_errors)
            verdict["outcome"], code = "fail", 1
        verdict["reason"] = reason
        verdict["outcome"] = verdict["outcome"] or ("fail" if reason else "pass")
        verdict["timings"]["total_s"] = round(time.monotonic() - t0, 3)
        verdict["telemetry_health"] = telemetry_health(os.path.join(out_dir, "telemetry.jsonl"))
        if state["fail"] or (state["owned"] and not verdict["telemetry_health"].get("samples")):
            reason = state["fail"] or "missing safety telemetry"
            verdict["reason"], verdict["outcome"], code = reason, "fail", 1
        save_json(Path(out_dir, "verdict.json"), verdict)
        print(f"[strata-trial] {verdict['outcome']} quality_pass={verdict['quality_pass']} "
              f"samples={verdict['telemetry_health'].get('samples')} reason={reason or '-'}", flush=True)
    return code


def main(argv=None):
    global CAP_W
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="trial config JSON (env must set STRATA_CONTAINER_NAME)")
    ap.add_argument("--out", required=True, help="existing bench_record run dir for verdict/telemetry/requests")
    ap.add_argument("--cap-w", type=int, choices=(100, 125, 150), default=150)
    ap.add_argument("--long-context", action="store_true",
                    help="use a deterministic ~32k-token text retrieval gate (default worker prompts unchanged)")
    ap.add_argument("--soak-seconds", type=int, choices=(0, 600), default=0,
                    help="serial soak requests until >= N s of actual load (0 disables; default worker/long unchanged)")
    a = ap.parse_args(argv)
    CAP_W = a.cap_w
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, _interrupt)
    return run(a.config, a.out, a.long_context, a.soak_seconds)


if __name__ == "__main__":
    sys.exit(main())
