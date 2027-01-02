#!/usr/bin/env python3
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
    try:
        with open(path, "a", encoding="utf-8") as f:
            while not state["stop"].is_set():
                sample, hb, cap = guard.read_sample(hwmon, devdir), hb_age(), read_cap(hwmon)
                if not state.get("prefill_count", 0):
                    pin = 0
                reason, pin = safety_reason(sample, cap, hb, latch_present(), pin)
                if time.monotonic() - state["t0"] >= WORK_S:
                    reason = "independent work deadline"
                f.write(json.dumps({"ts": round(time.time(), 3), "phase": state["phase"], "reason": reason,
                                    "cap_w": cap, "pin_s": pin, "hb_age_s": round(hb, 2),
                                    "sample": dict(zip(KEYS, sample)) if sample else None}) + "\n")
                f.flush()
                if reason:
                    state["fail"] = reason
                state["monitor_ready"].set()
                if reason:
                    emergency_stop(state)
                    return
                state["stop"].wait(1.0)
    except Exception as exc:
        state["fail"] = f"monitor failed: {exc}"
        state["monitor_ready"].set()
        emergency_stop(state)


def launch(cfg_path):
    cmd = ["systemd-run", "--user", "--unit=" + UNIT, "--collect",
           "--property=RuntimeMaxSec=240", "--property=Restart=no",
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
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    out = {"text": "", "ttft": None, "usage": None, "finish": None, "deadline": False, "completed": False}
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
                out["completed"] = True
                break
            try:
                obj = json.loads(body)
            except ValueError:
                continue
            choices = obj.get("choices") or []
            delta = (choices[0].get("delta") or {}) if choices else {}
            if obj.get("usage"):
                out["usage"] = obj["usage"]
            if choices and choices[0].get("finish_reason") is not None:
                out["finish"] = choices[0]["finish_reason"]
                out["completed"] = True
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
        resp = post_get(BASE + "/v1/chat/completions", payload, min(60.0, max(2.0, t0 + WORK_S - s)))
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


def one_perf(cfg, out_dir, t0, kind, prompt, state):
    payload = {"model": cfg.get("model_name") or "strata", "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": 256, "stream": True}
    if t0 + WORK_S - time.monotonic() < 5:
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
    try:
        res = stream_chat(BASE + "/v1/chat/completions", payload, t0 + WORK_S, first_content)
        error = None
    except (OSError, ValueError, urllib.error.URLError, urllib.error.HTTPError) as exc:
        res, error = {}, f"{type(exc).__name__}: {exc}"
    finally:
        first_content()
    rec = {"kind": kind, "request": payload, "ttft_s": res.get("ttft"), "wall_s": res.get("wall"),
           "received_chars": len(res.get("text") or ""), "received_text": res.get("text"),
           "usage": res.get("usage"), "finish_reason": res.get("finish"),
           "deadline_hit": res.get("deadline"), "completed": res.get("completed", False), "error": error}
    save_json(Path(out_dir, "requests", f"perf-{kind}.json"), rec)
    return rec


def perf(cfg, state, out_dir, t0, verdict):
    parallel = int(cfg.get("parallel") or 1)
    state["phase"] = "perf-paired" if parallel >= 2 else "perf-single"
    state["phase_lock"] = threading.Lock()
    state["prefill_count"] = 0
    jobs = [("text", gen_prompt("text")), ("code", gen_prompt("code"))]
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


def run(cfg_path, out_dir):
    t0 = time.monotonic()
    state = {"fail": None, "phase": "preflight", "stop": threading.Event(), "owned": False,
             "t0": t0, "monitor_ready": threading.Event()}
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
                reason = launch(cfg_path)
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
            reason = perf(cfg, state, out_dir, t0, verdict)
        if not reason and time.monotonic() > t0 + WORK_S:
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
    a = ap.parse_args(argv)
    CAP_W = a.cap_w
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, _interrupt)
    return run(a.config, a.out)


if __name__ == "__main__":
    sys.exit(main())
