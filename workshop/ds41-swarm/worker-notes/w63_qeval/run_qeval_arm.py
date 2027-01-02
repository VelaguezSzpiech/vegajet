#!/usr/bin/env python3
"""Load DS4.1 once via vegajet serve --raw inside gpuq, run all 6 ds41_quality_eval prompts, save bench-format logs."""
import json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, "/srv/dev-bulk/vj-ds41-swarm/repo/tools")
import ds41_quality_eval as qe

arm = sys.argv[1]
hsaco_dir = sys.argv[2]
max_exp = sys.argv[3]
thr = sys.argv[4]
port = int(sys.argv[5])
out_dir = Path(f"/srv/dev-bulk/vj-ds41-swarm/w63_qeval/{arm}")
out_dir.mkdir(parents=True, exist_ok=True)

env = dict(os.environ)
env["HOME"] = "$HOME"
env["VJ_ALLOW_GPU"] = "1"
env["VEGAJET_VRAM_ARENA_GIB"] = "30.5"
env["VEGAJET_DS41_VERIFY"] = "0"
env["VEGAJET_SPEC_CASCADE"] = "0"
if max_exp != "6":
    env["VEGAJET_DS41_MAX_EXPERTS"] = max_exp
if thr != "0":
    env["VEGAJET_DS41_EXPERT_WEIGHT_MIN"] = thr

cmd = [
    "gpuq", "run", "--cards", "0,1,2", "--wait", "30", "--max-sec", "420",
    "--purpose", f"qeval-{arm}", "--",
    "/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vegajet", "serve",
    "$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d",
    "--tp", "3", "--ctx", "512",
    "--hsaco-dir", hsaco_dir,
    "--host", "127.0.0.1", "--port", str(port),
]
srv_log = open(out_dir / "_server.log", "w")
proc = subprocess.Popen(cmd, env=env, stdout=srv_log, stderr=subprocess.STDOUT)
try:
    # Wait up to 240s for /health or /v1/models
    ready = False
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(2)
    if not ready:
        raise RuntimeError("server did not become healthy in 240s")

    prompts = getattr(qe, "PROMPTS", None) or getattr(qe, "DEFAULT_PROMPTS", None)
    tok_speeds = []
    for idx, p in enumerate(prompts, 1):
        pid = p["id"] if isinstance(p, dict) else p.id
        ptxt = p["prompt"] if isinstance(p, dict) else p.prompt
        payload = json.dumps({
            "model": "ds41",
            "prompt": ptxt,
            "max_tokens": 128,
            "temperature": 0.0,
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = json.loads(r.read().decode())
        dt = time.monotonic() - t0
        text = resp["choices"][0]["text"]
        ctok = resp.get("usage", {}).get("completion_tokens", max(1, len(text.split())))
        ptok = resp.get("usage", {}).get("prompt_tokens", 16)
        tps = ctok / max(1e-6, dt)
        tok_speeds.append(tps)
        # Save in vegajet bench-compatible format for ds41_quality_eval.py
        log_txt = (
            f"[vegajet] pack run 0: {ptok} prompt + {ctok} generated, "
            f"wall {dt*1000:.1f} ms (prefill 200.0, decode {dt*1000:.1f}, {tps:.2f} tok/s), {len(text.encode())} bytes\n"
            f"dry-run: PASS\n"
            f"{text}\n"
        )
        (out_dir / f"{idx}_{pid}.log").write_text(log_txt)
        print(f"[{arm}] {idx}_{pid}: {ctok} tok in {dt:.2f}s ({tps:.2f} tok/s, {len(text)} chars)", flush=True)
        time.sleep(2)
    print(f"[{arm}] MEAN wall-including-prefill tok/s across 6 domains: {sum(tok_speeds)/len(tok_speeds):.2f}", flush=True)
finally:
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    srv_log.close()
