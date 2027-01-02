#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Supervised live TP=2 window driver for C1 (stock), C4/C5 (enabled + API), and C6 (A/B/A bench).

Must ONLY be invoked inside exclusive gpuq + tools/rig_queue.sh supervision!
Monitors MI50 HBM temperature (<75 C hard stop) and RAS (0 UE/DE) continuously.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

BDFS = ("<pci-0c>", "<pci-45>", "<pci-48>")
TMEM_STOP_C = 75.0

CORPUS = [
    {"id": "factual", "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}], "max_tokens": 16},
    {"id": "unicode", "messages": [{"role": "user", "content": "Translate 'hello' to Japanese (kanji/kana) and Greek. Be brief."}], "max_tokens": 32},
    {"id": "code", "messages": [{"role": "user", "content": "Write a one-line Python function `add(a, b)` returning `a + b`."}], "max_tokens": 40},
    {
        "id": "multiturn",
        "messages": [
            {"role": "user", "content": "Remember the secret code: 7391."},
            {"role": "assistant", "content": "Noted: 7391."},
            {"role": "user", "content": "What was the secret code? Reply with digits only."},
        ],
        "max_tokens": 16,
    },
    {"id": "early_eos", "messages": [{"role": "user", "content": "Reply with the exact word YES and nothing else."}], "max_tokens": 32},
    {"id": "boundary", "messages": [{"role": "user", "content": "Count from 1 to 20 separated by commas."}], "max_tokens": 48},
]

BENCH_HEADER = [
    "arm", "trial", "utc", "commit", "plugin_sha", "hsaco_sha", "model_sha",
    "tp", "device_set", "context", "prompt_ids", "emitted_ids", "warmup",
    "ttft_ms", "prefill_tok_s", "decode_ms_per_token", "decode_tok_s",
    "peak_bytes_per_rank", "dispatch_trace", "health_log", "verdict",
]


def read_gpu_health() -> dict:
    cards = {}
    max_hbm = 0.0
    ras_bad = False
    for bdf in BDFS:
        dev = Path(f"/sys/bus/pci/devices/{bdf}")
        hw = next(dev.glob("hwmon/hwmon*"))
        hbm = int((hw / "temp3_input").read_text().strip()) / 1000.0
        edge = int((hw / "temp1_input").read_text().strip()) / 1000.0
        vram_used = int((dev / "mem_info_vram_used").read_text().strip())
        ras_txt = (dev / "ras/umc_err_count").read_text().strip()
        ue = 0
        de = 0
        for line in ras_txt.splitlines():
            if line.startswith("ue:"):
                ue = int(line.split(":")[1].strip())
            elif line.startswith("de:"):
                de = int(line.split(":")[1].strip())
        if ue > 0 or de > 0:
            ras_bad = True
        max_hbm = max(max_hbm, hbm)
        cards[bdf] = {"hbm_c": hbm, "edge_c": edge, "vram_used": vram_used, "ue": ue, "de": de}
    return {"utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "max_hbm_c": max_hbm, "ras_bad": ras_bad, "cards": cards}


def assert_safe(health_log: list[dict]) -> dict:
    h = read_gpu_health()
    health_log.append(h)
    if h["max_hbm_c"] >= TMEM_STOP_C:
        raise RuntimeError(f"THERMAL HARD STOP: HBM {h['max_hbm_c']} C >= {TMEM_STOP_C} C")
    if h["ras_bad"]:
        raise RuntimeError(f"RAS HARD STOP: non-zero UE/DE detected: {h}")
    return h


def wait_ready(proc: subprocess.Popen, base: str, health_log: list[dict], timeout_s: float = 600.0) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited prematurely with rc={proc.returncode}")
        assert_safe(health_log)
        try:
            r = httpx.get(f"{base}/health", timeout=2.0)
            if r.status_code == 200:
                return round(time.perf_counter() - t0, 2)
        except Exception:
            pass
        time.sleep(3.0)
    raise RuntimeError(f"vLLM server did not become healthy within {timeout_s}s")


def run_corpus(base_v1: str, model: str, health_log: list[dict]) -> list[dict]:
    out = []
    for item in CORPUS:
        assert_safe(health_log)
        payload = {
            "model": model,
            "messages": item["messages"],
            "max_tokens": item["max_tokens"],
            "temperature": 0.0,
            "seed": 12345,
            "return_token_ids": True,
        }
        r = httpx.post(f"{base_v1}/chat/completions", json=payload, timeout=180.0)
        r.raise_for_status()
        data = r.json()
        ch = data["choices"][0]
        msg = ch["message"]
        out.append({
            "id": item["id"],
            "finish_reason": ch.get("finish_reason"),
            "token_ids": ch.get("token_ids"),
            "prompt_token_ids": data.get("prompt_token_ids"),
            "content": msg.get("content"),
            "reasoning": msg.get("reasoning") or msg.get("reasoning_content"),
            "usage": data.get("usage"),
        })
    return out


def run_bench_arm(
    base_v1: str,
    model: str,
    arm: str,
    csv_path: Path,
    meta: dict,
    health_log: list[dict],
    bursts: int = 3,
    max_tokens: int = 48,
    burst_sleep: float = 10.0,
) -> list[dict]:
    prompt = "Explain how tensor parallelism splits an MLP layer across two GPUs in concise technical bullets."
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    rows = []
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BENCH_HEADER)
        if write_header:
            w.writeheader()
        for trial in range(bursts):
            h_pre = assert_safe(health_log)
            t0 = time.perf_counter()
            first_t = None
            toks = 0
            last_usage = {}
            emitted_ids = []
            with httpx.stream(
                "POST",
                f"{base_v1}/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "seed": 42,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "return_token_ids": True,
                },
                timeout=180.0,
            ) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    ev = json.loads(body)
                    if ev.get("usage"):
                        last_usage = ev["usage"]
                    choices = ev.get("choices") or []
                    if choices:
                        c0 = choices[0]
                        if c0.get("token_ids"):
                            emitted_ids.extend(c0["token_ids"])
                        delta = c0.get("delta", {})
                        if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                            if first_t is None:
                                first_t = time.perf_counter()
                            toks += 1
            t1 = time.perf_counter()
            h_post = assert_safe(health_log)
            comp_toks = last_usage.get("completion_tokens", toks)
            prompt_toks = last_usage.get("prompt_tokens", 0)
            ttft_ms = ((first_t or t1) - t0) * 1000.0
            prefill_tok_s = (prompt_toks / max(1e-6, ttft_ms / 1000.0)) if prompt_toks else 0.0
            decode_s = max(1e-6, t1 - (first_t or t0))
            decode_tok_s = max(0, comp_toks - 1) / decode_s if comp_toks > 1 else 0.0
            decode_ms = (1000.0 / decode_tok_s) if decode_tok_s > 0 else 0.0
            peak_vram = max(c["vram_used"] for b, c in h_post["cards"].items() if b in ("<pci-0c>", "<pci-48>"))
            row = {
                "arm": arm,
                "trial": trial,
                "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "commit": meta["commit"],
                "plugin_sha": meta["plugin_sha"],
                "hsaco_sha": meta["hsaco_sha"],
                "model_sha": meta["model_sha"],
                "tp": 2,
                "device_set": meta["device_set"],
                "context": 8192,
                "prompt_ids": prompt_toks,
                "emitted_ids": json.dumps(emitted_ids) if emitted_ids else comp_toks,
                "warmup": 1 if trial == 0 else 0,
                "ttft_ms": round(ttft_ms, 3),
                "prefill_tok_s": round(prefill_tok_s, 3),
                "decode_ms_per_token": round(decode_ms, 3),
                "decode_tok_s": round(decode_tok_s, 3),
                "peak_bytes_per_rank": peak_vram,
                "dispatch_trace": meta.get("dispatch_trace", ""),
                "health_log": meta.get("health_log_path", ""),
                "verdict": "WARMUP" if trial == 0 else "MEASURED",
            }
            w.writerow(row)
            f.flush()
            rows.append(row)
            print(f"  [{arm} trial={trial}] toks={comp_toks} ttft={row['ttft_ms']}ms decode={row['decode_tok_s']} tok/s ({row['decode_ms_per_token']} ms/tok) hbm_max={h_post['max_hbm_c']}C", flush=True)
            if trial + 1 < bursts:
                time.sleep(burst_sleep)
    return rows


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    except Exception:
        proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stock_a1", "vegajet_b", "stock_a2"], required=True)
    ap.add_argument("--run-dir", type=Path, default=Path("/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z"))
    ap.add_argument("--proj-dir", type=Path, default=Path("/srv/dev/projects/vegajet-vllm-plugin"))
    ap.add_argument("--model-file", type=Path, default=Path("/srv/ai/models/qwen/qwen4-35b-a3b/unsloth/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"))
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    venv = args.run_dir / "venv"
    ev_dir = args.run_dir / "evidence"
    log_dir = args.run_dir / "logs"
    ev_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    enabled = args.mode == "vegajet_b"
    proof_log = ev_dir / f"proof-{args.mode}.jsonl"
    if proof_log.exists():
        proof_log.unlink()

    env = os.environ.copy()
    env["VEGAJET_OP"] = "1" if enabled else "0"
    env["VEGAJET_DIAG"] = "0"  # keep diagnostic logging off during normal/bench runs
    env["VEGAJET_PROOF_LOG"] = str(proof_log) if args.mode != "stock_a2" else ""
    # Respect device visibility already exported by canonical /usr/local/bin/gpuq
    if not env.get("ROCR_VISIBLE_DEVICES") and not env.get("HIP_VISIBLE_DEVICES"):
        env["ROCR_VISIBLE_DEVICES"] = "0,2"
    env.pop("CUDA_VISIBLE_DEVICES", None)

    server_log = log_dir / f"vllm-{args.mode}.log"
    cmd = [
        str(venv / "bin" / "vllm-gfx906"),
        "serve",
        str(args.model_file),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--served-model-name", "qwen4-35b",
        "--tensor-parallel-size", "2",
        "--max-model-len", "8192",
        "--max-num-batched-tokens", "2048",
        "--max-num-seqs", "4",
        "--gpu-memory-utilization", "0.85",
        "--limit-mm-per-prompt", '{"image": 0, "video": 0}',
    ]
    health_log: list[dict] = []
    assert_safe(health_log)

    print(f"=== Launching vLLM TP=2 ({args.mode}, VEGAJET_OP={env['VEGAJET_OP']}) ===", flush=True)
    log_f = open(server_log, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    base = f"http://127.0.0.1:{args.port}"
    base_v1 = f"{base}/v1"

    try:
        load_s = wait_ready(proc, base, health_log)
        print(f"Server READY in {load_s}s (log: {server_log})", flush=True)
        models = httpx.get(f"{base_v1}/models", timeout=15.0).json()

        commit_sha = subprocess.check_output(["git", "-C", str(args.proj_dir), "rev-parse", "HEAD"], text=True).strip()
        manifest = json.loads((args.proj_dir / "src/vegajet_vllm_plugin/artifacts/hsaco_manifest.json").read_text())
        fixture = json.loads((args.run_dir / "fixtures/fixture.json").read_text())
        health_path = ev_dir / f"health-{args.mode}.json"
        meta = {
            "commit": commit_sha[:12],
            "plugin_sha": commit_sha[:12],
            "hsaco_sha": manifest["hsaco_sha256"][:16],
            "model_sha": fixture["shards"][0]["header_1mib_sha256"][:16],
            "device_set": "0,2",
            "dispatch_trace": str(proof_log) if proof_log.exists() else "",
            "health_log_path": str(health_path),
        }

        if args.mode == "stock_a1":
            # 1. C1 stock-http.json
            smoke_r = httpx.post(
                f"{base_v1}/chat/completions",
                json={"model": "qwen4-35b", "messages": [{"role": "user", "content": "Reply with OK."}], "max_tokens": 16, "temperature": 0.0},
                timeout=120.0,
            ).json()
            (ev_dir / "stock-http.json").write_text(json.dumps({"load_s": load_s, "models": models, "smoke": smoke_r}, indent=2) + "\n")
            print("Saved stock-http.json", flush=True)
            # 2. Deterministic corpus
            corpus = run_corpus(base_v1, "qwen4-35b", health_log)
            (ev_dir / "corpus-stock.json").write_text(json.dumps(corpus, indent=2) + "\n")
            print(f"Saved corpus-stock.json ({len(corpus)} prompts)", flush=True)
            # 3. Benchmark control_a1
            run_bench_arm(base_v1, "qwen4-35b", "control_a1", args.run_dir / "bench.csv", meta, health_log)

        elif args.mode == "vegajet_b":
            # 1. Deterministic corpus
            corpus = run_corpus(base_v1, "qwen4-35b", health_log)
            (ev_dir / "corpus-vegajet.json").write_text(json.dumps(corpus, indent=2) + "\n")
            print(f"Saved corpus-vegajet.json ({len(corpus)} prompts)", flush=True)
            # 2. Full live HTTP API regression suite (C5)
            api_env = os.environ.copy()
            api_env["VEGAJET_LIVE_URL"] = base_v1
            r_api = subprocess.run(
                [str(venv / "bin" / "pytest"), "-v", f"--junitxml={ev_dir / 'api-tests.xml'}", str(args.proj_dir / "tests" / "test_http_api.py")],
                env=api_env,
                text=True,
            )
            if r_api.returncode != 0:
                raise RuntimeError(f"Live API test suite failed (rc={r_api.returncode})")
            # 3. Summarize dispatch proof (C4)
            proof_events = []
            if proof_log.exists():
                for line in proof_log.read_text().splitlines():
                    if line.strip():
                        proof_events.append(json.loads(line))
            ranks_hit = sorted({e.get("rank") for e in proof_events if e.get("event") == "vegajet_dispatch"})
            symbols = sorted({e.get("symbol") for e in proof_events if e.get("event") == "vegajet_dispatch"})
            dispatch_summary = {
                "load_s": load_s,
                "hsaco_sha256": manifest["hsaco_sha256"],
                "total_events": len(proof_events),
                "vegajet_dispatch_count": sum(1 for e in proof_events if e.get("event") == "vegajet_dispatch"),
                "unsupported_fallback_count": sum(1 for e in proof_events if e.get("event") == "unsupported_fallback"),
                "launch_error_count": sum(1 for e in proof_events if e.get("event") == "launch_error_fail_closed"),
                "ranks_hit": ranks_hit,
                "symbols": symbols,
                "proof_log": str(proof_log),
            }
            (ev_dir / "dispatch-test.json").write_text(json.dumps(dispatch_summary, indent=2) + "\n")
            print("Saved dispatch-test.json:", json.dumps(dispatch_summary), flush=True)
            # 4. Benchmark plugin_b (turn off proof logging? Already in-process, minimal overhead; record cleanly)
            run_bench_arm(base_v1, "qwen4-35b", "plugin_b", args.run_dir / "bench.csv", meta, health_log)

        elif args.mode == "stock_a2":
            run_bench_arm(base_v1, "qwen4-35b", "control_a2", args.run_dir / "bench.csv", meta, health_log)

        health_path.write_text(json.dumps(health_log, indent=2) + "\n")
    finally:
        print(f"Stopping vLLM server ({args.mode}) cooperatively...", flush=True)
        stop_server(proc)
        log_f.close()


if __name__ == "__main__":
    main()
