#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Fast combined C5 (reliability/API/corpus/proof) + C7 (clean-install live inference/rollback) runner.

Boots vLLM ONCE per mode (--mode enabled | stock) from the specified --venv-dir
and runs all live HTTP verification in ~30-45s after server READY while enforcing
MI50 HBM < 75C and RAS 0 UE/DE.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import signal
import subprocess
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


def read_gpu_health() -> dict:
    cards = {}
    max_hbm = 0.0
    ras_bad = False
    for bdf in BDFS:
        dev = Path(f"/sys/bus/pci/devices/{bdf}")
        hw = next(dev.glob("hwmon/hwmon*"))
        hbm = int((hw / "temp3_input").read_text().strip()) / 1000.0
        vram = int((dev / "mem_info_vram_used").read_text().strip())
        ras_txt = (dev / "ras/umc_err_count").read_text().strip()
        ue = de = 0
        for line in ras_txt.splitlines():
            if line.startswith("ue:"):
                ue = int(line.split(":")[1].strip())
            elif line.startswith("de:"):
                de = int(line.split(":")[1].strip())
        if ue > 0 or de > 0:
            ras_bad = True
        max_hbm = max(max_hbm, hbm)
        cards[bdf] = {"hbm_c": hbm, "vram_used": vram, "ue": ue, "de": de}
    return {"utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "max_hbm_c": max_hbm, "ras_bad": ras_bad, "cards": cards}


def assert_safe(health_log: list[dict]) -> dict:
    h = read_gpu_health()
    health_log.append(h)
    if h["max_hbm_c"] >= TMEM_STOP_C:
        raise RuntimeError(f"THERMAL HARD STOP: HBM {h['max_hbm_c']} C >= {TMEM_STOP_C} C")
    if h["ras_bad"]:
        raise RuntimeError(f"RAS HARD STOP: {h}")
    return h


def wait_ready(proc: subprocess.Popen, base: str, health_log: list[dict], timeout_s: float = 540.0) -> float:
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
        time.sleep(2.5)
    raise RuntimeError(f"vLLM server did not become healthy within {timeout_s}s")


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
        proc.wait(timeout=15)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venv-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["enabled", "stock"], required=True)
    ap.add_argument("--tag", default="final")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--run-dir", type=Path, default=Path("/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z"))
    ap.add_argument("--proj-dir", type=Path, default=Path("/srv/dev/projects/vegajet-vllm-plugin"))
    ap.add_argument("--model-file", type=Path, default=Path("/srv/ai/models/qwen/qwen4-35b-a3b/unsloth/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"))
    args = ap.parse_args()

    ev_dir = args.run_dir / "evidence"
    log_dir = args.run_dir / "logs"
    ev_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    enabled = args.mode == "enabled"
    proof_log = ev_dir / f"proof-{args.tag}-{args.mode}.jsonl"
    if proof_log.exists():
        proof_log.unlink()

    env = os.environ.copy()
    env["VEGAJET_OP"] = "1" if enabled else "0"
    env["VEGAJET_DIAG"] = "0"
    env["VEGAJET_PROOF_LOG"] = str(proof_log)
    env.pop("CUDA_VISIBLE_DEVICES", None)

    server_log = log_dir / f"vllm-{args.tag}-{args.mode}.log"
    cmd = [
        str(args.venv_dir / "bin" / "vllm-gfx906"),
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

    print(f"=== [{args.tag}] Launching {args.mode} from {args.venv_dir} (VEGAJET_OP={env['VEGAJET_OP']}) ===", flush=True)
    log_f = open(server_log, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    base = f"http://127.0.0.1:{args.port}"
    base_v1 = f"{base}/v1"

    summary: dict = {"tag": args.tag, "mode": args.mode, "venv_dir": str(args.venv_dir), "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    try:
        load_s = wait_ready(proc, base, health_log)
        summary["load_s"] = load_s
        print(f"  READY in {load_s}s", flush=True)

        # 1. Health + models + chat_client smoke (C7 user-facing checks)
        h_resp = httpx.get(f"{base}/health", timeout=10.0)
        h_resp.raise_for_status()
        models = httpx.get(f"{base_v1}/models", timeout=10.0).json()
        smoke_proc = subprocess.run(
            [str(args.venv_dir / "bin" / "python"), str(args.proj_dir / "scripts" / "chat_client.py"),
             "--base-url", base_v1, "--model", "qwen4-35b", "--smoke"],
            capture_output=True, text=True, check=True,
        )
        summary["health_ok"] = True
        summary["models"] = [m["id"] for m in models.get("data", [])]
        summary["smoke_stdout"] = smoke_proc.stdout.strip()
        print(f"  health + smoke OK: {summary['smoke_stdout'][:120]}", flush=True)

        if enabled:
            # 2. Run full live API + C5 expanded reliability pytest suite
            test_env = os.environ.copy()
            test_env["VEGAJET_LIVE_URL"] = base_v1
            test_env["VEGAJET_PROOF_LOG"] = str(proof_log)
            junit_path = ev_dir / f"c5-live-{args.tag}.xml"
            r_pt = subprocess.run(
                [
                    str(args.venv_dir / "bin" / "pytest"), "-v",
                    f"--junitxml={junit_path}",
                    str(args.proj_dir / "tests" / "test_http_api.py"),
                    str(args.proj_dir / "tests" / "test_c5_reliability.py"),
                ],
                env=test_env, text=True,
            )
            summary["pytest_rc"] = r_pt.returncode
            summary["junit_xml"] = str(junit_path)
            if r_pt.returncode != 0:
                raise RuntimeError(f"C5 live pytest failed rc={r_pt.returncode}")

            # 3. 6-prompt greedy corpus
            corpus_out = []
            for item in CORPUS:
                assert_safe(health_log)
                r = httpx.post(
                    f"{base_v1}/chat/completions",
                    json={"model": "qwen4-35b", "messages": item["messages"], "max_tokens": item["max_tokens"],
                          "temperature": 0.0, "seed": 12345, "return_token_ids": True},
                    timeout=180.0,
                )
                r.raise_for_status()
                d = r.json()
                corpus_out.append({"id": item["id"], "token_ids": d["choices"][0].get("token_ids"), "content": d["choices"][0]["message"].get("content")})
            (ev_dir / f"corpus-{args.tag}-enabled.json").write_text(json.dumps(corpus_out, indent=2) + "\n")

            # 4. Dispatch proof summary
            events = [json.loads(ln) for ln in proof_log.read_text().splitlines() if ln.strip()] if proof_log.exists() else []
            summary["dispatch_proof"] = {
                "total_events": len(events),
                "vegajet_dispatch": sum(1 for e in events if e.get("event") == "vegajet_dispatch"),
                "unsupported_fallback": sum(1 for e in events if e.get("event") == "unsupported_fallback"),
                "launch_errors": sum(1 for e in events if e.get("event") == "launch_error_fail_closed"),
                "ranks_hit": sorted({e.get("rank") for e in events if e.get("event") == "vegajet_dispatch"}),
                "symbols": sorted({e.get("symbol") for e in events if e.get("event") == "vegajet_dispatch"}),
                "shapes": sorted({tuple(e.get("shape", [])) for e in events if e.get("event") == "vegajet_dispatch"}),
            }
            print("  dispatch_proof:", json.dumps(summary["dispatch_proof"]), flush=True)
        else:
            # Verify 0 VegaJet dispatches in stock mode + close concurrent4_fixed64 A2 bracket
            events = [json.loads(ln) for ln in proof_log.read_text().splitlines() if ln.strip()] if proof_log.exists() else []
            summary["stock_vegajet_dispatches"] = sum(1 for e in events if e.get("event") == "vegajet_dispatch")
            assert summary["stock_vegajet_dispatches"] == 0, f"Stock mode had VegaJet dispatches: {summary['stock_vegajet_dispatches']}"

            import concurrent.futures
            import statistics

            short_prompt = "Explain how tensor parallelism splits an MLP layer across two GPUs in concise technical bullets."

            def _stream_64() -> int:
                last_usage = {}
                toks = 0
                with httpx.stream(
                    "POST",
                    f"{base_v1}/chat/completions",
                    json={
                        "model": "qwen4-35b",
                        "messages": [{"role": "user", "content": short_prompt}],
                        "max_tokens": 64,
                        "temperature": 0.0,
                        "seed": 42,
                        "ignore_eos": True,
                        "stream": True,
                        "stream_options": {"include_usage": True},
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
                        c = ev.get("choices") or []
                        if c and (c[0].get("delta", {}).get("content") or c[0].get("delta", {}).get("reasoning")):
                            toks += 1
                return int(last_usage.get("completion_tokens", toks))

            c4_agg = []
            for idx in range(1 + 5):
                assert_safe(health_log)
                t0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    counts = list(ex.map(lambda _: _stream_64(), range(4)))
                t1 = time.perf_counter()
                agg = sum(counts) / max(1e-6, t1 - t0)
                if idx > 0:
                    c4_agg.append(round(agg, 3))
                time.sleep(0.5)
            summary["concurrent4_fixed64_a2"] = {
                "n": len(c4_agg),
                "agg_tok_s_median": round(statistics.median(c4_agg), 3),
                "agg_tok_s_stdev": round(statistics.stdev(c4_agg), 3) if len(c4_agg) > 1 else 0.0,
                "raw_agg_tok_s": c4_agg,
            }
            print("  concurrent4_fixed64_a2:", json.dumps(summary["concurrent4_fixed64_a2"]), flush=True)

        h_end = assert_safe(health_log)
        summary["max_hbm_c"] = max(h["max_hbm_c"] for h in health_log)
        summary["ras_clean"] = not any(h["ras_bad"] for h in health_log)
        out_json = ev_dir / f"c5-c7-{args.tag}-{args.mode}.json"
        out_json.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Saved {out_json}", flush=True)
    finally:
        print(f"Stopping {args.mode} server cooperatively...", flush=True)
        stop_server(proc)
        log_f.close()


if __name__ == "__main__":
    main()
