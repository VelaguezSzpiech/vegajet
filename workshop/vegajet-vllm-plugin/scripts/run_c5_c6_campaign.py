#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Chronological A1 -> B -> A2 benchmark & C5 logprob/repeatability audit driver.

Runs inside a single supervised /usr/local/bin/gpuq + tools/rig_queue.sh window
to guarantee strict chronological order (A1 -> B -> A2) with identical hardware,
thermal, model, and server configuration.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import signal
import statistics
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

SHORT_PROMPT = "Explain how tensor parallelism splits an MLP layer across two GPUs in concise technical bullets."

MEDIUM_PROMPT = (
    "You are reviewing a systems architecture document for a dual-GPU inference server running "
    "a Mixture-of-Experts language model with quantized K-quant weights on AMD Vega20 GPUs. "
    + " ".join(
        f"Section {i}: Tensor parallelism partitions gate, up, and down projection matrices across "
        f"two PCIe Gen3 x16 devices, requiring one all-reduce per transformer block after the down "
        f"projection while keeping routing decisions synchronized across ranks."
        for i in range(1, 17)
    )
    + " Summarize the key bandwidth and synchronization tradeoffs in concise technical bullets."
)

NATURAL_PROMPT = "Write a short, clear explanation of how Mixture-of-Experts routing works during autoregressive decoding."

CSV_HEADER = [
    "tag", "arm", "workload", "trial", "warmup", "utc", "commit", "hsaco_sha",
    "model_sha", "tp", "device_set", "context", "prompt_tokens", "completion_tokens",
    "ignore_eos", "ttft_ms", "prefill_tok_s", "decode_ms_per_token", "decode_tok_s",
    "e2e_ms", "peak_vram_bytes", "hbm_max_c", "emitted_ids_sha12",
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
        ue = de = 0
        for line in ras_txt.splitlines():
            if line.startswith("ue:"):
                ue = int(line.split(":")[1].strip())
            elif line.startswith("de:"):
                de = int(line.split(":")[1].strip())
        if ue > 0 or de > 0:
            ras_bad = True
        max_hbm = max(max_hbm, hbm)
        cards[bdf] = {"hbm_c": hbm, "edge_c": edge, "vram_used": vram_used, "ue": ue, "de": de}
    return {
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "max_hbm_c": max_hbm,
        "ras_bad": ras_bad,
        "cards": cards,
    }


def assert_safe(health_log: list[dict]) -> dict:
    h = read_gpu_health()
    health_log.append(h)
    if h["max_hbm_c"] >= TMEM_STOP_C:
        raise RuntimeError(f"THERMAL HARD STOP: HBM {h['max_hbm_c']} C >= {TMEM_STOP_C} C")
    if h["ras_bad"]:
        raise RuntimeError(f"RAS HARD STOP: {h}")
    return h


def wait_ready(proc: subprocess.Popen, base: str, health_log: list[dict], timeout_s: float = 420.0) -> float:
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
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def run_corpus_with_logprobs(base_v1: str, model: str, health_log: list[dict]) -> list[dict]:
    out = []
    for item in CORPUS:
        assert_safe(health_log)
        payload = {
            "model": model,
            "messages": item["messages"],
            "max_tokens": item["max_tokens"],
            "temperature": 0.0,
            "seed": 12345,
            "logprobs": True,
            "top_logprobs": 5,
            "return_token_ids": True,
        }
        r = httpx.post(f"{base_v1}/chat/completions", json=payload, timeout=180.0)
        r.raise_for_status()
        data = r.json()
        ch = data["choices"][0]
        msg = ch["message"]
        lp_content = (ch.get("logprobs") or {}).get("content") or []
        compact_lp = []
        for tok_lp in lp_content:
            tops = tok_lp.get("top_logprobs") or []
            compact_lp.append({
                "token": tok_lp.get("token"),
                "logprob": round(float(tok_lp.get("logprob", 0.0)), 6),
                "top5": [
                    {"token": t.get("token"), "logprob": round(float(t.get("logprob", 0.0)), 6)}
                    for t in tops[:5]
                ],
                "margin_1_2": round(
                    float(tops[0]["logprob"]) - float(tops[1]["logprob"]), 6
                ) if len(tops) >= 2 else None,
            })
        out.append({
            "id": item["id"],
            "finish_reason": ch.get("finish_reason"),
            "token_ids": ch.get("token_ids"),
            "content": msg.get("content"),
            "reasoning": msg.get("reasoning") or msg.get("reasoning_content"),
            "usage": data.get("usage"),
            "logprobs": compact_lp,
        })
    return out


def stream_one_trial(
    base_v1: str,
    model: str,
    prompt: str,
    max_tokens: int,
    ignore_eos: bool,
    health_log: list[dict],
) -> dict:
    import hashlib

    assert_safe(health_log)
    t0 = time.perf_counter()
    first_t = None
    toks = 0
    last_usage = {}
    emitted_ids: list[int] = []
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "ignore_eos": ignore_eos,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    with httpx.stream("POST", f"{base_v1}/chat/completions", json=payload, timeout=180.0) as r:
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
    e2e_ms = (t1 - t0) * 1000.0
    peak_vram = max(
        c["vram_used"] for b, c in h_post["cards"].items() if b in ("<pci-0c>", "<pci-48>")
    )
    ids_sha = hashlib.sha256(json.dumps(emitted_ids).encode()).hexdigest()[:12]
    return {
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft_ms, 3),
        "prefill_tok_s": round(prefill_tok_s, 3),
        "decode_ms_per_token": round(decode_ms, 3),
        "decode_tok_s": round(decode_tok_s, 3),
        "e2e_ms": round(e2e_ms, 3),
        "peak_vram_bytes": peak_vram,
        "hbm_max_c": h_post["max_hbm_c"],
        "emitted_ids_sha12": ids_sha,
    }


def summarize_trials(rows: list[dict]) -> dict:
    meas = [r for r in rows if r["warmup"] == 0]
    dec = [float(r["decode_tok_s"]) for r in meas]
    ms_tok = [float(r["decode_ms_per_token"]) for r in meas]
    ttft = [float(r["ttft_ms"]) for r in meas]
    pref = [float(r["prefill_tok_s"]) for r in meas]
    e2e = [float(r["e2e_ms"]) for r in meas]
    vram = [int(r["peak_vram_bytes"]) for r in meas]
    dec_sorted = sorted(dec)
    e2e_sorted = sorted(e2e)
    n = len(meas)
    return {
        "n": n,
        "decode_tok_s_median": round(statistics.median(dec), 3),
        "decode_tok_s_mean": round(statistics.mean(dec), 3),
        "decode_tok_s_stdev": round(statistics.stdev(dec), 3) if n > 1 else 0.0,
        "decode_tok_s_min": round(dec_sorted[0], 3),
        "decode_tok_s_max": round(dec_sorted[-1], 3),
        "decode_ms_per_tok_median": round(statistics.median(ms_tok), 3),
        "ttft_ms_median": round(statistics.median(ttft), 3),
        "ttft_ms_p95": round(sorted(ttft)[min(n - 1, int(0.95 * n))], 3),
        "prefill_tok_s_median": round(statistics.median(pref), 3),
        "e2e_ms_median": round(statistics.median(e2e), 3),
        "e2e_ms_p95": round(e2e_sorted[min(n - 1, int(0.95 * n))], 3),
        "peak_vram_bytes": max(vram),
        "unique_output_hashes": len({r["emitted_ids_sha12"] for r in meas}),
    }


def run_arm(
    arm: str,
    enabled: bool,
    args: argparse.Namespace,
    meta: dict,
    csv_writer: csv.DictWriter,
    csv_file,
    with_corpus: bool,
) -> dict:
    venv = args.run_dir / "venv"
    log_dir = args.run_dir / "logs"
    ev_dir = args.run_dir / "evidence"
    log_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["VEGAJET_OP"] = "1" if enabled else "0"
    env["VEGAJET_DIAG"] = "0"
    env["VEGAJET_PROOF_LOG"] = ""
    if args.max_tokens_plugin is not None:
        env["VEGAJET_MAX_TOKENS"] = str(args.max_tokens_plugin)
    env.pop("CUDA_VISIBLE_DEVICES", None)

    server_log = log_dir / f"vllm-{args.tag}-{arm}.log"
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

    print(f"\n=== [{args.tag}] Launching {arm} (VEGAJET_OP={env['VEGAJET_OP']}, utc={dt.datetime.now(dt.timezone.utc).strftime('%H:%M:%SZ')}) ===", flush=True)
    log_f = open(server_log, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    base = f"http://127.0.0.1:{args.port}"
    base_v1 = f"{base}/v1"

    arm_result: dict = {"arm": arm, "enabled": enabled, "workloads": {}, "corpus": None}
    try:
        load_s = wait_ready(proc, base, health_log)
        arm_result["load_s"] = load_s
        print(f"  READY in {load_s}s", flush=True)

        if with_corpus:
            c1 = run_corpus_with_logprobs(base_v1, "qwen4-35b", health_log)
            c2 = run_corpus_with_logprobs(base_v1, "qwen4-35b", health_log)
            rep_exact = sum(1 for a, b in zip(c1, c2) if a["token_ids"] == b["token_ids"])
            print(f"  [{arm}] Corpus repeatability: {rep_exact}/{len(c1)} exact token-ID match", flush=True)
            (ev_dir / f"corpus-{args.tag}-{arm}-r1.json").write_text(json.dumps(c1, indent=2) + "\n")
            (ev_dir / f"corpus-{args.tag}-{arm}-r2.json").write_text(json.dumps(c2, indent=2) + "\n")
            arm_result["corpus"] = {"repeatability_exact": rep_exact, "total": len(c1)}

        workloads = [
            ("short_fixed64", SHORT_PROMPT, 64, True, 2, args.trials),
            ("medium_fixed64", MEDIUM_PROMPT, 64, True, 1, args.trials),
            ("natural_96", NATURAL_PROMPT, 96, False, 1, max(4, args.trials // 2)),
        ]
        for wl_name, prompt, max_toks, ign_eos, n_warm, n_meas in workloads:
            wl_rows = []
            for idx in range(n_warm + n_meas):
                is_warm = 1 if idx < n_warm else 0
                res = stream_one_trial(base_v1, "qwen4-35b", prompt, max_toks, ign_eos, health_log)
                row = {
                    "tag": args.tag,
                    "arm": arm,
                    "workload": wl_name,
                    "trial": idx,
                    "warmup": is_warm,
                    "utc": res["utc"],
                    "commit": meta["commit"],
                    "hsaco_sha": meta["hsaco_sha"],
                    "model_sha": meta["model_sha"],
                    "tp": 2,
                    "device_set": "0,2",
                    "context": 8192,
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "ignore_eos": int(ign_eos),
                    "ttft_ms": res["ttft_ms"],
                    "prefill_tok_s": res["prefill_tok_s"],
                    "decode_ms_per_token": res["decode_ms_per_token"],
                    "decode_tok_s": res["decode_tok_s"],
                    "e2e_ms": res["e2e_ms"],
                    "peak_vram_bytes": res["peak_vram_bytes"],
                    "hbm_max_c": res["hbm_max_c"],
                    "emitted_ids_sha12": res["emitted_ids_sha12"],
                }
                csv_writer.writerow(row)
                csv_file.flush()
                wl_rows.append(row)
                time.sleep(0.5)
            summ = summarize_trials(wl_rows)
            arm_result["workloads"][wl_name] = summ
            print(
                f"  [{arm} {wl_name}] n={summ['n']} decode={summ['decode_tok_s_median']:.3f} tok/s "
                f"(±{summ['decode_tok_s_stdev']:.3f}, {summ['decode_ms_per_tok_median']:.3f} ms/tok) "
                f"ttft={summ['ttft_ms_median']:.1f}ms p95_e2e={summ['e2e_ms_p95']:.1f}ms "
                f"hashes={summ['unique_output_hashes']}",
                flush=True,
            )

        # Also measure 4-way concurrent fixed-64 decode throughput (exercises M=4 HIP graphs!)
        import concurrent.futures
        c4_agg_tps = []
        for idx in range(1 + 5):
            assert_safe(health_log)
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(stream_one_trial, base_v1, "qwen4-35b", SHORT_PROMPT, 64, True, health_log)
                    for _ in range(4)
                ]
                res_list = [f.result() for f in futs]
            t1 = time.perf_counter()
            total_comp = sum(r["completion_tokens"] for r in res_list)
            agg_tps = total_comp / max(1e-6, t1 - t0)
            if idx > 0:
                c4_agg_tps.append(agg_tps)
            time.sleep(0.5)
        arm_result["workloads"]["concurrent4_fixed64"] = {
            "n": len(c4_agg_tps),
            "decode_tok_s_median": round(statistics.median(c4_agg_tps), 3),
            "decode_tok_s_stdev": round(statistics.stdev(c4_agg_tps), 3) if len(c4_agg_tps) > 1 else 0.0,
            "raw_agg_tok_s": [round(x, 3) for x in c4_agg_tps],
        }
        print(
            f"  [{arm} concurrent4_fixed64] n={len(c4_agg_tps)} agg_throughput={statistics.median(c4_agg_tps):.3f} tok/s "
            f"(±{statistics.stdev(c4_agg_tps):.3f})",
            flush=True,
        )

        (ev_dir / f"health-{args.tag}-{arm}.json").write_text(json.dumps(health_log, indent=2) + "\n")
        return arm_result
    finally:
        print(f"  Stopping {arm} cooperatively...", flush=True)
        stop_server(proc)
        log_f.close()
        time.sleep(4.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="Campaign tag, e.g. baseline or opt_final")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--with-corpus", action="store_true")
    ap.add_argument("--max-tokens-plugin", type=int, default=None)
    ap.add_argument("--run-dir", type=Path, default=Path("/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z"))
    ap.add_argument("--proj-dir", type=Path, default=Path("/srv/dev/projects/vegajet-vllm-plugin"))
    ap.add_argument("--model-file", type=Path, default=Path("/srv/ai/models/qwen/qwen4-35b-a3b/unsloth/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"))
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    commit_sha = subprocess.check_output(["git", "-C", str(args.proj_dir), "rev-parse", "HEAD"], text=True).strip()
    manifest = json.loads((args.proj_dir / "src/vegajet_vllm_plugin/artifacts/hsaco_manifest.json").read_text())
    fixture = json.loads((args.run_dir / "fixtures/fixture.json").read_text())
    meta = {
        "commit": commit_sha[:12],
        "hsaco_sha": manifest["hsaco_sha256"][:16],
        "model_sha": fixture["shards"][0]["header_1mib_sha256"][:16],
    }

    def run_arm_with_retry(arm_name: str, enabled: bool, with_corpus: bool) -> dict:
        for attempt in range(1, 3):
            try:
                return run_arm(arm_name, enabled, args, meta, writer, csv_f, with_corpus=with_corpus)
            except Exception as exc:
                print(f"  [WARN] {arm_name} attempt {attempt} failed: {exc}", flush=True)
                if attempt == 2:
                    raise
                time.sleep(5.0)
        raise RuntimeError("unreachable")

    ev_dir = args.run_dir / "evidence"
    csv_path = ev_dir / f"bench-{args.tag}-chronological.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=CSV_HEADER)
        writer.writeheader()
        a1 = run_arm_with_retry("control_a1", False, with_corpus=args.with_corpus)
        b = run_arm_with_retry("plugin_b", True, with_corpus=args.with_corpus)
        a2 = run_arm_with_retry("control_a2", False, with_corpus=False)

    # Compute chronological A1/B/A2 comparison per workload
    comparisons = {}
    for wl in a1["workloads"]:
        d_a1 = a1["workloads"][wl]["decode_tok_s_median"]
        d_b = b["workloads"][wl]["decode_tok_s_median"]
        d_a2 = a2["workloads"][wl]["decode_tok_s_median"]
        drift_pct = abs(d_a2 - d_a1) / max(1e-6, min(d_a1, d_a2)) * 100.0
        gain_vs_a1 = (d_b - d_a1) / d_a1 * 100.0
        gain_vs_a2 = (d_b - d_a2) / d_a2 * 100.0
        gain_vs_ctrl_mean = (d_b - 0.5 * (d_a1 + d_a2)) / (0.5 * (d_a1 + d_a2)) * 100.0
        comparisons[wl] = {
            "a1_decode_tok_s": d_a1,
            "b_decode_tok_s": d_b,
            "a2_decode_tok_s": d_a2,
            "control_drift_pct": round(drift_pct, 3),
            "gain_vs_a1_pct": round(gain_vs_a1, 3),
            "gain_vs_a2_pct": round(gain_vs_a2, 3),
            "gain_vs_ctrl_mean_pct": round(gain_vs_ctrl_mean, 3),
        }

    summary = {
        "tag": args.tag,
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "order": ["control_a1", "plugin_b", "control_a2"],
        "meta": meta,
        "csv": str(csv_path),
        "arms": {"control_a1": a1, "plugin_b": b, "control_a2": a2},
        "comparisons": comparisons,
    }
    out_json = ev_dir / f"summary-{args.tag}-chronological.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== CHRONOLOGICAL A1/B/A2 SUMMARY ===", flush=True)
    print(json.dumps(comparisons, indent=2), flush=True)
    print(f"Saved {out_json} and {csv_path}", flush=True)


if __name__ == "__main__":
    main()
