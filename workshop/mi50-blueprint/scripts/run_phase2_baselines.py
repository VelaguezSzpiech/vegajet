#!/usr/bin/env python3
"""Phase 2 2x MI50 (gfx906) pp2048 & tg128 baseline benchmark runner.

Runs real llama-bench (-p 2048 -n 128 -r 3) across Tier 1 engines with live
sysfs thermal/power telemetry and RAS/ECC error verification.
"""
import glob
import json
import os
import subprocess
import threading
import time
from datetime import datetime, timezone

BLUEPRINT = "$MNT/coding/projects/mi50-blueprint"
THEROCK = "$HOME/therock-7.12"
OUT_JSON = f"{BLUEPRINT}/benchmarks/tier1_2x_baseline.json"
RAW_LOG = f"{BLUEPRINT}/logs/phase2_benchmarks_raw.log"

CARDS = ["card1", "card2"]

MODELS = {
    "ornith122b-ad-d4": "$AI_MODELS/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf",
    "qwen38-27b-ud-q4_k_xl": "$AI_MODELS/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf",
    "flint-q8_0": "$MNT/ai-active/models/flint-q8/flint-Q8_0.gguf",
}

ENGINES = {
    "mx-llama-ruquant": {
        "bin": f"{BLUEPRINT}/engines/mx-llama-ruquant/build/bin/llama-bench",
        "fa_flag": ["-fa", "on"],
        "kv_flags": [],
        "kv_label": "f16",
    },
    "llama-qwen4exp-mtp": {
        "bin": f"{BLUEPRINT}/engines/llama-qwen4exp-mtp/build/bin/llama-bench",
        "fa_flag": ["-fa", "on"],
        "kv_flags": [],
        "kv_label": "f16",
    },
    "llama-turbo3": {
        "bin": f"{BLUEPRINT}/engines/llama-turbo3/llama-cpp-gfx906-turbo/build/bin/llama-bench",
        "fa_flag": ["-fa", "1"],
        "kv_flags": ["-ctk", "turbo3", "-ctv", "turbo3"],
        "kv_label": "turbo3",
    },
}

MATRIX = [
    ("mx-llama-ruquant", "ornith122b-ad-d4"),
    ("mx-llama-ruquant", "qwen38-27b-ud-q4_k_xl"),
    ("mx-llama-ruquant", "flint-q8_0"),
    ("llama-qwen4exp-mtp", "qwen38-27b-ud-q4_k_xl"),
    ("llama-qwen4exp-mtp", "ornith122b-ad-d4"),
    ("llama-turbo3", "qwen38-27b-ud-q4_k_xl"),
    ("llama-turbo3", "ornith122b-ad-d4"),
    ("llama-turbo3", "flint-q8_0"),
]


def read_int(path):
    try:
        with open(path, "r") as f:
            return int(f.read().strip())
    except Exception:
        return None


def sample_gpu(card):
    hwmons = glob.glob(f"/sys/class/drm/{card}/device/hwmon/hwmon*")
    res = {"edge_c": None, "junction_c": None, "mem_c": None, "power_w": None, "power_cap_w": None}
    if not hwmons:
        return res
    h = hwmons[0]
    for i in (1, 2, 3):
        lbl_p = f"{h}/temp{i}_label"
        inp_p = f"{h}/temp{i}_input"
        if os.path.exists(lbl_p) and os.path.exists(inp_p):
            lbl = open(lbl_p).read().strip()
            val = read_int(inp_p)
            if val is not None:
                c_val = round(val / 1000.0, 1)
                if lbl == "edge":
                    res["edge_c"] = c_val
                elif lbl == "junction":
                    res["junction_c"] = c_val
                elif lbl == "mem":
                    res["mem_c"] = c_val
    for pfile in ("power1_input", "power1_average"):
        p = f"{h}/{pfile}"
        if os.path.exists(p):
            v = read_int(p)
            if v is not None:
                res["power_w"] = round(v / 1e6, 1)
                break
    cap = read_int(f"{h}/power1_cap")
    if cap is not None:
        res["power_cap_w"] = round(cap / 1e6, 1)
    return res


def read_ras():
    out = {}
    for card in CARDS:
        ras_dir = f"/sys/class/drm/{card}/device/ras"
        card_ras = {}
        for fn in ("umc_err_count", "gfx_err_count", "sdma_err_count", "mmhub_err_count", "pcie_bif_err_count", "hdp_err_count"):
            p = f"{ras_dir}/{fn}"
            if os.path.exists(p):
                txt = open(p).read().strip()
                parsed = {}
                for line in txt.splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        parsed[k.strip()] = int(v.strip())
                card_ras[fn] = parsed
        out[card] = card_ras
    return out


class TelemetryMonitor:
    def __init__(self):
        self._stop = threading.Event()
        self.peaks = {
            c: {"edge_c": 0.0, "junction_c": 0.0, "mem_c": 0.0, "power_w": 0.0, "power_cap_w": None}
            for c in CARDS
        }
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join(timeout=2.0)
        return self.peaks

    def _run(self):
        while not self._stop.is_set():
            for c in CARDS:
                s = sample_gpu(c)
                pk = self.peaks[c]
                for k in ("edge_c", "junction_c", "mem_c", "power_w"):
                    if s[k] is not None and s[k] > pk[k]:
                        pk[k] = s[k]
                if s["power_cap_w"] is not None:
                    pk["power_cap_w"] = s["power_cap_w"]
            self._stop.wait(0.5)


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    os.makedirs(os.path.dirname(RAW_LOG), exist_ok=True)

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{THEROCK}/lib:{THEROCK}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["HIP_VISIBLE_DEVICES"] = "0,1"
    env["GGML_HIP_NO_VMM"] = "1"

    ras_before = read_ras()
    results = []
    global_peaks = {
        c: {"edge_c": 0.0, "junction_c": 0.0, "mem_c": 0.0, "power_w": 0.0, "power_cap_w": None}
        for c in CARDS
    }

    with open(RAW_LOG, "w") as logf:
        logf.write(f"=== Phase 2 2x MI50 Baselines ({datetime.now(timezone.utc).isoformat()}) ===\n")

        for eng_name, model_name in MATRIX:
            eng = ENGINES[eng_name]
            mpath = MODELS[model_name]
            if not os.path.exists(mpath):
                results.append({"engine": eng_name, "model": model_name, "status": "missing_model"})
                continue

            cmd = [
                eng["bin"],
                "-m", mpath,
                "-ngl", "999",
                "-sm", "layer",
                "-ts", "1/1",
                *eng["fa_flag"],
                *eng["kv_flags"],
                "-p", "2048",
                "-n", "128",
                "-r", "3",
                "-o", "json",
            ]
            hdr = f"\n--- RUN engine={eng_name} model={model_name} kv={eng['kv_label']} ---\nCMD: {' '.join(cmd)}\n"
            print(hdr, flush=True)
            logf.write(hdr)
            logf.flush()

            mon = TelemetryMonitor()
            mon.start()
            t0 = time.monotonic()
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
            elapsed = round(time.monotonic() - t0, 2)
            peaks = mon.stop()

            for c in CARDS:
                for k in ("edge_c", "junction_c", "mem_c", "power_w"):
                    if peaks[c][k] > global_peaks[c][k]:
                        global_peaks[c][k] = peaks[c][k]
                if peaks[c]["power_cap_w"] is not None:
                    global_peaks[c]["power_cap_w"] = peaks[c]["power_cap_w"]

            logf.write(f"RC={proc.returncode} elapsed={elapsed}s peaks={json.dumps(peaks)}\n")
            logf.write("STDOUT:\n" + proc.stdout + "\n")
            logf.write("STDERR:\n" + proc.stderr[-2000:] + "\n")
            logf.flush()

            entry = {
                "engine": eng_name,
                "model": model_name,
                "model_path": mpath,
                "model_size_gib": round(os.path.getsize(mpath) / (1024 ** 3), 2),
                "kv_cache": eng["kv_label"],
                "split_mode": "layer",
                "tensor_split": "1/1",
                "flash_attn": True,
                "repetitions": 3,
                "elapsed_s": elapsed,
                "telemetry_peaks": peaks,
            }

            if proc.returncode == 0 and proc.stdout.strip():
                try:
                    rows = json.loads(proc.stdout)
                    pp_row = next((r for r in rows if r.get("n_prompt") == 2048 and r.get("n_gen") == 0), None)
                    tg_row = next((r for r in rows if r.get("n_prompt") == 0 and r.get("n_gen") == 128), None)
                    entry["status"] = "ok"
                    if pp_row:
                        entry["pp2048_tok_s"] = round(pp_row["avg_ts"], 2)
                        entry["pp2048_stddev"] = round(pp_row["stddev_ts"], 2)
                        entry["model_type"] = pp_row.get("model_type")
                        entry["n_params"] = pp_row.get("model_n_params")
                    if tg_row:
                        entry["tg128_tok_s"] = round(tg_row["avg_ts"], 2)
                        entry["tg128_stddev"] = round(tg_row["stddev_ts"], 2)
                    print(
                        f"OK: {eng_name} / {model_name} ({eng['kv_label']}): "
                        f"pp2048={entry.get('pp2048_tok_s')} tok/s, tg128={entry.get('tg128_tok_s')} tok/s, "
                        f"peak TMem={max(peaks[c]['mem_c'] for c in CARDS)}C, "
                        f"peak P={max(peaks[c]['power_w'] for c in CARDS)}W",
                        flush=True,
                    )
                except Exception as e:
                    entry["status"] = "parse_error"
                    entry["error"] = str(e)
            else:
                entry["status"] = "unsupported_or_failed"
                entry["returncode"] = proc.returncode
                err_lines = [l for l in proc.stderr.splitlines() if l.strip()]
                entry["error_tail"] = "\n".join(err_lines[-8:])
                print(f"FAIL/UNSUPPORTED (rc={proc.returncode}): {eng_name} / {model_name}: {entry['error_tail'][:200]}", flush=True)

            results.append(entry)

    ras_after = read_ras()
    rocm_ras = subprocess.run(["rocm-smi", "--showrasinfo", "all"], capture_output=True, text=True).stdout
    rocm_pids = subprocess.run(["rocm-smi", "--showpids"], capture_output=True, text=True).stdout

    zero_ecc = True
    for c in CARDS:
        for blk, counts in ras_after[c].items():
            for k, v in counts.items():
                if v != 0:
                    zero_ecc = False

    max_tmem = max(global_peaks[c]["mem_c"] for c in CARDS)
    max_tjunc = max(global_peaks[c]["junction_c"] for c in CARDS)
    max_power = max(global_peaks[c]["power_w"] for c in CARDS)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "gpu_count": 2,
            "gpu_model": "AMD Instinct MI50 32GB (gfx906 / Vega 20)",
            "hip_visible_devices": "0,1",
            "usable_vram_gib": 62.5,
            "vbios": "113-D1631711-100",
            "power_cap_w": 150.0,
            "runtime": "TheRock 7.12 rootless ($HOME/therock-7.12)",
            "ggml_hip_no_vmm": 1,
        },
        "summary": {
            "runs_total": len(results),
            "runs_ok": sum(1 for r in results if r["status"] == "ok"),
            "peak_tmem_c": max_tmem,
            "tmem_under_70c": max_tmem < 70.0,
            "peak_tjunction_c": max_tjunc,
            "peak_power_w": max_power,
            "zero_ecc_errors": zero_ecc,
            "gpu_pids_after": "No KFD PIDs currently running" in rocm_pids,
        },
        "global_telemetry_peaks": global_peaks,
        "ras_before": ras_before,
        "ras_after": ras_after,
        "benchmarks": results,
    }

    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    with open(RAW_LOG, "a") as logf:
        logf.write("\n=== POST-BENCHMARK ROCM-SMI RAS ===\n" + rocm_ras + "\n")
        logf.write("\n=== POST-BENCHMARK ROCM-SMI PIDS ===\n" + rocm_pids + "\n")

    print("\n=== BENCHMARK SUITE COMPLETE ===", flush=True)
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
