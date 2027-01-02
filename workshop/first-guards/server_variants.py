"""Short decode diagnosis: start llama-server per variant, one 300-token generation, record tg, stop.
Each variant loads the card for ~10 s only. Requires a fresh guard heartbeat and no TRIPPED.
  E:\\LocalAI\\mi50\\venv\\Scripts\\python.exe E:\\LocalAI\\mi50\\server_variants.py
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

BIN = os.environ.get("LLAMA_BIN", r"E:\LocalAI\mi50\src\build-both\bin\llama-server.exe")
MODEL = r"D:\LocalAI\models\Ornith-1.5-35B-A3B-Abliterated-TIEL_Calibrated-MTPv2-21G-ICE.gguf"
G = r"E:\LocalAI\mi50\guard"
BASE = ["-m", MODEL, "-dev", "Vulkan1", "-ngl", "999", "--host", "127.0.0.1", "--port", "18110", "--jinja", "-np", "1"]
MTP = ["-c", "65536", "-fa", "off", "--spec-type", "draft-mtp"]
SETS = {
    "fa": {
        "c8k fa": ["-c", "8192", "-fa", "on"],
        "c64k fa": ["-c", "65536", "-fa", "on"],
        "c64k fa q8kv": ["-c", "65536", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"],
        "c64k no-fa": ["-c", "65536", "-fa", "off"],
        "c64k fa no-think": ["-c", "65536", "-fa", "on", "--reasoning-budget", "0"],
    },
    "mtp": {
        "mtp n2 q4kv": MTP + ["--spec-draft-n-max", "2", "--spec-draft-type-k", "q4_0", "--spec-draft-type-v", "q4_0"],
        "mtp n2 f16kv": MTP + ["--spec-draft-n-max", "2"],
        "mtp n1 f16kv": MTP + ["--spec-draft-n-max", "1"],
        "mtp n2 no-bsamp": MTP + ["--spec-draft-n-max", "2", "--no-spec-draft-backend-sampling"],
    },
}
# Native Windows HIP (gfx906, HIP 5.7) backend: run with LLAMA_BIN=E:\LocalAI\mi50\src\bin-hip\llama-server.exe
SETS["hip"] = {
    "hip c64k fa": ["-dev", "ROCm0", "-c", "65536", "-fa", "on"],
    "hip c64k no-fa": ["-dev", "ROCm0", "-c", "65536", "-fa", "off"],
    "hip c8k fa": ["-dev", "ROCm0", "-c", "8192", "-fa", "on"],
}
# Control: same build, 3070 + CPU experts (production Ornith 'Fast' layout); -dev later on the line overrides BASE.
SETS["cuda"] = {
    "cuda no-mtp": ["-dev", "CUDA0", "-ncmoe", "40", "-c", "16384", "-fa", "on"],
    "cuda mtp n2": ["-dev", "CUDA0", "-ncmoe", "40", "-c", "16384", "-fa", "on", "--spec-type", "draft-mtp",
                    "--spec-draft-n-max", "2", "--spec-draft-type-k", "q4_0", "--spec-draft-type-v", "q4_0"],
}
# Ripple-65B dense on MI50 + 3070 (LLAMA_BIN=...\bin-hip2\llama-server.exe). Later -m/-ngl override BASE.
# 3070 kept <= ~6 GiB: Windows CUDA silently spills to sysmem above that (1.6 t/s when it did).
RIPPLE = ["-m", r"D:\LocalAI\models\Ripple-65B-Preview-AD-IQ4_XS.gguf", "-dev", "ROCm0,CUDA0", "-sm", "layer",
          "-c", "65536", "-fa", "on", "--fit", "off"]
SETS["ripple"] = {
    "A ngl77 kv-q8": RIPPLE + ["-ngl", "77", "-ts", "67,10", "-ctk", "q8_0", "-ctv", "q8_0"],
    "B full kv-q4": RIPPLE + ["-ngl", "999", "-ts", "68,12", "-ctk", "q4_0", "-ctv", "q4_0"],
}
# Ornith-1.5-122B (MoE, 48 layers x 0.84 GiB experts) hybrid MI50 / 3070 / CPU experts.
O122 = ["-m", r"D:\LocalAI\models\Ornith-1.5-122B-UD-IQ3_XXS.gguf", "-c", "65536", "-fa", "on", "-ctk", "q8_0",
        "-ctv", "q8_0", "-t", "12", "--fit", "off"]
SETS["o122"] = {
    "mi50only ncmoe24 mmap": O122 + ["-dev", "ROCm0", "-ncmoe", "24"],
    "mi50only ncmoe24 nommap": O122 + ["-dev", "ROCm0", "-ncmoe", "24", "--load-mode", "none"],
    "mi50+3070 ncmoe20 nommap": O122 + ["-dev", "ROCm0,CUDA0", "-sm", "layer", "-ts", "44,4", "-ncmoe", "20",
                                        "--load-mode", "none"],
}
VARIANTS = SETS[sys.argv[1] if len(sys.argv) > 1 else "fa"]
PROMPT = "Write a Python function that parses KEY=VALUE lines with quotes and comments, plus 3 pytest tests."


def guard_ok():
    hb = time.time() - float(open(os.path.join(G, "heartbeat")).read())
    return hb < 5 and not os.path.exists(os.path.join(G, "TRIPPED"))


def ask():
    req = urllib.request.Request("http://127.0.0.1:18110/v1/chat/completions", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 300,
                                                  "temperature": 0.0}).encode())
    return json.load(urllib.request.urlopen(req, timeout=600))["timings"]


for name, extra in VARIANTS.items():
    if not guard_ok():
        print("STOP: guard not healthy or TRIPPED")
        break
    p = subprocess.Popen([BIN] + BASE + extra, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen("http://127.0.0.1:18110/health", timeout=2)
                break
            except Exception:
                if p.poll() is not None:
                    raise RuntimeError(f"server exited rc={p.returncode}")
                time.sleep(1)
        t = ask()
        acc = f"  draft {t.get('draft_n_accepted')}/{t.get('draft_n')}" if t.get("draft_n") else ""
        print(f"{name:18} tg {t['predicted_per_second']:5.1f} t/s ({t['predicted_n']} tok)  pp {t['prompt_per_second']:6.1f} t/s{acc}", flush=True)
    except Exception as e:
        print(f"{name:18} FAILED: {e}", flush=True)
    finally:
        p.kill()
        p.wait()
        time.sleep(15)  # let the card idle between variants
