import json, os, socket, subprocess, sys, time
from pathlib import Path

out = Path(sys.argv[1])
sock = str((out / "bench.sock").resolve())
vegajet = "/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vegajet"
pack = "$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d"

subprocess.run(["amd-smi", "metric", "-t", "-c", "-p", "--json"],
               stdout=open(out / "amd-smi-pre.json", "w"), stderr=subprocess.DEVNULL)

env = os.environ.copy()
env.update({
    "VJ_ALLOW_GPU": "1",
    "VEGAJET_VRAM_ARENA_GIB": "30.2",
    "VEGAJET_DSPARK_SHORTLIST": "/srv/dev-bulk/vj-ds41-swarm/repo/tests/data/dspark_shortlist_32k.bin",
    "VJ_DS41_DSPARK": "1",
    "VEGAJET_DS41_VERIFY": "12",
    "VEGAJET_SPEC_CASCADE": "1",
    "VEGAJET_PREFIX_CACHE_DECODE": "0",
    "VJ_DS41_COMPACT_VERIFY_ARENA": "1",
    "VJ_DS41_TIGHT_ROUTER": "1",
    "VJ_DS41_VERIFY_MRI": "1",
    "VJ_DS41_DSPARK_MRI": "1",
    "VJ_DS41_DSPARK_MRI_ALL_RANKS": "1",
    "VJ_HOTSWAP_ALLOW_DYNAMIC_M": "1",
})

# NO --dump-logits here so fast-head + LEAN_M2 + M2_ULTRA + full M=12 MTP stay 100% active!
cmd = [
    vegajet, "bench", pack,
    "--tp", "3", "--ctx", "4096", "--arena-gib", "30.2", "--raw", "-n", "1",
    "--serve-socket", sock, "--idle-timeout", "180",
]
server_log = open(out / "server.log", "w")
proc = subprocess.Popen(cmd, env=env, stdout=server_log, stderr=subprocess.STDOUT)

try:
    t0 = time.monotonic()
    while not os.path.exists(sock):
        if proc.poll() is not None:
            raise RuntimeError(f"vegajet exited early rc={proc.returncode}")
        if time.monotonic() - t0 > 300:
            raise RuntimeError("socket startup timeout")
        time.sleep(0.2)
    print(f"Loaded in {time.monotonic()-t0:.1f}s", flush=True)

    with socket.socket(socket.AF_UNIX) as cli:
        cli.settimeout(120)
        cli.connect(sock)
        f = cli.makefile("rb")
        def rpc(tag, **req):
            ts = time.monotonic()
            cli.sendall((json.dumps(req) + "\n").encode())
            line = f.readline()
            res = json.loads(line)
            dt = time.monotonic() - ts
            res["_tag"] = tag
            res["_wall_s"] = round(dt, 4)
            with open(out / "rpc_results.jsonl", "a") as rf:
                rf.write(json.dumps(res) + "\n")
            print(f"[{tag}] ok={res.get('ok')} tok_s={res.get('tok_s')} gen={res.get('completion_tokens', res.get('n_gen'))} wall_ms={res.get('wall_ms')} tmem={res.get('max_tmem_c')} sha={str(res.get('output_sha256',''))[:16]} dt={dt:.2f}s", flush=True)
            if not res.get("ok"):
                raise RuntimeError(f"RPC {tag} failed: {res}")
            return res

        # 1) Prose64 (MTP + FULL MRI)
        rpc("prose_64_mri", cmd="eval", prompt="Explain step by step how to find the eigenvalues and eigenvectors of a 3x3 real symmetric matrix, including the characteristic polynomial and orthogonality.", n=64, raw_prompt=True, sweep=1, mri=True)
        time.sleep(3.5)
        # 2) Prose64 (clean speed check, mri=False)
        rpc("prose_64_clean", cmd="eval", prompt="Explain step by step how to find the eigenvalues and eigenvectors of a 3x3 real symmetric matrix, including the characteristic polynomial and orthogonality.", n=64, raw_prompt=True, sweep=1)
        time.sleep(3.5)
        # 3) Code64 (MTP + FULL MRI)
        rpc("code_64_mri", cmd="eval", prompt="```python\nclass LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n        self.cache = {}\n\n    def get(self, key: int) -> int:\n", n=64, raw_prompt=True, sweep=1, mri=True)
        time.sleep(3.5)
        # 4) Code64 (clean)
        rpc("code_64_clean", cmd="eval", prompt="```python\nclass LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n        self.cache = {}\n\n    def get(self, key: int) -> int:\n", n=64, raw_prompt=True, sweep=1)
        time.sleep(3.5)
        # 5) Repeat LONG128 (MTP + FULL MRI)
        rpc("repeat_long_128_mri", cmd="eval", prompt=("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu " * 6).strip(), n=128, raw_prompt=True, sweep=1, mri=True)
        time.sleep(3.5)
        # 6) Repeat LONG128 (clean)
        rpc("repeat_long_128_clean", cmd="eval", prompt=("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu " * 6).strip(), n=128, raw_prompt=True, sweep=1)

        rpc("shutdown", cmd="shutdown")
finally:
    if proc.poll() is None:
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=30)
    server_log.close()
    subprocess.run(["amd-smi", "metric", "-t", "-c", "-p", "--json"],
                   stdout=open(out / "amd-smi-post.json", "w"), stderr=subprocess.DEVNULL)
print("DONE run02_recipe_d_mtp_mri", flush=True)
