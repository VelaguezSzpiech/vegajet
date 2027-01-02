import json, os, socket, subprocess, sys, time
from pathlib import Path

out = Path(sys.argv[1])
sock = str((out / "bench.sock").resolve())
part = str((out / "recipe_d_16.vjlg").resolve())
vegajet = "/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vegajet"
pack = "$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d"

# Capture pre-run amd-smi JSON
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
    "VJ_DS41_VERIFY_MRI": "1",
    "VJ_DS41_DSPARK_MRI": "1",
    "VJ_DS41_DSPARK_MRI_ALL_RANKS": "1",
    "VJ_HOTSWAP_ALLOW_DYNAMIC_M": "1",
    "VJ_DS41_COMPACT_VERIFY_ARENA": "1",
    "VJ_DS41_TIGHT_ROUTER": "1",
})

cmd = [
    vegajet, "bench", pack,
    "--tp", "3", "--ctx", "4096", "--arena-gib", "30.2", "--raw", "-n", "1",
    "--serve-socket", sock, "--idle-timeout", "180",
    "--dump-logits", part,
]
server_log = open(out / "server.log", "w")
proc = subprocess.Popen(cmd, env=env, stdout=server_log, stderr=subprocess.STDOUT)

try:
    t0 = time.monotonic()
    while not os.path.exists(sock):
        if proc.poll() is not None:
            raise RuntimeError(f"vegajet exited early rc={proc.returncode}")
        if time.monotonic() - t0 > 240:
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
            print(f"[{tag}] ok={res.get('ok')} tok_s={res.get('tok_s')} n={res.get('n_gen')} sha={str(res.get('output_sha256',''))[:16]} dt={dt:.2f}s", flush=True)
            if not res.get("ok"):
                raise RuntimeError(f"RPC {tag} failed: {res}")
            return res

        # 1) 16-row KLD logits (exact run_fast_kld_suite.sh prompts!)
        kld_prompts = [
            "def square(x):\n    return x *", 'if __name__ == "',
            "SELECT COUNT(*) FROM users GROUP", "for i in range(3):\n    print(",
            "17 + 25 =", "The derivative of sin(x) is",
            "The next prime after 7 is", "A triangle has angles 50, 60 and",
            '{"enabled":true,"disabled":', '{"min":2,"max":5,"range":[2,',
            '[{"id":1},{"id":2},{"id":', '{"valid":false,"error":"missing key"',
            "A is taller than B. B is taller than C. Tallest:",
            "All cats are mammals. Milo is a cat. Milo is a",
            "Yesterday was Monday. Tomorrow is", "Red means stop; green means",
        ]
        for idx, pr in enumerate(kld_prompts):
            rpc(f"kld_{idx:02d}", prompt=pr, n=1, raw=True, dump_logits=True)
            time.sleep(0.2)

        # 2) Prose, Code, Repeat MTP with FULL MRI (3.5s thermal/DPM pacing between heavy runs)
        time.sleep(3.5)
        rpc("prose_64", prompt="Explain step by step how to find the eigenvalues and eigenvectors of a 3x3 real symmetric matrix, including the characteristic polynomial and orthogonality.", n=64, raw=True)
        time.sleep(3.5)
        rpc("code_64", prompt="```python\nclass LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n        self.cache = {}\n\n    def get(self, key: int) -> int:\n", n=64, raw=True)
        time.sleep(3.5)
        rpc("repeat_long_128", prompt=("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu " * 6).strip(), n=128, raw=True)

        # Clean shutdown
        try:
            cli.sendall((json.dumps({"cmd": "quit"}) + "\n").encode())
        except Exception:
            pass
finally:
    proc.wait(timeout=30)
    server_log.close()
    subprocess.run(["amd-smi", "metric", "-t", "-c", "-p", "--json"],
                   stdout=open(out / "amd-smi-post.json", "w"), stderr=subprocess.DEVNULL)
print("DONE run01_recipe_d_mri", flush=True)
