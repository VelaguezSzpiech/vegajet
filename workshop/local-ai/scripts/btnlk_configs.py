#!/usr/bin/env python3
"""Generate the bottleneck-table (d476e7) Strata serve configs from the proven Coder IQ1_M config.

One factor per family:
  storage   ple/native path ($MNT/d ntfs3, ext4 sdc2, $MNT/h ntfs3)
  ple-io    direct (engine default) | mmap | ram
  spec      MTP draft count 0..3
Depth: 4K uses --max-context 32768 --kv-resident 32768 (the G-MS-04 46.95 t/s arm).
       32K uses --max-context 32768 with the whole KV in VRAM (no --kv-resident).
"""
import copy, json, os, sys

ROOT = "$HOME/local-ai"
OUT = os.path.join(ROOT, "results/btnlk-configs")
BASE = json.load(open(os.path.join(ROOT, "strata-coder-kv32k.json")))
MOUNT_ENV = "STRATA_MODEL_MOUNT"

STORAGE = {
    "ntfsd": "$MNT/d/LocalAI/models/flash-next-coder",
    "ext4": "$MNT/ext4test/btnlk/models/coder",
    "satasd": "$MNT/h/btnlk/models/coder",
}


def model_args(d: str):
    """--native / --ple-gguf for this storage arm. The engram copy keeps the shard-2 name."""
    return [f"{d}/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf",
            f"{d}/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf"]


def build(name: str, storage="ntfsd", ple_io=None, spec=4, depth=4096,
          row_cache=None, model_name=None):
    cfg = copy.deepcopy(BASE)
    cfg["exe"] = os.path.join(ROOT, "scripts/btnlk-docker-wrapper.sh")
    a = cfg["args"]
    native, ple = model_args(STORAGE[storage])
    a[a.index("--native") + 1] = native
    a[a.index("--ple-gguf") + 1] = ple
    if depth == 4096:
        a[a.index("--max-context") + 1] = "32768"
        if "--kv-resident" not in a:
            a += ["--kv-resident", "32768"]
    else:
        a[a.index("--max-context") + 1] = str(depth)
        while "--kv-resident" in a:
            i = a.index("--kv-resident")
            del a[i:i + 2]
    a[a.index("--spec") + 1] = str(spec)
    if ple_io:
        a += ["--ple-io", ple_io]
    if row_cache is not None:
        a += ["--ple-row-cache", str(row_cache)]
    env = dict(cfg.get("env") or {}, STRATA_MEM="44g")   # keep the model's page cache inside the container cgroup
    if storage != "ntfsd":
        env[MOUNT_ENV] = STORAGE[storage]
    cfg["env"] = env
    cfg["model_name"] = model_name or f"qwen38-coder-{name}"
    cfg["log"] = f"$HOME/local-ai/results/btnlk-serve-{name}.log"
    path = os.path.join(OUT, f"{name}.json")
    json.dump(cfg, open(path, "w"), indent=2)
    print(path)


os.makedirs(OUT, exist_ok=True)
if __name__ == "__main__":
    # test 3 — storage path
    build("t3-ntfsd-4k")
    build("t3-ext4-4k", storage="ext4")
    build("t3-satasd-4k", storage="satasd")
    build("t3-ram-4k", ple_io="ram")
    # test 4 — rocprofv3 kernel count on the real engine
    build("t4-prof-4k")
    cfg_path = os.path.join(OUT, "t4-prof-4k.json")
    c = json.load(open(cfg_path))
    c["exe"] = os.path.join(ROOT, "scripts/btnlk-prof-wrapper.sh")
    c["model_name"] = "qwen38-coder-t4-prof-4k"
    c["log"] = "$HOME/local-ai/results/btnlk-serve-t4-prof-4k.log"
    c["env"] = dict(c.get("env") or {}, STRATA_PROFILE="1", STRATA_PROF_DIR="/tmp/btnlk-prof")
    json.dump(c, open(cfg_path, "w"), indent=2)
    print(cfg_path, "+ profile env")

    # test 4 host-route profile (same engine args as t3-ntfsd-4k, engine runs on the host under rocprofv3)
    build("t4-prof-host-4k")
    p2 = os.path.join(OUT, "t4-prof-host-4k.json")
    c = json.load(open(p2))
    c["exe"] = os.path.join(ROOT, "scripts/btnlk-host-prof-exe.sh")
    c["model_name"] = "qwen38-coder-t4-prof-host-4k"
    c["log"] = "$HOME/local-ai/results/btnlk-serve-t4-prof-host-4k.log"
    json.dump(c, open(p2, "w"), indent=2)
    print(p2, "+ host profiler exe")

    # test 6 — n-gram table placement
    build("t6-mmap-4k", ple_io="mmap")
    build("t6-norowcache-4k", row_cache=0)
    build("t6-mmap-norowcache-4k", ple_io="mmap", row_cache=0)
    # test 7 — MTP
    for n in (0, 1, 2, 3):
        build(f"t7-spec{n}-4k", spec=n)
        build(f"t7-spec{n}-32k", spec=n, depth=32768)
