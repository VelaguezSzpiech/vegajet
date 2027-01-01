#!/usr/bin/env python3
"""Thermal-safe single-load 40L Hot-VRAM benchmark for W87 stacked MTP wins."""
import json, os, socket, sys, time

SOCK = sys.argv[1]
MRI_DIR = "/srv/dev-bulk/vj-ds41-swarm/w87_ds_mri_walls/hsaco"
DSP_DIR = "/srv/dev-bulk/vj-ds41-swarm/w87_live_ab4/overlay_dsp"
ALL_DIR = "/srv/dev-bulk/vj-ds41-swarm/w87_live_ab4/overlay_all5"

P_RAW = (
    "Explain the mathematical intuition behind eigenvalue decomposition and why "
    "symmetric real matrices always have real eigenvalues and orthogonal eigenvectors."
)
P_CODE = (
    "Write a clean, header-only C++20 lock-free single-producer single-consumer "
    "ring buffer template class with power-of-two capacity, cache-line padding, "
    "and acquire-release atomics. Include try_push, try_pop, and size methods."
)
P_REPEAT = (
    'Repeat the following JSON schema verbatim 8 times with incrementing id 1..8:\n'
    '{"id": 1, "service": "vegajet-ds41", "status": "healthy", "cards": [0, 1, 2], '
    '"mode": "lossless-mtp", "arena_gib": 30.2}\n'
    '{"id": 2, "service": "vegajet-ds41", "status": "healthy", "cards": [0, 1, 2], '
    '"mode": "lossless-mtp", "arena_gib": 30.2}\n'
)
P_REPEAT_LONG = (
    "Continue this exact log sequence without commentary or stopping:\n"
    + "".join(f'[{i:03d}] service=vegajet-ds41-tp3 status=healthy arena_gib=30.2 cards=0,1,2 mode=lossless-mtp parity=exact\n' for i in range(1, 9))
    + "[009] service=vegajet-ds41-tp3 status=healthy arena_gib=30.2"
)

REF_SHAS = {
    "P_RAW_64": "bfe0ec3dc84ee03e",
    "P_CODE_64": "43986aab600467f4",
    "P_REPEAT_64": "b90d4da56bb698d8",
}

def rpc(f, **req):
    f.write(json.dumps(req).encode() + b"\n")
    f.flush()
    line = f.readline(1 << 20)
    if not line:
        raise RuntimeError("EOF from socket")
    r = json.loads(line)
    if not r.get("ok"):
        raise RuntimeError(f"RPC error: {r}")
    return r

def wait_ready():
    t0 = time.time()
    while time.time() - t0 < 300:
        if os.path.exists(SOCK):
            try:
                with socket.socket(socket.AF_UNIX) as s:
                    s.settimeout(5)
                    s.connect(SOCK)
                    f = s.makefile("rwb")
                    p = rpc(f, cmd="ping")
                    if p.get("loaded"):
                        print(f"[client] ready in {time.time()-t0:.1f}s: {p}", flush=True)
                        return
            except Exception:
                pass
        time.sleep(2)
    sys.exit("TIMEOUT waiting for socket")

wait_ready()

with socket.socket(socket.AF_UNIX) as s:
    s.settimeout(300)
    s.connect(SOCK)
    f = s.makefile("rwb")

    def eval_suite(tag, hsaco_dir=None, warmup=False, include_long=False):
        print(f"\n=== SUITE: {tag} ===", flush=True)
        res = {}
        first = True
        prompts = [
            ("P_RAW_64", P_RAW, 64),
            ("P_CODE_64", P_CODE, 64),
            ("P_REPEAT_64", P_REPEAT, 64),
        ]
        if include_long:
            prompts.append(("P_REPEAT_LONG_128", P_REPEAT_LONG, 128))
        for name, prompt, n in prompts:
            extra = {}
            if first and hsaco_dir:
                extra["hsaco_dir"] = hsaco_dir
            if warmup:
                r0 = rpc(f, cmd="eval", prompt=prompt, raw_prompt=True, n=n, sweep=1, **extra)
                if first and hsaco_dir:
                    print(f"  [swapped] {r0.get('swapped', [])}", flush=True)
                extra = {}
                first = False
                time.sleep(0.5)
            r = rpc(f, cmd="eval", prompt=prompt, raw_prompt=True, n=n, sweep=1, **extra)
            if first and hsaco_dir:
                print(f"  [swapped] {r.get('swapped', [])}", flush=True)
            first = False
            sha16 = r["output_sha256"][:16]
            exp = REF_SHAS.get(name)
            parity = ("PASS" if sha16 == exp else f"FAIL(exp={exp})") if exp else "ref"
            print(f"  {name:18s} tok_s={r['tok_s']:6.2f} sha={sha16} [{parity}]", flush=True)
            res[name] = (r["tok_s"], sha16, parity)
            time.sleep(1.0)
        time.sleep(2.5)
        return res

    # 1. Stacked flags baseline (compiled binary)
    b1 = eval_suite("STACKED_FLAGS", warmup=True)
    # 2. + DSpark 3 drop-in HSACOs (tile_q8_wave + markov_conf + ultra_v3)
    c_dsp = eval_suite("STACKED+DSPARK", hsaco_dir=DSP_DIR)
    # 3. + MR + CSA (all 5 drop-in HSACOs combined!)
    c_all = eval_suite("STACKED+ALL5", hsaco_dir=ALL_DIR, include_long=True)

    print("\n=== SUMMARY (tok/s) ===", flush=True)
    for k in ["P_RAW_64", "P_CODE_64", "P_REPEAT_64"]:
        print(f"  {k:12s}: FLAGS={b1[k][0]:6.2f} [{b1[k][2]}] | +DSP={c_dsp[k][0]:6.2f} [{c_dsp[k][2]}] | +ALL5={c_all[k][0]:6.2f} [{c_all[k][2]}]", flush=True)

    try:
        rpc(f, cmd="shutdown")
    except Exception:
        pass
