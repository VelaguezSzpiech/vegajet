#!/usr/bin/env python3
"""Thermal-safe single-load 40L Hot-VRAM A/B harness for W87 drop-in HSACOs."""
import json, os, socket, sys, time

SOCK = sys.argv[1]
MRI_DIR = "/srv/dev-bulk/vj-ds41-swarm/w87_ds_mri_walls/hsaco"
DSP_DIR = "/srv/dev-bulk/vj-ds41-swarm/w87_ds_dspark_opt/hsaco"
ALL_DIR = "/srv/dev-bulk/vj-ds41-swarm/w87_live_ab2/dropin_all"
ORIG_DIR = "/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco"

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

    def eval_suite(tag, swap_one=None, hsaco_dir=None, warmup=False):
        print(f"\n=== SUITE: {tag} ===", flush=True)
        res = {}
        first = True
        for name, prompt, n in [
            ("P_RAW_64", P_RAW, 64),
            ("P_CODE_64", P_CODE, 64),
            ("P_REPEAT_64", P_REPEAT, 64),
        ]:
            extra = {}
            if first:
                if swap_one:
                    extra["swap_one"] = swap_one
                if hsaco_dir:
                    extra["hsaco_dir"] = hsaco_dir
            if warmup:
                r0 = rpc(f, cmd="eval", prompt=prompt, raw_prompt=True, n=n, sweep=1, **extra)
                if first and (swap_one or hsaco_dir):
                    print(f"  [swapped] {r0.get('swapped', [])}", flush=True)
                extra = {}
                first = False
                time.sleep(0.5)
            r = rpc(f, cmd="eval", prompt=prompt, raw_prompt=True, n=n, sweep=1, **extra)
            if first and (swap_one or hsaco_dir):
                print(f"  [swapped] {r.get('swapped', [])}", flush=True)
            first = False
            sha16 = r["output_sha256"][:16]
            exp = REF_SHAS.get(name)
            parity = ("PASS" if sha16 == exp else f"FAIL(exp={exp})") if exp else "ref"
            print(f"  {name:14s} tok_s={r['tok_s']:6.2f} sha={sha16} [{parity}]", flush=True)
            res[name] = (r["tok_s"], sha16, parity)
            time.sleep(0.8)
        time.sleep(2.0)
        return res

    b1 = eval_suite("BASE_1", warmup=True)
    c_mr = eval_suite("CAND_MR", swap_one={"module": "vj_ds41_verify_macro_router", "path": f"{MRI_DIR}/vj_ds41_verify_macro_router.hsaco"})
    rpc(f, cmd="eval", prompt=P_RAW, raw_prompt=True, n=4, sweep=1,
        swap_one={"module": "vj_ds41_verify_macro_router", "path": f"{ORIG_DIR}/vj_ds41_verify_macro_router.hsaco"})
    c_csa = eval_suite("CAND_CSA", swap_one={"module": "vj_ds41_verify_csa_splitkv_m", "path": f"{MRI_DIR}/vj_ds41_verify_csa_splitkv_m.hsaco"})
    rpc(f, cmd="eval", prompt=P_RAW, raw_prompt=True, n=4, sweep=1,
        swap_one={"module": "vj_ds41_verify_csa_splitkv_m", "path": f"{ORIG_DIR}/vj_ds41_verify_csa_splitkv_m.hsaco"})
    c_dsp = eval_suite("CAND_DSPARK", hsaco_dir=DSP_DIR)
    c_all = eval_suite("CAND_ALL5", hsaco_dir=ALL_DIR)
    b2 = eval_suite("BASE_2", hsaco_dir=ORIG_DIR)

    print("\n=== SUMMARY (tok/s) ===", flush=True)
    for k in ["P_RAW_64", "P_CODE_64", "P_REPEAT_64"]:
        print(f"  {k:12s}: BASE1={b1[k][0]:6.2f} | MR={c_mr[k][0]:6.2f} | CSA={c_csa[k][0]:6.2f} | DSP={c_dsp[k][0]:6.2f} | ALL5={c_all[k][0]:6.2f} | BASE2={b2[k][0]:6.2f}", flush=True)

    try:
        rpc(f, cmd="shutdown")
    except Exception:
        pass
