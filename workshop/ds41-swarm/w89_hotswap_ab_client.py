#!/usr/bin/env python3
"""Single-load 4-config Hot-VRAM Socket A/B: BASE -> HOTSWAP_PMC -> HOTSWAP_PMC_DH -> FLANK_BASE."""
import json, os, socket, sys, time

SOCK = sys.argv[1]
BASE_HSACO = "/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco"
OVERLAY_PMC = "/srv/dev-bulk/vj-ds41-swarm/overlay_pmc"
OVERLAY_PMC_DH = "/srv/dev-bulk/vj-ds41-swarm/overlay_pmc_dh"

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
                    break
        except Exception:
            pass
    time.sleep(2)
else:
    sys.exit("TIMEOUT waiting for socket")

with socket.socket(socket.AF_UNIX) as s:
    s.settimeout(300)
    s.connect(SOCK)
    f = s.makefile("rwb")

    # Warmup 16 tokens once
    _ = rpc(f, cmd="eval", prompt=P_RAW, raw_prompt=True, n=16, sweep=1, mri=False)
    time.sleep(1.5)

    def run_config(tag, hsaco_dir=None, do_mri=True):
        print(f"\n================ CONFIG: {tag} ================", flush=True)
        first = True
        for name, prompt, n in [
            ("P_RAW_64", P_RAW, 64),
            ("P_CODE_64", P_CODE, 64),
            ("P_REPEAT_64", P_REPEAT, 64),
        ]:
            extra = {}
            if first and hsaco_dir:
                extra["hsaco_dir"] = hsaco_dir
            r = rpc(f, cmd="eval", prompt=prompt, raw_prompt=True, n=n, sweep=1, mri=False, **extra)
            if first and hsaco_dir:
                print(f"  [swapped] {r.get('swapped', [])}", flush=True)
            first = False
            sha16 = r["output_sha256"][:16]
            exp = REF_SHAS.get(name)
            parity = ("PASS" if sha16 == exp else f"FAIL(exp={exp})") if exp else "ref"
            print(f"  [TIMED] {name:14s} tok_s={r['tok_s']:6.2f} sha={sha16} [{parity}]", flush=True)
            time.sleep(1.5)

        if do_mri:
            print(f"  --- MRI_DUMP ({tag}) ---", flush=True)
            for name, prompt, n in [
                ("P_RAW_64", P_RAW, 64),
                ("P_CODE_64", P_CODE, 64),
            ]:
                r = rpc(f, cmd="eval", prompt=prompt, raw_prompt=True, n=n, sweep=1, mri=True)
                sha16 = r["output_sha256"][:16]
                exp = REF_SHAS.get(name)
                parity = ("PASS" if sha16 == exp else f"FAIL(exp={exp})") if exp else "ref"
                print(f"  [MRI]   {name:14s} tok_s={r['tok_s']:6.2f} sha={sha16} [{parity}]", flush=True)
                time.sleep(1.5)
        time.sleep(2.5)

    run_config("BASE_DYN_M6", hsaco_dir=None, do_mri=True)
    run_config("HOTSWAP_PMC", hsaco_dir=OVERLAY_PMC, do_mri=True)
    run_config("HOTSWAP_PMC_DH", hsaco_dir=OVERLAY_PMC_DH, do_mri=True)
    run_config("FLANK_BASE_M6", hsaco_dir=BASE_HSACO, do_mri=False)

    try:
        rpc(f, cmd="shutdown")
    except Exception:
        pass
