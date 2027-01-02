#!/usr/bin/env python3
"""Single-load Hot-VRAM Socket: W92_M1K0_TREE -> HOTSWAP_PMC_V2_M12 with 4s thermal pacing + Full MRI."""
import json, os, socket, sys, time

SOCK = sys.argv[1]
OVERLAY = "/srv/dev-bulk/vj-ds41-swarm/overlay_pmc_v2_m12"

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
    "P_REPEAT_64": "27c82d9f70bf1c10",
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

    _ = rpc(f, cmd="eval", prompt=P_RAW, raw_prompt=True, n=16, sweep=1, mri=False)
    time.sleep(4.0)

    def run_cfg(tag, hsaco_dir=None, include_long=True):
        print(f"\n================ {tag} ================", flush=True)
        first = True
        prompts = [
            ("P_RAW_64", P_RAW, 64),
            ("P_CODE_64", P_CODE, 64),
            ("P_REPEAT_64", P_REPEAT, 64),
        ]
        if include_long:
            prompts.append(("P_REPEAT_LONG_128", P_REPEAT_LONG, 128))
        for name, prompt, n in prompts:
            extra = {"hsaco_dir": hsaco_dir} if (first and hsaco_dir) else {}
            r = rpc(f, cmd="eval", prompt=prompt, raw_prompt=True, n=n, sweep=1, mri=False, **extra)
            if first and hsaco_dir:
                print(f"  [swapped] {r.get('swapped', [])}", flush=True)
            first = False
            sha16 = r["output_sha256"][:16]
            exp = REF_SHAS.get(name)
            parity = ("PASS" if sha16 == exp else f"FAIL(exp={exp})") if exp else "ref"
            print(f"  [TIMED] {name:18s} tok_s={r['tok_s']:6.2f} sha={sha16} [{parity}]", flush=True)
            time.sleep(4.0)

        print(f"  --- MRI ({tag}) ---", flush=True)
        for name, prompt, n in [
            ("P_RAW_64", P_RAW, 64),
            ("P_CODE_64", P_CODE, 64),
        ]:
            r = rpc(f, cmd="eval", prompt=prompt, raw_prompt=True, n=n, sweep=1, mri=True)
            sha16 = r["output_sha256"][:16]
            exp = REF_SHAS.get(name)
            parity = ("PASS" if sha16 == exp else f"FAIL(exp={exp})") if exp else "ref"
            print(f"  [MRI]   {name:18s} tok_s={r['tok_s']:6.2f} sha={sha16} [{parity}]", flush=True)
            time.sleep(4.0)

    run_cfg("W92_M1K0_TREE", hsaco_dir=None, include_long=True)
    run_cfg("HOTSWAP_PMC_V2_M12", hsaco_dir=OVERLAY, include_long=False)

    try:
        rpc(f, cmd="shutdown")
    except Exception:
        pass
