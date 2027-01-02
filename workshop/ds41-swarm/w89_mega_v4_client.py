#!/usr/bin/env python3
"""Clean timed Hot-VRAM Socket eval for PMC + Opus Verify Mega-Fuse + DSpark-v4 + M=12."""
import json, os, socket, sys, time

SOCK = sys.argv[1]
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

    # Warmup 16 tokens once
    _ = rpc(f, cmd="eval", prompt=P_RAW, raw_prompt=True, n=16, sweep=1, mri=False)
    time.sleep(2.0)

    print("\n================ MEGA_FUSE + DSPARK_V4 + PMC + M=12 ================", flush=True)
    for name, prompt, n in [
        ("P_RAW_64", P_RAW, 64),
        ("P_CODE_64", P_CODE, 64),
        ("P_REPEAT_64", P_REPEAT, 64),
        ("P_REPEAT_LONG_128", P_REPEAT_LONG, 128),
    ]:
        r = rpc(f, cmd="eval", prompt=prompt, raw_prompt=True, n=n, sweep=1, mri=False)
        sha16 = r["output_sha256"][:16]
        exp = REF_SHAS.get(name)
        parity = ("PASS" if sha16 == exp else f"FAIL(exp={exp})") if exp else "ref"
        print(f"  [TIMED] {name:18s} tok_s={r['tok_s']:6.2f} sha={sha16} [{parity}]", flush=True)
        time.sleep(2.0)

    # Second pass for repeat confirmation
    print("\n--- PASS 2 (CONFIRM) ---", flush=True)
    for name, prompt, n in [
        ("P_RAW_64", P_RAW, 64),
        ("P_CODE_64", P_CODE, 64),
        ("P_REPEAT_64", P_REPEAT, 64),
    ]:
        r = rpc(f, cmd="eval", prompt=prompt, raw_prompt=True, n=n, sweep=1, mri=False)
        sha16 = r["output_sha256"][:16]
        exp = REF_SHAS.get(name)
        parity = ("PASS" if sha16 == exp else f"FAIL(exp={exp})") if exp else "ref"
        print(f"  [PASS2] {name:18s} tok_s={r['tok_s']:6.2f} sha={sha16} [{parity}]", flush=True)
        time.sleep(2.0)

    try:
        rpc(f, cmd="shutdown")
    except Exception:
        pass
