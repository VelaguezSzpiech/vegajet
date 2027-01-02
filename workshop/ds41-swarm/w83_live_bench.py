#!/usr/bin/env python3
import json, os, re, socket, sys, time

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

def rpc(stream, **req):
    stream.write(json.dumps(req).encode() + b'\n')
    stream.flush()
    line = stream.readline(1 << 20)
    if not line:
        raise RuntimeError("EOF from socket")
    r = json.loads(line)
    if not r.get("ok"):
        raise RuntimeError(f"RPC error: {r}")
    return r

def parse_spec(lines):
    out = {}
    for s in lines:
        if "spec_cascade:" in s:
            for k in ("mean_accept", "verified", "accepted"):
                m = re.search(rf"\b{k}=([0-9.]+)", s)
                if m: out[k] = m.group(1)
        if "spec_prof:" in s:
            for k in ("verify", "steps"):
                m = re.search(rf"\b{k}=([0-9.]+)", s)
                if m: out["spec_" + k] = m.group(1)
        if "dspark_prof:" in s:
            for k in ("total", "submissions", "mean_conf", "mean_surv", "truncated", "build_stage"):
                m = re.search(rf"\b{k}=([0-9.]+)", s)
                if m: out["ds_" + k] = m.group(1)
    return out

# Wait for socket up to 300s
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

    def run_one(label, prompt, p_min, n=64, mri=False):
        r = rpc(f, cmd="eval", prompt=prompt, raw_prompt=True, n=n, sweep=1, mri=mri, dspark_p_min=p_min)
        sp = parse_spec(r.get("spec_lines", []))
        ds_tot = float(sp.get("ds_total", "0"))
        ds_sub = int(float(sp.get("ds_submissions", "1")))
        ds_per = ds_tot / max(1, ds_sub)
        ver_tot = float(sp.get("spec_verify", "0"))
        ver_st = int(float(sp.get("spec_steps", "1")))
        ver_per = ver_tot / max(1, ver_st)
        print(
            f"{label:18s} p_min={p_min:.2f} tok_s={r['tok_s']:6.2f} "
            f"E={sp.get('mean_accept','?')} ver_ms/st={ver_per:5.2f} "
            f"ds_ms/sub={ds_per:5.3f} build_st={sp.get('ds_build_stage','?')} "
            f"trunc={sp.get('ds_truncated','?')} surv={sp.get('ds_mean_surv','?')} "
            f"sha={r['output_sha256'][:16]}",
            flush=True
        )
        return r

    # 1. Warmup P_RAW (loads Engram into LRU)
    run_one("P_RAW_COLD", P_RAW, 0.20, n=64)
    # 2. Warm p_min sweep on P_RAW
    shas = set()
    for p in (0.0, 0.10, 0.15, 0.20):
        r = run_one(f"P_RAW_WARM_{p:.2f}", P_RAW, p, n=64)
        shas.add(r["output_sha256"])
    print(f"P_RAW_SWEEP_PARITY: unique_hashes={len(shas)} {'PASS' if len(shas)==1 else 'FAIL'}", flush=True)

    # 3. P_CODE cold + warm (0.0 and 0.15)
    run_one("P_CODE_COLD", P_CODE, 0.15, n=64)
    c0 = run_one("P_CODE_WARM_0.00", P_CODE, 0.0, n=64)
    c1 = run_one("P_CODE_WARM_0.15", P_CODE, 0.15, n=64)
    print(f"P_CODE_PARITY: {'PASS' if c0['output_sha256']==c1['output_sha256'] else 'FAIL'}", flush=True)

    # 4. P_REPEAT cold + warm
    run_one("P_REPEAT_COLD", P_REPEAT, 0.15, n=64)
    run_one("P_REPEAT_WARM", P_REPEAT, 0.15, n=64)

    # 5. Shutdown cleanly
    try:
        rpc(f, cmd="shutdown")
    except Exception:
        pass
