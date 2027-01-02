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

REF_SHAS = {
    "P_RAW": "bfe0ec3dc84ee03e",
    "P_CODE": "43986aab600467f4",
    "P_REPEAT": "b90d4da56bb698d8",
}

def rpc(stream, **req):
    stream.write(json.dumps(req).encode() + b"\n")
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
            for k in ("mean_accept", "verified", "accepted", "suffix_only", "raw_steps", "neural"):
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

    def run_one(label, prompt, ref_key=None, n=64, mri=False, p_min=None, dump_lines=False):
        req = dict(cmd="eval", prompt=prompt, raw_prompt=True, n=n, sweep=1, mri=mri)
        if p_min is not None:
            req["dspark_p_min"] = p_min
        r = rpc(f, **req)
        sp = parse_spec(r.get("spec_lines", []))
        ds_tot = float(sp.get("ds_total", "0"))
        ds_sub = int(float(sp.get("ds_submissions", "0")))
        ds_per = ds_tot / max(1, ds_sub) if ds_sub > 0 else 0.0
        ver_tot = float(sp.get("spec_verify", "0"))
        ver_st = int(float(sp.get("spec_steps", "0")))
        ver_per = ver_tot / max(1, ver_st) if ver_st > 0 else 0.0
        sha16 = r["output_sha256"][:16]
        parity = ""
        if ref_key and ref_key in REF_SHAS and n == 64:
            parity = " PARITY=PASS" if sha16 == REF_SHAS[ref_key] else f" PARITY=FAIL(exp={REF_SHAS[ref_key]})"
        print(
            f"{label:18s} tok_s={r['tok_s']:6.2f} "
            f"E={sp.get('mean_accept','?')} ver_ms/st={ver_per:5.2f}({ver_st}) "
            f"ds_ms/sub={ds_per:5.3f}({ds_sub}) build_st={sp.get('ds_build_stage','?')} "
            f"sha={sha16}{parity}",
            flush=True
        )
        if dump_lines:
            for ln in r.get("spec_lines", []):
                print(f"  | {ln}", flush=True)
        return r

    # 1. P_RAW (cold + warm n=64 + warm n=128)
    run_one("P_RAW_COLD", P_RAW, "P_RAW", n=64)
    run_one("P_RAW_WARM_64", P_RAW, "P_RAW", n=64, dump_lines=True)
    run_one("P_RAW_WARM_128", P_RAW, None, n=128, dump_lines=True)

    # 2. P_CODE (cold + warm n=64 + warm n=128)
    run_one("P_CODE_COLD", P_CODE, "P_CODE", n=64)
    run_one("P_CODE_WARM_64", P_CODE, "P_CODE", n=64, dump_lines=True)
    run_one("P_CODE_WARM_128", P_CODE, None, n=128)

    # 3. P_REPEAT (cold + warm n=64 + warm n=128)
    run_one("P_REPEAT_COLD", P_REPEAT, "P_REPEAT", n=64)
    run_one("P_REPEAT_WARM_64", P_REPEAT, "P_REPEAT", n=64, dump_lines=True)
    run_one("P_REPEAT_WARM_128", P_REPEAT, None, n=128, dump_lines=True)

    # 4. Shutdown cleanly
    try:
        rpc(f, cmd="shutdown")
    except Exception:
        pass
