#!/usr/bin/env python3
import json, os, socket, sys, time
sys.path.insert(0, "/srv/dev-bulk/vj-ds41-swarm/repo/tools")
import certify_mtp_and_caching as cert

SOCK = sys.argv[1]
t0 = time.time()
while time.time() - t0 < 300:
    if os.path.exists(SOCK):
        try:
            with socket.socket(socket.AF_UNIX) as s:
                s.settimeout(5)
                s.connect(SOCK)
                f = s.makefile("rwb")
                f.write(b'{"cmd":"ping"}\n'); f.flush()
                p = json.loads(f.readline(1<<20))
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
    def rpc(**req):
        f.write(json.dumps(req).encode() + b"\n"); f.flush()
        r = json.loads(f.readline(1<<20))
        if not r.get("ok"): raise RuntimeError(f"RPC error: {r}")
        return r

    # 1. NVMe reload check: exact PROMPT_A_DEFAULT and PROMPT_B_DEFAULT
    EXP_A = "5e83ae9807132a9b549d7c5eea8a4e15fa8259bb5f1bb182ab9dc2990bf9dd5c"
    EXP_B = "6abc1794ccb386a374181b34349f31f00b3a3fb71bdbd2f8481dd52b36d473df"
    for name, prompt, exp in [("NVME_RESTART_A", cert.PROMPT_A_DEFAULT, EXP_A),
                              ("NVME_RESTART_B", cert.PROMPT_B_DEFAULT, EXP_B)]:
        r = rpc(cmd="eval", prompt=prompt, raw_prompt=True, n=64, sweep=1)
        ok = (r["output_sha256"] == exp)
        print(f"{name:18s} tok_s={r['tok_s']:6.2f} prompt_toks={r.get('prompt_tokens','?')} prefill_tok_s={r.get('prefill_tok_s','?')} sha={r['output_sha256'][:16]} PARITY={'PASS' if ok else 'FAIL'}", flush=True)

    # 2. Zero-flag defaults check on P_RAW, P_CODE, P_REPEAT, P_REPEAT_LONG
    P_RAW = "Explain the mathematical intuition behind eigenvalue decomposition and why symmetric real matrices always have real eigenvalues and orthogonal eigenvectors."
    P_CODE = "Write a clean, header-only C++20 lock-free single-producer single-consumer ring buffer template class with power-of-two capacity, cache-line padding, and acquire-release atomics. Include try_push, try_pop, and size methods."
    P_REPEAT = (
        'Repeat the following JSON schema verbatim 8 times with incrementing id 1..8:\n'
        '{"id": 1, "service": "vegajet-ds41", "status": "healthy", "cards": [0, 1, 2], "mode": "lossless-mtp", "arena_gib": 30.2}\n'
        '{"id": 2, "service": "vegajet-ds41", "status": "healthy", "cards": [0, 1, 2], "mode": "lossless-mtp", "arena_gib": 30.2}\n'
    )
    P_REPEAT_LONG = (
        "Continue this exact log sequence without commentary or stopping:\n"
        + "".join(f'[{i:03d}] service=vegajet-ds41-tp3 status=healthy arena_gib=30.2 cards=0,1,2 mode=lossless-mtp parity=exact\n' for i in range(1, 9))
        + "[009] service=vegajet-ds41-tp3 status=healthy arena_gib=30.2"
    )
    for name, prompt, n, exp16 in [
        ("P_RAW_64", P_RAW, 64, "bfe0ec3dc84ee03e"),
        ("P_RAW_128", P_RAW, 128, None),
        ("P_CODE_64", P_CODE, 64, "43986aab600467f4"),
        ("P_CODE_128", P_CODE, 128, None),
        ("P_REPEAT_64", P_REPEAT, 64, "b90d4da56bb698d8"),
        ("P_REPEAT_LONG_128", P_REPEAT_LONG, 128, None),
    ]:
        if n == 64:
            rpc(cmd="eval", prompt=prompt, raw_prompt=True, n=n, sweep=1) # warmup
        r = rpc(cmd="eval", prompt=prompt, raw_prompt=True, n=n, sweep=1)
        parity = ""
        if exp16:
            parity = f" PARITY={'PASS' if r['output_sha256'][:16] == exp16 else 'FAIL(exp=' + exp16 + ')'}"
        print(f"{name:18s} tok_s={r['tok_s']:6.2f} sha={r['output_sha256'][:16]}{parity}", flush=True)

    try: rpc(cmd="shutdown")
    except Exception: pass
