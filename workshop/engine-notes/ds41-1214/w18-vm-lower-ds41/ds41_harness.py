#!/usr/bin/env python3
"""ds41_harness.py - unified DS41 harness: plan (real lowered ops -> calibrated 3x MI50 model), parity (vs w17
golden), bench (gpuq TP=3, closed-loop refit).  stdlib + numpy only.

  ds41_harness.py plan   [--plan-json P | --model M [--probe-bin B]] [--tp 3] [--calib harness_state/calib.json]
  ds41_harness.py parity [--model M] [--layers 0,2-9] [--engine-npz E.npz | --vegajet B [--gpu]] [--golden G.npz]
  ds41_harness.py bench  --model M [--plan-json P] [--execute] [--measured-ms X]   (--execute needs DS41_GPU_APPROVED=1)
  ds41_harness.py --self-test

GPU: `parity --gpu` and `bench --execute` only shell out to `gpuq run ...`; they need an authorized GPU slot
(DS41_GPU_APPROVED=1). Nothing in this file touches /dev/kfd directly; default paths are CPU / print-only.
"""
import argparse, contextlib, importlib.util, io, json, os, re, shlex, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = HERE
SIM_PATH = os.path.normpath(os.path.join(HERE, "..", "calibrated_ds41_sim.py"))
PROBE_BIN = os.path.join(WORK, "build-cpu", "vj_vm_plan_probe")
VEGAJET_BIN = os.path.join(WORK, "build-cpu", "vegajet")
GOLDEN = os.path.normpath(os.path.join(HERE, "..", "w17-modelpy-cpu-ref", "realslice_golden.npz"))
GOLDEN_META = GOLDEN.replace(".npz", "_meta.json")
STATE_DIR = os.path.join(HERE, "harness_state")
CKPT = "$MNT/e/models-test/deepseek-v4.1-flash-1214"
GB = 1e9


# ------------------------------------------------------------------ calibrated sim (imported, not copied)
def load_sim():
    """Import calibrated_ds41_sim.py (it prints on import: output captured, returned for the 'sim totals' report)."""
    spec = importlib.util.spec_from_file_location("calibrated_ds41_sim", SIM_PATH)
    mod = importlib.util.module_from_spec(spec)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        spec.loader.exec_module(mod)
    mod._import_stdout = buf.getvalue()
    return mod


# ------------------------------------------------------------------ plan JSON
REQ_TOP = ("schema", "tp", "n_layers", "layers", "head", "totals")
BYTE_KEYS = ("attn", "indexer", "compressor", "router", "routed_experts", "shared_expert", "hc", "engram_rows", "norms", "total")


def load_plan(path):
    p = json.load(open(path))
    validate_plan(p)
    return p


def validate_plan(p):
    for k in REQ_TOP:
        if k not in p:
            raise ValueError(f"plan JSON missing '{k}'")
    if p["schema"] != "ds41-plan/1":
        raise ValueError(f"unsupported schema {p['schema']}")
    for l in p["layers"]:
        ab = l["active_bytes"]
        s = sum(ab.get(k, 0) for k in BYTE_KEYS if k != "total")
        if abs(s - ab["total"]) > 0:
            raise ValueError(f"layer {l['layer']}: active_bytes categories sum {s} != total {ab['total']}")


def run_probe(probe_bin, model, tp, out_json):
    cmd = [probe_bin, model, "--ds41", "--tp", str(tp), "--plan-json", out_json]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out_json):
        raise RuntimeError(f"probe failed rc={r.returncode}: {' '.join(cmd)}\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
    return out_json


def plan_gate(p):
    """Dry-lower gate summary straight from the plan JSON."""
    n = len(p["layers"])
    ok = sum(1 for l in p["layers"] if l.get("lowered"))
    fb = sum(l.get("generic_fallbacks", 0) for l in p["layers"])
    bad = sum(l.get("bad_descriptors", 0) for l in p["layers"])
    return {"layers": n, "lowered": ok, "generic_fallbacks": fb, "bad_descriptors": bad,
            "missing": p["totals"].get("missing", []), "pass": ok == n and fb == 0 and bad == 0 and not p["totals"].get("missing")}


def print_layer_table(p):
    print(f"  {'L':>3} {'class':6} {'cr':>2} {'idx':>3} {'eng':>3} {'launch':>6} {'attn MB':>8} {'routed MB':>9} {'shared MB':>9} {'total MB':>9} {'rank MB':>8} fb bad")
    for l in p["layers"]:
        a = l["active_bytes"]
        print(f"  {l['layer']:3d} {l['class']:6} {l['compress_ratio']:2d} {int(l['has_indexer']):3d} {int(l['has_engram']):3d} {l['launches']:6d} "
              f"{a['attn']/1e6:8.2f} {a['routed_experts']/1e6:9.2f} {a['shared_expert']/1e6:9.2f} {a['total']/1e6:9.2f} "
              f"{l['active_bytes_per_rank']/1e6:8.2f} {l.get('generic_fallbacks',0):2d} {l.get('bad_descriptors',0):3d}")


# ------------------------------------------------------------------ calibrated predictor
def plan_inputs(p, kept_experts=160, top_k=6, coverage=0.93):
    """Per-rank (critical rank 0) GB figures derived from the lowered plan, not from constants."""
    tp = p["tp"]
    tot_all = p["totals"]["active_bytes"]
    r0 = p["totals"].get("active_bytes_rank0", tot_all // tp)
    routed_all = sum(l["active_bytes"]["routed_experts"] for l in p["layers"])
    frac_routed = routed_all / max(1, sum(l["active_bytes"]["total"] for l in p["layers"]) + p["head"]["active_bytes"])
    routed_r0 = r0 * frac_routed
    other_r0 = r0 - routed_r0
    launches = p["totals"]["launches"]
    return {"tp": tp, "rank0_gb": r0 / GB, "routed_gb": routed_r0 / GB, "other_gb": other_r0 / GB, "launches": launches,
            "n_layers": p["n_layers"], "chunk_weights_gb": other_r0 / GB + routed_r0 / GB * (kept_experts / top_k) * coverage,
            "dspark_gb": (p.get("dspark", {}).get("active_bytes", 0) / tp) / GB}


def load_calib(path):
    d = {"bw_scale": 1.0, "fixed_scale": 1.0}
    if path and os.path.exists(path):
        d.update(json.load(open(path)))
    return d


def predict(p, sim, calib=None, kept_experts=160, top_k=6, coverage=0.93):
    c = calib or {"bw_scale": 1.0, "fixed_scale": 1.0}
    I = plan_inputs(p, kept_experts, top_k, coverage)
    ref_launch_per_layer = 2.0     # the sim's FIXED_US_* is per layer = ~2 launches/layer; scale by actual launch count
    lscale = I["launches"] / (ref_launch_per_layer * I["n_layers"]) * c["fixed_scale"]
    bw = lambda b: b * c["bw_scale"]
    out = {"inputs": I}

    def step(gb, bwn, fixed, host, extra=0.0):
        return sim.sim_step_ms(I["n_layers"], gb, 0.0, bw(bwn), 1.0, fixed * lscale, host, extra_ms=extra)
    out["m1_gen2"] = step(I["rank0_gb"], sim.BW_NATIVE_GEN2, sim.FIXED_US_GEN2, sim.HOST_MS_GEN2, 0.06)
    out["m1_pw24"] = step(I["rank0_gb"], sim.BW_NATIVE_PW24, sim.FIXED_US_PW24, sim.HOST_MS_PW24, 0.06)
    out["m1_gen2_parts"] = {"hbm_ms": I["rank0_gb"] / bw(sim.BW_NATIVE_GEN2) * 1e3,
                            "overhead_ms": I["n_layers"] * sim.FIXED_US_GEN2 * lscale / 1e3, "host_ms": sim.HOST_MS_GEN2, "extra_ms": 0.06}
    # M=6: routed union reads ~26/6x the M=1 routed bytes (sim), trunk + router read once.
    m6_gb = I["routed_gb"] * (26.0 / 6.0) + I["other_gb"]
    dsp = I["dspark_gb"] if I["dspark_gb"] > 0 else 0.290
    d_g = 5 * (dsp / bw(sim.BW_NATIVE_GEN2) * 1e3 + 0.16)
    d_p = 5 * (dsp * (0.120 / 0.290) / bw(sim.BW_NATIVE_PW24) * 1e3 + 0.14)
    out["m6_gen2"] = d_g + step(m6_gb, sim.BW_NATIVE_GEN2 * 0.92, sim.FIXED_US_GEN2 * 1.25, sim.HOST_MS_GEN2, 0.45)
    out["m6_pw24"] = d_p + step(m6_gb, sim.BW_NATIVE_PW24 * 0.92, sim.FIXED_US_PW24 * 1.25, sim.HOST_MS_PW24, 0.45)
    # prefill: scale the sim's FLOP constants by plan-bytes / sim-bytes (FLOPs track active weights)
    dense_ratio = I["other_gb"] / (2.0348 + 0.0655)
    moe_ratio = I["routed_gb"] / 1.0035
    gfd, gfm = sim.GFLOPS_DENSE_GPU * dense_ratio, sim.GFLOPS_MOE_GPU * moe_ratio
    rows = []
    for label, n_p, batched, eng, cached in [
        ("pp512   unbatched (no VJ_FAST_PREFILL)", 512, False, 0.0, 0),
        ("pp512   FULL STACK (cold)", 512, True, 0.0, 0),
        ("pp2048  FULL STACK (cold)", 2048, True, 0.0, 0),
        ("pp8192  FULL STACK (cold)", 8192, True, 0.0, 0),
        ("pp32768 FULL STACK (cold 32K)", 32768, True, 0.0, 0),
        ("pp32768 FULL STACK + 90% Radix hit", 32768, True, 0.0, 29491)]:
        ms = sim.sim_prefill_ms(n_p, I["n_layers"], 5120, gfd, gfm, I["chunk_weights_gb"], chunk_size=512, batched=batched,
                                m1_step_ms=out["m1_gen2"], engram_exposed_ms_chunk=eng, cached_prefix_tokens=cached,
                                bw_hbm_gbs=sim.BW_NATIVE_GEN2 * c["bw_scale"])
        rows.append((label, n_p, ms, n_p / (ms / 1e3)))
    out["prefill"] = rows
    out["prefill_inputs"] = {"gflops_dense": gfd, "gflops_moe": gfm, "chunk_weights_gb": I["chunk_weights_gb"]}
    return out


def print_prediction(p, sim, pred):
    I = pred["inputs"]
    g = plan_gate(p)
    print(f"=== PLAN: {p.get('model')} [{p.get('source')}, recipe {p.get('recipe')}] TP={I['tp']} ===")
    print(f"  dry-lower: {g['lowered']}/{g['layers']} layers lowered, {g['generic_fallbacks']} generic fallbacks, "
          f"{g['bad_descriptors']} bad descriptors, missing={g['missing'] or 'none'} -> {'PASS' if g['pass'] else 'FAIL'}")
    print(f"  guards: validate_config={p.get('guards',{}).get('validate_config')}  straight_coverage={p.get('guards',{}).get('straight_coverage')}")
    print(f"  from lowered plan: {I['launches']} launches/token, rank-0 active {I['rank0_gb']:.4f} GB "
          f"(routed {I['routed_gb']:.4f} + other {I['other_gb']:.4f}), chunk weights {I['chunk_weights_gb']:.2f} GB")
    print()
    print_layer_table(p)
    print()
    s1, s2 = pred["m1_gen2"], pred["m1_pw24"]
    print("  DECODE / DSPARK (silicon-calibrated)")
    print(f"  DECODE M=1 (Gen2 regime, plan bytes)          : {1000/s1:6.1f} tok/s ({s1:.2f} ms)")
    print(f"  DECODE M=1 (PW24 regime)                      : {1000/s2:6.1f} tok/s ({s2:.2f} ms)")
    for nm, key in (("Gen2", "m6_gen2"), ("PW24", "m6_pw24")):
        st = pred[key]
        print(f"  DSPARK M=6 ({nm}) tau 3.5/4.0/4.5 : {3500/st:6.1f} / {4000/st:6.1f} / {4500/st:6.1f} tok/s (step {st:.2f} ms)")
    print()
    print(f"  {'PREFILL scenario':40s} | {'TTFT (ms)':>10s} | {'Eff. Prefill':>12s}")
    print("  " + "-" * 70)
    for label, n_p, ms, tps in pred["prefill"]:
        print(f"  {label:40s} | {ms:10.1f} | {tps:8.0f} tok/s")
    print()
    # sim-vs-plan self-check (reported, never hidden)
    sim_gb = sim.DS_M1_TRUNKW4_GB
    print("  SELF-CHECK vs calibrated_ds41_sim.py hardcoded totals")
    print(f"    rank-0 GB/token : plan {I['rank0_gb']:.4f} | sim(trunk-w4) {sim_gb:.4f} | sim(verbatim) {sim.DS_M1_VERBATIM_GB:.4f} | delta vs trunk-w4 {I['rank0_gb']-sim_gb:+.4f} GB ({(I['rank0_gb']/sim_gb-1)*100:+.1f}%)")
    print(f"    M=1 Gen2 ms     : plan {s1:.2f} | sim {sim.ds_m1_gen2:.2f} | delta {s1-sim.ds_m1_gen2:+.2f} ms")
    print(f"    M=6 Gen2 step   : plan {pred['m6_gen2']:.2f} | sim {sim.step_m6_gen2:.2f} | delta {pred['m6_gen2']-sim.step_m6_gen2:+.2f} ms")
    print(f"    launches        : plan {I['launches']} | sim assumes ~{int(2*I['n_layers'])}")


# ------------------------------------------------------------------ parity
def rel_l2(a, b):
    import numpy as np
    a = a.astype("float64").ravel(); b = b.astype("float64").ravel()
    d = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / d) if d > 0 else float(np.linalg.norm(a))


def cosine(a, b):
    import numpy as np
    a = a.astype("float64").ravel(); b = b.astype("float64").ravel()
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / n) if n > 0 else 0.0


def golden_layers(g_npz, real_layers):
    """Golden key `<step>.L<i>.out` uses the SLICE index i; engine keys use the REAL layer id: h_layer_<L>[_<step>]."""
    steps = ["prefill", "decode0", "decode1"]
    m = {}
    for i, L in enumerate(real_layers):
        for s in steps:
            k = f"{s}.L{i}.out"
            if k in g_npz.files:
                m[(s, L)] = k
    return m


def check_golden_integrity(g, meta):
    import numpy as np
    probs = []
    rl = meta["real_layers"]
    for i, L in enumerate(rl):
        for s in ("prefill", "decode0", "decode1"):
            k = f"{s}.L{i}.out"
            if k not in g.files:
                probs.append(f"missing {k}")
            elif not np.isfinite(g[k]).all():
                probs.append(f"non-finite {k}")
    if list(g["tokens"]) != list(meta["tokens"]):
        probs.append("tokens differ between npz and meta")
    return probs


def compare_to_golden(eng, g, meta, tol_rel=2e-2, tol_cos=0.999):
    import numpy as np
    rl = meta["real_layers"]
    gm = golden_layers(g, rl)
    rows, ok = [], True
    for (s, L), k in sorted(gm.items(), key=lambda t: (t[0][0], t[0][1])):
        ek = f"h_layer_{L}" if s == "prefill" else f"h_layer_{L}_{s}"
        if ek not in eng.files:
            rows.append({"step": s, "layer": L, "status": "MISSING", "key": ek}); ok = False; continue
        a, b = eng[ek], g[k]
        if a.size != b.size:
            rows.append({"step": s, "layer": L, "status": "SHAPE", "got": list(a.shape), "want": list(b.shape)}); ok = False; continue
        r, c = rel_l2(a, b), cosine(a, b)
        good = r <= tol_rel and c >= tol_cos
        ok &= good
        rows.append({"step": s, "layer": L, "rel_l2": r, "cosine": c, "status": "OK" if good else "FAIL"})
    tok_ok = None
    if "tokens" in eng.files:
        t, gt = list(map(int, eng["tokens"])), list(map(int, g["tokens"]))
        n = min(len(t), len(gt))
        tok_ok = n > 0 and t[:n] == gt[:n]
        ok &= tok_ok
    return {"pass": bool(ok), "tokens_equal": tok_ok, "rows": rows, "tol_rel_l2": tol_rel, "tol_cos": tol_cos}


def print_parity(res):
    print(f"  {'step':8} {'L':>3} {'rel-L2':>10} {'cosine':>10}  status")
    for r in res["rows"]:
        if "rel_l2" in r:
            print(f"  {r['step']:8} {r['layer']:3d} {r['rel_l2']:10.3e} {r['cosine']:10.6f}  {r['status']}")
        else:
            print(f"  {r['step']:8} {r['layer']:3d} {'-':>10} {'-':>10}  {r['status']} {r.get('key','')}")
    print(f"  tokens equal: {res['tokens_equal']}   tol rel-L2<={res['tol_rel_l2']} cos>={res['tol_cos']}  => {'PASS' if res['pass'] else 'FAIL'}")


def binary_supports(binary, flag=b"ds41-dump-hidden/1"):
    """The binary must embed the marker string `ds41-dump-hidden/1` (the plain flag text `--dump-hidden` already
    occurs in unrelated code of the base tree, so it is not proof of the DS41 dump contract)."""
    try:
        with open(binary, "rb") as f:
            return flag in f.read()
    except OSError:
        return False


def parse_layers(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def cmd_parity(a):
    import numpy as np
    meta = json.load(open(a.golden.replace(".npz", "_meta.json")))
    g = np.load(a.golden)
    probs = check_golden_integrity(g, meta)
    print(f"=== PARITY vs {a.golden} (real layers {meta['real_layers']}) ===")
    print(f"  golden integrity: {'OK' if not probs else probs}")
    eng_path = a.engine_npz
    if eng_path is None:
        if not binary_supports(a.vegajet):
            print("  engine numeric path not available: lowering-only (binary lacks the ds41-dump-hidden/1 marker). "
                  "Per-layer parity NOT run; golden integrity only.")
            return 3 if not probs else 1
        eng_path = os.path.join(tempfile.mkdtemp(prefix="ds41par_"), "engine_hidden.npz")
        inner = [a.vegajet, "run", a.model, "--layers", a.layers, "--tokens", ",".join(map(str, meta["tokens"])), "--dump-hidden", eng_path]
        if a.target == "mini13":
            inner += ["--schema", os.path.join(HERE, "..", "real_schema.json"), "--mini13"]
        if a.gpu:
            if os.environ.get("DS41_GPU_APPROVED") != "1":
                print("  --gpu needs an authorized GPU slot: export DS41_GPU_APPROVED=1. Printing command only:")
                print("  " + shlex.join(["/usr/local/bin/gpuq", "run", "--cards", "1", "--wait", "30", "--max-sec", str(a.max_sec),
                                         "--purpose", "ds41-parity", "--"] + inner))
                return 4
            inner = ["/usr/local/bin/gpuq", "run", "--cards", "1", "--wait", "30", "--max-sec", str(a.max_sec), "--purpose", "ds41-parity", "--"] + inner
        print("  $ " + shlex.join(inner))
        r = subprocess.run(inner, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-1500:], r.stderr[-1500:]); return 1
    res = compare_to_golden(np.load(eng_path), g, meta, a.tol_rel, a.tol_cos)
    print_parity(res)
    if a.json_out:
        json.dump(res, open(a.json_out, "w"), indent=1)
    return 0 if res["pass"] else 1


# ------------------------------------------------------------------ bench
MS_RE = re.compile(r"(?:ms\s*/\s*tok|ms_per_tok|ms per token)\D{0,6}([0-9]+(?:\.[0-9]+)?)", re.I)
TPS_RE = re.compile(r"(?:tok\s*/\s*s|tok_s|tokens per second|tokens/s)\D{0,6}([0-9]+(?:\.[0-9]+)?)", re.I)
MS_RE2 = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*ms\s*/\s*tok", re.I)
TPS_RE2 = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*tok\s*/\s*s", re.I)


def parse_bench(text):
    ms = tps = None
    for rx in (MS_RE2, MS_RE):
        m = rx.findall(text)
        if m: ms = float(m[-1]); break
    for rx in (TPS_RE2, TPS_RE):
        m = rx.findall(text)
        if m: tps = float(m[-1]); break
    if ms is None and tps: ms = 1000.0 / tps
    if tps is None and ms: tps = 1000.0 / ms
    return ms, tps


def refit(pred, measured_ms, sim):
    """Two single-term refits that each reproduce the measurement exactly; the caller picks (default: bw)."""
    P = pred["m1_gen2_parts"]
    resid = measured_ms - P["overhead_ms"] - P["host_ms"] - P["extra_ms"]
    bw_scale = P["hbm_ms"] / resid if resid > 0 else None   # hbm_ms scales as 1/bw_scale
    fixed_scale = (measured_ms - P["hbm_ms"] - P["host_ms"] - P["extra_ms"]) / P["overhead_ms"] if P["overhead_ms"] else None
    return {"bw_scale": bw_scale, "fixed_scale": fixed_scale}


def cmd_bench(a):
    sim = load_sim()
    calib = load_calib(a.calib)
    p = load_plan(a.plan_json)
    pred = predict(p, sim, calib)
    pm = pred["m1_gen2"]
    cmd = ["/usr/local/bin/gpuq", "run", "--cards", "0,1,2", "--wait", "30", "--max-sec", str(a.max_sec), "--purpose", "ds41-bench", "--",
           a.vegajet, "bench", a.model, "--tp", "3", "--n-predict", str(a.tokens)]
    print("  gpuq command: " + shlex.join(cmd))
    print(f"  predicted M=1: {pm:.2f} ms/tok ({1000/pm:.1f} tok/s)")
    text = None
    if a.measured_ms is not None:
        text = f"{a.measured_ms} ms/tok"
    elif a.bench_log:
        text = open(a.bench_log).read()
    elif a.execute:
        if os.environ.get("DS41_GPU_APPROVED") != "1":
            print("  refusing: --execute needs an authorized GPU slot (DS41_GPU_APPROVED=1)"); return 4
        r = subprocess.run(cmd, capture_output=True, text=True)
        text = r.stdout + r.stderr
        print(text[-2000:])
    else:
        print("  (print-only: pass --execute with DS41_GPU_APPROVED=1, or --measured-ms / --bench-log)"); return 0
    ms, tps = parse_bench(text)
    if ms is None:
        print("  could not parse ms/tok or tok/s from bench output"); return 1
    err = (pm - ms) / ms * 100
    print(f"  measured: {ms:.2f} ms/tok ({tps:.1f} tok/s)  predicted {pm:.2f}  error {err:+.1f}%")
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": p.get("model"), "recipe": p.get("recipe"), "measured_ms": ms,
           "predicted_ms": pm, "err_pct": err, "launches": pred["inputs"]["launches"], "rank0_gb": pred["inputs"]["rank0_gb"], "calib": calib}
    if abs(err) > 5.0:
        f = refit(pred, ms, sim)
        rec["refit"] = f
        print(f"  |error| > 5% -> REFIT: bandwidth-efficiency scale {f['bw_scale']}, launch-overhead scale {f['fixed_scale']} (apply one; bw first if HBM-bound)")
        print(f"  apply with: --apply-refit bw|fixed  (writes {a.calib})")
        if a.apply_refit:
            new = dict(calib)
            key = "bw_scale" if a.apply_refit == "bw" else "fixed_scale"
            if f[key]:
                new[key] = calib[key] * f[key] if key == "fixed_scale" else calib[key] * f[key]
                os.makedirs(os.path.dirname(a.calib), exist_ok=True)
                json.dump(new, open(a.calib, "w"))
                print(f"  wrote {a.calib}: {new}")
    else:
        print("  within +/-5%: no refit")
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(os.path.join(STATE_DIR, "anchors.jsonl"), "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(f"  anchor appended to {STATE_DIR}/anchors.jsonl")
    return 0


# ------------------------------------------------------------------ plan cmd
def cmd_plan(a):
    sim = load_sim()
    if a.plan_json and os.path.exists(a.plan_json) and not a.model:
        path = a.plan_json
    else:
        if not a.model:
            print("plan: need --plan-json or --model"); return 2
        path = a.plan_json or os.path.join(tempfile.mkdtemp(prefix="ds41plan_"), "plan.json")
        try:
            run_probe(a.probe_bin, a.model, a.tp, path)
        except Exception as e:
            print(f"plan: {e}"); return 1
    p = load_plan(path)
    pred = predict(p, sim, load_calib(a.calib), a.kept_experts, 6, a.coverage)
    print_prediction(p, sim, pred)
    if a.json_out:
        json.dump({k: v for k, v in pred.items() if k != "prefill"} | {"prefill": pred["prefill"]}, open(a.json_out, "w"), indent=1)
    return 0 if plan_gate(p)["pass"] else 1


# ------------------------------------------------------------------ self-test
def cmd_self_test(a):
    import numpy as np
    fails = []
    def chk(name, cond):
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")
        if not cond: fails.append(name)
    sys.path.insert(0, os.path.join(HERE, "harness_test"))
    fx = os.path.join(HERE, "harness_test", "fixture_plan_40L.json")
    spec = importlib.util.spec_from_file_location("mkfx", os.path.join(HERE, "harness_test", "make_fixture_plan.py"))
    mk = importlib.util.module_from_spec(spec); spec.loader.exec_module(mk)
    json.dump(mk.build(), open(fx, "w"), indent=1)
    sim = load_sim()
    chk("sim imports and exposes DS41 constants", hasattr(sim, "DS_M1_TRUNKW4_GB") and "VALIDATION" in sim._import_stdout)
    p = load_plan(fx)
    chk("fixture plan validates (schema + per-layer byte sums)", True)
    g = plan_gate(p)
    chk("dry-lower gate on fixture: 40/40, 0 fb, 0 bad", g["pass"] and g["lowered"] == 40)
    pred = predict(p, sim)
    chk("fixture rank-0 GB ~ 3.1038 (sim trunk-w4)", abs(pred["inputs"]["rank0_gb"] - sim.DS_M1_TRUNKW4_GB) < 0.01)
    chk("fixture M=1 within 5% of sim M=1", abs(pred["m1_gen2"] / sim.ds_m1_gen2 - 1) < 0.05)
    chk("prefill table has 6 rows", len(pred["prefill"]) == 6)
    bad = json.loads(json.dumps(p)); bad["layers"][3]["active_bytes"]["total"] += 1
    try: validate_plan(bad); chk("validator rejects inconsistent bytes", False)
    except ValueError: chk("validator rejects inconsistent bytes", True)
    # parity: golden vs itself, vs perturbed, vs missing layer
    meta = json.load(open(GOLDEN_META)); gz = np.load(GOLDEN)
    chk("golden integrity", not check_golden_integrity(gz, meta))
    eng = {"tokens": gz["tokens"]}
    for i, L in enumerate(meta["real_layers"]):
        for s in ("prefill", "decode0", "decode1"):
            eng["h_layer_%d" % L if s == "prefill" else "h_layer_%d_%s" % (L, s)] = gz[f"{s}.L{i}.out"]
    td = tempfile.mkdtemp(prefix="ds41st_"); e1 = os.path.join(td, "e1.npz"); np.savez(e1, **eng)
    r = compare_to_golden(np.load(e1), gz, meta)
    chk(f"golden vs itself: PASS ({len(r['rows'])} rows, max rel-L2 {max(x['rel_l2'] for x in r['rows']):.1e})", r["pass"])
    eng2 = dict(eng); k = "h_layer_5"; eng2[k] = eng[k] * (1 + 0.05 * np.random.RandomState(0).randn(*eng[k].shape))
    e2 = os.path.join(td, "e2.npz"); np.savez(e2, **eng2)
    r2 = compare_to_golden(np.load(e2), gz, meta)
    bad_rows = [x for x in r2["rows"] if x["status"] != "OK"]
    chk(f"perturbed layer 5 detected ({[(x['step'],x['layer']) for x in bad_rows]})", not r2["pass"] and len(bad_rows) == 1 and bad_rows[0]["layer"] == 5)
    eng3 = dict(eng); del eng3["h_layer_9"]; e3 = os.path.join(td, "e3.npz"); np.savez(e3, **eng3)
    chk("missing layer flagged", not compare_to_golden(np.load(e3), gz, meta)["pass"])
    eng4 = dict(eng); eng4["tokens"] = gz["tokens"][::-1].copy(); e4 = os.path.join(td, "e4.npz"); np.savez(e4, **eng4)
    chk("token mismatch flagged", compare_to_golden(np.load(e4), gz, meta)["tokens_equal"] is False)
    chk("binary_supports false on this file for --dump-hidden-less binary", not binary_supports("/nonexistent"))
    # bench: parse + refit
    ms, tps = parse_bench("run done\n  decode: 9.84 ms/tok  (101.6 tok/s)\n")
    chk("bench parse", abs(ms - 9.84) < 1e-9 and abs(tps - 101.6) < 1e-9)
    f = refit(pred, 1.15 * pred["m1_gen2"], sim)
    p2 = predict(p, sim, {"bw_scale": f["bw_scale"], "fixed_scale": 1.0})
    chk("bw refit reproduces measurement", abs(p2["m1_gen2"] - 1.15 * pred["m1_gen2"]) < 1e-6)
    p3 = predict(p, sim, {"bw_scale": 1.0, "fixed_scale": f["fixed_scale"]})
    chk("fixed refit reproduces measurement", abs(p3["m1_gen2"] - 1.15 * pred["m1_gen2"]) < 1e-6)
    print("SELF-TEST", "PASS" if not fails else f"FAIL {fails}")
    return 0 if not fails else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=["plan", "parity", "bench"])
    ap.add_argument("--model"); ap.add_argument("--plan-json"); ap.add_argument("--probe-bin", default=PROBE_BIN)
    ap.add_argument("--vegajet", default=VEGAJET_BIN); ap.add_argument("--tp", type=int, default=3)
    ap.add_argument("--calib", default=os.path.join(STATE_DIR, "calib.json"))
    ap.add_argument("--kept-experts", type=int, default=160); ap.add_argument("--coverage", type=float, default=0.93)
    ap.add_argument("--json-out")
    ap.add_argument("--golden", default=GOLDEN); ap.add_argument("--layers", default="0,2-9")
    ap.add_argument("--target", choices=["realslice", "mini13"], default="realslice")
    ap.add_argument("--engine-npz"); ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--tol-rel", type=float, default=2e-2); ap.add_argument("--tol-cos", type=float, default=0.999)
    ap.add_argument("--max-sec", type=int, default=300); ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--execute", action="store_true"); ap.add_argument("--measured-ms", type=float)
    ap.add_argument("--bench-log"); ap.add_argument("--apply-refit", choices=["bw", "fixed"])
    a = ap.parse_args()
    if a.self_test: return cmd_self_test(a)
    if a.mode == "plan": return cmd_plan(a)
    if a.mode == "parity":
        a.model = a.model or CKPT
        return cmd_parity(a)
    if a.mode == "bench":
        if not a.plan_json or not a.model: print("bench: need --model and --plan-json"); return 2
        return cmd_bench(a)
    ap.print_help(); return 2


if __name__ == "__main__":
    sys.exit(main())
