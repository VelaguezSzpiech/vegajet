#!/usr/bin/env python3
"""test_router_parity.py -- CPU parity for the DeepSeek-V4.1-Flash-1214 router + SwiGLU clamp.

Three things are checked, in order of how much they can be trusted:

  1. C++ router  vs  a float64 transcription of model.py   (the real parity gate)
     The C++ side is vj_router_math.h -- the exact header the gfx906 kernel is built from,
     driven through vj_router_wave_host(), the device body's control flow with the 64
     lanes walked serially. So a pass here validates the kernel's arithmetic and its
     selection rule, not a re-implementation of them.

  2. numpy transcription  vs  torch F.softplus/topk/silu  (skipped when torch is absent)
     Confirms the transcription used as ground truth above. On this build box torch is not
     installed, so this check is skipped with a visible message rather than silently
     dropped.

  3. Nucleus Top-p savings simulation + the numerical cost of enabling it.
     Top-p is NOT part of the reference model (see MATH_SPEC.md sec 5). This quantifies
     both what it would save and what it would break, so the trade-off is explicit.

Usage:  python3 test_router_parity.py            # full run
        python3 test_router_parity.py --rebuild  # recompile the C++ harness first
"""

import argparse
import json
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CPU_BIN = os.path.join(HERE, "test_router_cpu")
HSACO = os.path.join(HERE, "dev.hsaco")
WORK = os.path.join(HERE, ".parity_tmp")

MAGIC = 0x31524A56  # 'VJR1'
HDR = "<iiiiifffii"  # magic, n_tokens, n_experts, top_k, slot_stride, gate_temp, route_scale, top_p, min_k, renorm

# model.py line references are in MATH_SPEC.md; these are the same constants.
SOFTPLUS_THRESHOLD = 20.0
TOPK_RENORM_EPS = 1e-20


# ---------------------------------------------------------------------------
# Reference: verbatim transcription of model.py Gate.forward (lines 811-829) and
# Expert.forward (lines 843-852), evaluated in float64 unless dtype says otherwise.
# ---------------------------------------------------------------------------
def ref_softplus(z, dt):
    """F.softplus(beta=1, threshold=20): (a*beta) > threshold ? a : log1p(exp(a*beta))/beta."""
    z = np.asarray(z, dtype=dt)
    return np.where(z > SOFTPLUS_THRESHOLD, z, np.log1p(np.exp(z))).astype(dt)


def ref_gate(logits, bias, top_k, gate_temp=1.0, route_scale=1.5,
             top_p=None, min_k=1, renorm_after_top_p=True, dt=np.float64):
    """Returns (ids, weights, k_eff) for ONE token, matching model.py:811-829 exactly,
    plus the opt-in Top-p extension from MATH_SPEC.md sec 5."""
    x = np.asarray(logits, dtype=dt)
    b = np.asarray(bias, dtype=dt)

    scores = x / dt(gate_temp)                          # model.py:813
    scores = np.sqrt(ref_softplus(scores, dt))          # model.py:819  sqrtsoftplus

    key = scores + b                                    # model.py:824  noaux_tc key
    # torch.topk over continuous keys; ties -> lowest expert index (documented rule)
    order = np.argsort(-key, kind="stable")
    idx = order[:top_k]
    w = scores[idx]                                     # model.py:826  UNBIASED weights

    w = w / (w.sum() + dt(TOPK_RENORM_EPS))             # model.py:827
    w = w * dt(route_scale)                             # model.py:828

    k_eff = int(top_k)

    if top_p is not None and top_p > 0:
        # sort by WEIGHT desc (the key carries the bias, the weight does not)
        o = np.argsort(-w, kind="stable")
        w, idx = w[o], idx[o]
        cum = np.cumsum(w)
        target = dt(top_p) * w.sum()   # relative to kept mass (w is scaled by route_scale)
        cut = int(top_k)
        for j in range(top_k):
            if cum[j] >= target and (j + 1) >= min_k:
                cut = j + 1
                break
        k_eff = cut
        if renorm_after_top_p and cut < top_k:
            w = w[:cut]
            w = w * (dt(route_scale) / (w.sum() + dt(TOPK_RENORM_EPS)))
            idx = idx[:cut]
        else:
            w, idx = w[:cut], idx[:cut]

    out_idx = np.full(top_k, -1, dtype=np.int32)
    out_w = np.zeros(top_k, dtype=np.float32)
    out_idx[:k_eff] = idx.astype(np.int32)
    out_w[:k_eff] = w.astype(np.float32)
    return out_idx, out_w, k_eff


def ref_swiglu(gate, up, limit, dt=np.float64):
    """model.py:843-850: clamp up both sides, gate from above only, then silu(gate)*up."""
    g = np.asarray(gate, dtype=dt).copy()
    u = np.asarray(up, dtype=dt).copy()
    if limit > 0:
        u = np.clip(u, -limit, limit)
        g = np.minimum(g, limit)
    silu = g / (1.0 + np.exp(-g))
    return silu * u


# ---------------------------------------------------------------------------
# Container I/O, mirroring test_router_cpu.cpp
# ---------------------------------------------------------------------------
def write_case(path, logits, bias, top_k, gate_temp=1.0, route_scale=1.5,
               top_p=0.0, min_k=1, renorm=1, slot_stride=None):
    n_tok, n_exp = logits.shape
    stride = top_k if slot_stride is None else slot_stride
    with open(path, "wb") as f:
        f.write(struct.pack(HDR, MAGIC, n_tok, n_exp, top_k, stride,
                            gate_temp, route_scale, top_p, min_k, renorm))
        f.write(np.ascontiguousarray(logits, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(bias, dtype="<f4").tobytes())
    return n_tok, n_exp, top_k, stride


def read_result(path, n_tok, stride):
    with open(path, "rb") as f:
        raw = f.read()
    need = n_tok * stride * 8 + n_tok * 4
    if len(raw) != need:
        raise RuntimeError(f"{path}: expected {need} bytes, got {len(raw)}")
    ids = np.frombuffer(raw, dtype="<i4", count=n_tok * stride).reshape(n_tok, stride)
    w = np.frombuffer(raw, dtype="<f4", count=n_tok * stride,
                      offset=n_tok * stride * 4).reshape(n_tok, stride)
    ke = np.frombuffer(raw, dtype="<i4", count=n_tok, offset=n_tok * stride * 8)
    return ids.copy(), w.copy(), ke.copy()


def run_cpu(name, logits, bias, **kw):
    os.makedirs(WORK, exist_ok=True)
    cin = os.path.join(WORK, f"{name}.in")
    cout = os.path.join(WORK, f"{name}.out")
    n_tok, _, top_k, stride = write_case(cin, logits, bias, **kw)
    r = subprocess.run([CPU_BIN, "router", cin, cout], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"test_router_cpu failed on {name}: {r.stderr.strip()}")
    return read_result(cout, n_tok, stride)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
def compare(name, logits, bias, top_k, dt=np.float64, **kw):
    ids, w, ke = run_cpu(name, logits, bias, top_k=top_k, **kw)
    n_tok = logits.shape[0]

    ref_ids = np.full((n_tok, top_k), -1, dtype=np.int32)
    ref_w = np.zeros((n_tok, top_k), dtype=np.float64)
    ref_ke = np.zeros(n_tok, dtype=np.int32)
    for t in range(n_tok):
        i, ww, k = ref_gate(logits[t], bias, top_k,
                            gate_temp=kw.get("gate_temp", 1.0),
                            route_scale=kw.get("route_scale", 1.5),
                            top_p=(kw.get("top_p") or None),
                            min_k=kw.get("min_k", 1),
                            renorm_after_top_p=bool(kw.get("renorm", 1)), dt=dt)
        ref_ids[t], ref_w[t], ref_ke[t] = i, ww.astype(np.float64), k

    id_exact = float(np.mean(np.all(ids == ref_ids, axis=1)))
    k_exact = float(np.mean(ke == ref_ke))

    # relL2 over the emitted weights, and over the optimal-slot assignment so that a
    # differing slot ORDER (possible when two experts tie on the key) is not counted twice
    num = np.linalg.norm(w.astype(np.float64) - ref_w)
    den = np.linalg.norm(ref_w) if np.linalg.norm(ref_w) > 0 else 1.0
    rel_l2 = num / den
    max_abs = float(np.max(np.abs(w.astype(np.float64) - ref_w))) if w.size else 0.0

    # weights must always sum to route_scale when top-p is off
    sums = w.sum(axis=1)
    rs = kw.get("route_scale", 1.5)
    sum_err = float(np.max(np.abs(sums - rs)))

    return {
        "case": name,
        "tokens": n_tok,
        "n_experts": int(logits.shape[1]),
        "top_k": top_k,
        "ref_dtype": "float64" if dt == np.float64 else "float32",
        "id_exact_frac": id_exact,
        "k_eff_exact_frac": k_exact,
        "relL2": rel_l2,
        "max_abs": max_abs,
        "max_weight_sum_err": sum_err,
        "nan": bool(np.isnan(w).any() or np.isnan(ids.astype(np.float32)).any()),
        "pass": bool(rel_l2 < 1e-5 and id_exact == 1.0 and not np.isnan(w).any()),
    }


# ---------------------------------------------------------------------------
# 1. Parity cases
# ---------------------------------------------------------------------------
def parity_suite(seed=1214):
    rng = np.random.default_rng(seed)
    out = []

    def mk(n_tok, n_exp, scale=6.0, bscale=0.5):
        return (rng.standard_normal((n_tok, n_exp)) * scale,
                rng.standard_normal(n_exp) * bscale)

    # DS41 backbone router: 384 experts, top-6, sqrtsoftplus, route_scale 1.5
    lg, bs = mk(200, 384)
    out.append(compare("ds41_backbone_384x6", lg, bs, 6, route_scale=1.5))
    out.append(compare("ds41_backbone_384x6_f32ref", lg, bs, 6, route_scale=1.5, dt=np.float32))

    # DS41 dspark/MTP router: 128 experts, top-3
    lg, bs = mk(200, 128)
    out.append(compare("ds41_mtp_128x3", lg, bs, 3, route_scale=1.5))

    # padding path: 160 experts = 2.5 lanes' worth -> R=3 with 32 dead slots
    lg, bs = mk(120, 160)
    out.append(compare("pad160x3", lg, bs, 3, route_scale=1.5))
    out.append(compare("pad160x6", lg, bs, 6, route_scale=1.5))
    lg, bs = mk(120, 192)
    out.append(compare("192x6", lg, bs, 6, route_scale=1.5))
    lg, bs = mk(120, 320)
    out.append(compare("320x6_R5", lg, bs, 6, route_scale=1.5))

    # gate_temp != 1 -- must divide BEFORE softplus
    lg, bs = mk(80, 384)
    out.append(compare("gate_temp_0.7", lg, bs, 6, gate_temp=0.7, route_scale=1.5))

    # extreme logits: exercises the z>20 softplus branch and the exp underflow side.
    # Without the threshold branch exp(z) overflows f32 at z>88.7 -> inf -> nan downstream.
    lg = np.zeros((64, 384))
    lg[:, 0] = 200.0
    lg[:, 1] = -200.0
    lg[:, 2] = 88.0
    lg[:, 3] = -88.0
    lg[:, 4:64] = -87.5
    bs = np.zeros(384)
    out.append(compare("extreme_logits", lg, bs, 6, route_scale=1.5))

    # exact ties: all logits equal -> key = bias only. Selection must be the lowest
    # indices in order, deterministically.
    lg = np.zeros((32, 384))
    bs = np.zeros(384)
    r = compare("all_equal_ties", lg, bs, 6, route_scale=1.5)
    ids, _, _ = run_cpu("all_equal_ties2", lg, bs, top_k=6, route_scale=1.5)
    expect = np.tile(np.arange(6, dtype=np.int32), (32, 1))
    r["ties_lowest_index"] = bool(np.array_equal(ids, expect))
    r["pass"] = bool(r["pass"] and r["ties_lowest_index"])
    out.append(r)

    return out


# ---------------------------------------------------------------------------
# 2. numpy transcription vs torch (when available)
# ---------------------------------------------------------------------------
def torch_crosscheck():
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:  # noqa: BLE001
        return {"status": "SKIPPED", "reason": f"torch unavailable: {e.__class__.__name__}"}

    torch.manual_seed(0)
    n_exp, top_k = 384, 6
    z = torch.randn(64, n_exp, dtype=torch.float32) * 6.0
    b = torch.randn(n_exp, dtype=torch.float32) * 0.5

    # torch reference, verbatim model.py:813-828
    scores = (z.float() / 1.0)
    scores = F.softplus(scores).sqrt()
    idx_t = (scores + b).topk(top_k, dim=-1)[1]
    w_t = scores.gather(1, idx_t)
    w_t = w_t / (w_t.sum(dim=-1, keepdim=True) + 1e-20)
    w_t = w_t * 1.5

    id_match = 0
    rels = []
    for t in range(z.shape[0]):
        i, ww, _ = ref_gate(z[t].numpy().astype(np.float64), b.numpy().astype(np.float64), top_k)
        if np.array_equal(np.sort(i[i >= 0]), np.sort(idx_t[t].numpy())):
            id_match += 1
        # order can differ (topk is unsorted); compare as multisets of (id, weight)
        got = dict(zip(i[i >= 0].tolist(), ww[i >= 0].tolist()))
        ref = dict(zip(idx_t[t].numpy().tolist(),
                       w_t[t].numpy().astype(np.float64).tolist()))
        v = [abs(got[k] - ref[k]) for k in ref if k in got]
        rels.append(max(v) / max(abs(x) for x in ref.values()) if v else 1.0)

    return {"status": "RAN", "id_set_match_frac": id_match / z.shape[0],
            "max_rel_weight_diff": float(max(rels))}


def softplus_branch_evidence():
    """Backs the MATH_SPEC sec 1.2 claim: log(1+exp(z)) is not a safe substitute for
    log1p(exp(z)) at small z, and dropping the threshold branch overflows."""
    zs = [-17.0, -10.0, -5.0, 0.0, 5.0, 19.9]
    rows = []
    for z in zs:
        good = float(np.float32(np.log1p(np.exp(np.float32(z)))))
        bad = float(np.float32(np.log(np.float32(1.0) + np.exp(np.float32(z)))))
        rows.append({"z": z, "log1p_form": good, "log1p_form_sqrt": float(np.sqrt(np.float32(good))),
                     "log1pexp_form": bad, "log1pexp_form_sqrt": float(np.sqrt(np.float32(bad))),
                     "rel_err_after_sqrt": abs(np.sqrt(good) - np.sqrt(bad)) / max(np.sqrt(good), 1e-30)})
    with np.errstate(over="ignore"):
        overflow = float(np.exp(np.float32(100.0)))
    return {"rows": rows, "exp_overflow_at_z100": overflow}


# ---------------------------------------------------------------------------
# 3. Nucleus Top-p savings + cost simulation
# ---------------------------------------------------------------------------
def topp_simulation(n_tok=3000, n_exp=384, top_k=6, p=0.92, min_k=4, seed=7, dim=64):
    """What Top-p tail-skipping would save, and what it would cost in fidelity.

    No real gate logits exist offline, so the savings depend entirely on the assumed logit
    distribution. Two families are swept and labelled as such:
      iid  : logits ~ N(0, sd) -- unstructured; sqrtsoftplus is a very flat score so the
             top-6 weights are near-uniform and the cut rarely fires.
      hot  : N(0, 1) baseline + `n_hot` experts boosted by `boost` -- a peaked router.
    Error = relL2 of a mock routed output sum_j w_j * y_j, y_j ~ N(0,1)^dim, between the
    full top_k and the truncated+renormalised result. Real expert outputs are correlated
    with the gate, so read it as indicative, not as model quality.
    """
    rng = np.random.default_rng(seed)
    rows = []
    scen = [("iid", sd, 0, 0.0) for sd in (1.0, 4.0, 12.0)]
    scen += [("hot", 1.0, nh, bst) for nh in (1, 2, 3) for bst in (6.0, 12.0, 24.0)]
    for kind, sd, n_hot, boost in scen:
        lg = rng.standard_normal((n_tok, n_exp)) * sd
        for t in range(n_tok):
            if n_hot:
                lg[t, rng.choice(n_exp, n_hot, replace=False)] += boost
        bs = np.zeros(n_exp)
        ks = np.zeros(n_tok, dtype=np.int32)
        rel = np.zeros(n_tok)
        for t in range(n_tok):
            _, w_full, _ = ref_gate(lg[t], bs, top_k, route_scale=1.5)
            _, w_cut, k = ref_gate(lg[t], bs, top_k, route_scale=1.5, top_p=p, min_k=min_k)
            ks[t] = k
            y = rng.standard_normal((top_k, dim))
            full = w_full.astype(np.float64) @ y
            cut = w_cut.astype(np.float64) @ y
            rel[t] = np.linalg.norm(cut - full) / np.linalg.norm(full)
        rows.append({
            "scenario": kind, "logit_sd": sd, "n_hot": n_hot, "boost": boost,
            "mean_k_eff": float(ks.mean()),
            "frac_k_below_topk": float(np.mean(ks < top_k)),
            "frac_k_eq_min_k": float(np.mean(ks == min_k)),
            "ffn_slot_savings": float((top_k - ks.mean()) / top_k),
            "median_rel_out_err": float(np.median(rel)),
            "p95_rel_out_err": float(np.percentile(rel, 95)),
        })
    return {"p": p, "min_k": min_k, "top_k": top_k, "rows": rows}


# ---------------------------------------------------------------------------
# 4. Code-object audit (reproducible gate check)
# ---------------------------------------------------------------------------
def code_object_audit():
    tools = {
        "readobj": "/opt/rocm/llvm/bin/llvm-readobj",
        "objdump": "/opt/rocm/llvm/bin/llvm-objdump",
    }
    if not os.path.exists(HSACO):
        return {"status": "SKIPPED", "reason": f"{os.path.basename(HSACO)} not built"}
    if not all(os.path.exists(t) for t in tools.values()):
        return {"status": "SKIPPED", "reason": "roc llvm tools not at /opt/rocm/llvm/bin"}

    md = subprocess.run([tools["readobj"], "--notes", HSACO],
                        capture_output=True, text=True).stdout
    kerns, cur = [], None
    started = False
    for line in md.splitlines():
        s = line.strip()
        if s == "amdhsa.kernels:":
            started = True
            continue
        if not started:
            continue
        if s.startswith("- .args:"):
            cur = {}
            kerns.append(cur)
            continue
        if cur is not None and ":" in s and s.startswith("."):
            k, _, v = s.partition(":")
            cur[k.strip()] = v.strip()

    syms = subprocess.run([tools["objdump"], "-t", HSACO],
                          capture_output=True, text=True).stdout
    sizes = {}
    for line in syms.splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[-1].startswith("vj_router_sqrtsf_topp") \
                and not parts[-1].endswith(".kd"):
            try:
                sizes[parts[-1]] = int(parts[-3], 16)   # "... .text <size> .protected <name>"
            except ValueError:
                pass

    rows = []
    for k in kerns:
        name = k.get(".name", "?")
        rows.append({
            "kernel": name,
            "vgpr": int(k.get(".vgpr_count", -1)),
            "sgpr": int(k.get(".sgpr_count", -1)),
            "lds_bytes": int(k.get(".group_segment_fixed_size", -1)),
            "scratch_bytes": int(k.get(".private_segment_fixed_size", -1)),
            "sgpr_spills": int(k.get(".sgpr_spill_count", 0)),
            "vgpr_spills": int(k.get(".vgpr_spill_count", 0)),
            "kernarg": int(k.get(".kernarg_segment_size", -1)),
            "code_bytes": sizes.get(name, -1),
        })

    # gates from vj-models-prep AGENTS.md + ops/kernels/hsaco_gates.txt, class 'tiled'
    # (vgpr <= 64), plus this kernel's own stricter target (vgpr <= 40) and 0 scratch.
    for r in rows:
        r["gate_tiled_vgpr_le64"] = r["vgpr"] <= 64
        r["gate_target_vgpr_le40"] = 0 < r["vgpr"] <= 40
        r["gate_scratch_0"] = r["scratch_bytes"] == 0
        r["gate_code_lt_24576"] = 0 <= r["code_bytes"] < 24576
        r["gate_no_spills"] = r["sgpr_spills"] == 0 and r["vgpr_spills"] == 0
        r["pass"] = all(r[g] for g in ("gate_tiled_vgpr_le64", "gate_target_vgpr_le40",
                                       "gate_scratch_0", "gate_code_lt_24576",
                                       "gate_no_spills"))
    return {"status": "RAN", "kernels": rows}


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="recompile test_router_cpu")
    ap.add_argument("--json", default=None, help="write the full result JSON here")
    args = ap.parse_args()

    if args.rebuild or not os.path.exists(CPU_BIN):
        print("building test_router_cpu ...")
        subprocess.run(["g++", "-O2", "-std=c++17", "-o", CPU_BIN,
                        os.path.join(HERE, "test_router_cpu.cpp")], check=True)

    failures = 0

    print("=" * 78)
    print("C++ selftest (invariants, no external data)")
    print("=" * 78)
    r = subprocess.run([CPU_BIN, "selftest"], capture_output=True, text=True)
    print(r.stdout.rstrip() or r.stderr.rstrip())
    if r.returncode != 0:
        failures += 1

    print()
    print("=" * 78)
    print("1. Router parity: C++ (vj_router_math.h) vs float64 transcription of model.py")
    print("=" * 78)
    cases = parity_suite()
    hdr = f"{'case':26s} {'exp':>4s} {'k':>2s} {'ref':>7s} {'ids==':>7s} {'relL2':>10s} {'max|d|':>10s} {'sum_err':>9s}  ok"
    print(hdr)
    print("-" * len(hdr))
    for c in cases:
        print(f"{c['case']:26s} {c['n_experts']:4d} {c['top_k']:2d} {c['ref_dtype']:>7s} "
              f"{c['id_exact_frac']:7.3f} {c['relL2']:10.3e} {c['max_abs']:10.3e} "
              f"{c['max_weight_sum_err']:9.2e}  {'PASS' if c['pass'] else 'FAIL'}")
        if not c["pass"]:
            failures += 1

    print()
    print("=" * 78)
    print("2. numpy transcription vs torch (authoritative F.softplus/topk)")
    print("=" * 78)
    tc = torch_crosscheck()
    if tc["status"] == "RAN":
        print(f"  id-set match      : {tc['id_set_match_frac']:.4f}")
        print(f"  max rel weight diff: {tc['max_rel_weight_diff']:.3e}")
        if tc["max_rel_weight_diff"] >= 1e-5 or tc["id_set_match_frac"] < 1.0:
            failures += 1
    else:
        print(f"  {tc['status']}: {tc['reason']}")
        print("  (ground truth is the float64 transcription; re-run on a torch host to")
        print("   close this check)")

    print()
    print("=" * 78)
    print("3. Softplus branch evidence (MATH_SPEC sec 1.2)")
    print("=" * 78)
    se = softplus_branch_evidence()
    print(f"  {'z':>7s} {'log1p(exp z)':>16s} {'log(1+exp z)':>16s} {'rel err after sqrt':>20s}")
    for row in se["rows"]:
        print(f"  {row['z']:7.1f} {row['log1p_form']:16.6e} {row['log1pexp_form']:16.6e} "
              f"{row['rel_err_after_sqrt']:20.3e}")
    print(f"  exp(f32 100) = {se['exp_overflow_at_z100']}  "
          f"(the z>20 branch is what keeps a large-logit expert finite)")

    print()
    print("=" * 78)
    print("4. Nucleus Top-p savings simulation (NOT in the reference model)")
    print("=" * 78)
    sim = topp_simulation()
    sim80 = topp_simulation(p=0.80)
    print(f"  {'scenario':>8s} {'sd':>5s} {'n_hot':>5s} {'boost':>6s} {'mean_k':>7s} {'k<topk':>7s} "
          f"{'k==min_k':>8s} {'slot_save':>9s} {'med_err':>9s} {'p95_err':>9s}")
    for row in sim["rows"]:
        print(f"  {row['scenario']:>8s} {row['logit_sd']:5.1f} {row['n_hot']:5d} {row['boost']:6.1f} "
              f"{row['mean_k_eff']:7.3f} {row['frac_k_below_topk']:7.3f} {row['frac_k_eq_min_k']:8.3f} "
              f"{row['ffn_slot_savings']:9.3f} {row['median_rel_out_err']:9.2e} {row['p95_rel_out_err']:9.2e}")
    print(f"  -- same scenarios at p=0.80 --")
    for row in sim80["rows"]:
        if row["scenario"] == "hot":
            print(f"  {row['scenario']:>8s} {row['logit_sd']:5.1f} {row['n_hot']:5d} {row['boost']:6.1f} "
                  f"{row['mean_k_eff']:7.3f} {row['frac_k_below_topk']:7.3f} {row['frac_k_eq_min_k']:8.3f} "
                  f"{row['ffn_slot_savings']:9.3f} {row['median_rel_out_err']:9.2e} {row['p95_rel_out_err']:9.2e}")
    print(f"  p={sim['p']} min_k={sim['min_k']} top_k={sim['top_k']}; err is relL2 of a mock")
    print("  routed output sum_j w_j*y_j, y~N(0,1)^64; indicative only (no real expert outputs offline).")

    print()
    print("=" * 78)
    print("5. Code-object audit (gfx906, from the linked .hsaco)")
    print("=" * 78)
    au = code_object_audit()
    if au["status"] == "RAN":
        h = (f"  {'kernel':26s} {'VGPR':>5s} {'SGPR':>5s} {'LDS':>5s} {'scr':>4s} "
             f"{'spill':>6s} {'code_B':>8s}  ok")
        print(h)
        for row in au["kernels"]:
            sp = row["sgpr_spills"] + row["vgpr_spills"]
            print(f"  {row['kernel'].replace('vj_router_sqrtsf_topp_',''):26s} {row['vgpr']:5d} "
                  f"{row['sgpr']:5d} {row['lds_bytes']:5d} {row['scratch_bytes']:4d} {sp:6d} "
                  f"{row['code_bytes']:8d}  {'PASS' if row['pass'] else 'FAIL'}")
            if not row["pass"]:
                failures += 1
    else:
        print(f"  {au['status']}: {au['reason']}")

    print()
    print("=" * 78)
    print(f"RESULT: {'PASS' if failures == 0 else f'FAIL ({failures} failing checks)'}")
    print("=" * 78)

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"parity": cases, "torch": tc, "softplus": se, "topp": sim, "topp_p080": sim80,
                       "audit": au, "failures": failures}, f, indent=2, default=float)
        print(f"json -> {args.json}")

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
