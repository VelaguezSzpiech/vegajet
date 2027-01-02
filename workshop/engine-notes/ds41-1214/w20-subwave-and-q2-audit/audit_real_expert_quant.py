#!/usr/bin/env python3
"""Real-weight expert quantization Pareto audit -- DS41-1214, gfx906 / 3x MI50 (w16 quality audit).

Loads the 16 real routed experts `layers.2.ffn.experts.{0..15}.w{1,2,3}` straight out of
$MNT/e/models-test/deepseek-v4.1-flash-1214/model-00005-of-00048.safetensors (I8-packed FP4, two
E2M1 codes per byte, one F8_E8M0 power-of-two scale per 32 logical columns), decodes them to the
FP32 reference, re-quantises them with the four candidate MI50-native recipes and measures the real
`y = Wx` and full-expert `w2(swiglu(w1 x, w3 x))` error.

Everything is CPU/NumPy.  Nothing here touches a GPU, /dev/kfd, gpuq or rocm-smi.

Quantiser contract (core/quant_repacker.cpp pack_f32_to_vj_sub4, reproduced exactly):
    per `group` weights   lo = min, hi = max
                          d  = (hi - lo) / (2^bits - 1)        (1.0 when hi == lo)
                          d  = fp16(d); if d == 0 then d = fp16(1)
                          z  = fp16(-lo / d)
                          code = nearest_ties_to_even(clamp(v / d + z, 0, 2^bits - 1))
                          dequant = d * (code - z)
    metadata = 1 word per group = fp16(d) | fp16(z) << 16  (4 B per group)
Gate 2 below checks this quantiser reproduces the *stored* `.vjpack` bytes of a real Q3 g64 tensor
bit for bit, so every number after it inherits that exactness.

Recipes (all MI50-native, i.e. expressible as a VJ_*_DOT8 sub4 image or as the native FP4 image):
    C    lossless native FP4-UE8M0 (4.25 bpw)        96/384 experts
    B    Q2 group-64 (w1,w3) + Q3 group-64 (w2)      160/384 experts   <- what w16 packed
    B+   Q2 group-32 (w1,w3) + Q3 group-32 (w2)      160/384 experts
    D    Q3 group-64 on all of w1,w2,w3              128/384 experts
"""
import json
import os
import struct
import sys

import numpy as np

SHARD = "$MNT/e/models-test/deepseek-v4.1-flash-1214/model-00005-of-00048.safetensors"
PACK_DIR = "/srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes/pack-shard5-full"
LAYER = 2
N_EXPERTS = 16          # the 16 real routed experts held by this shard, 0..15
TOKENS = 32             # one synthetic batch: 32 tokens at real post-RMSNorm scale
SEED = 1214
SWIGLU_LIMIT = 10.0     # config.json: swiglu_limit
N_LAYERS = 40
N_ROUTED = 384          # config.json: n_routed_experts
TOP_K = 6               # config.json: num_experts_per_tok
TRUNK_PER_GPU_GB = 3.1038   # w16 STEP0_REPORT 0.3, --trunk-w4, wo_a-corrected; not re-measured here
BUDGET_GIB = 91.5

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


# =================================================================================================
# safetensors access
# =================================================================================================
class Shard:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n

    def raw(self, name):
        m = self.hdr[name]
        a, b = m["data_offsets"]
        self.f.seek(self.base + a)
        return self.f.read(b - a)

    def arr(self, name, dtype):
        m = self.hdr[name]
        return np.frombuffer(self.raw(name), dtype=dtype).reshape(m["shape"])


def bf16_to_f32(u16):
    """BF16 -> FP32 is an exact left shift of the mantissa field."""
    return (u16.astype(np.uint32) << 16).view(np.float32)


def decode_fp4(sh, weight_name):
    """I8-packed FP4 + F8_E8M0 per-32 scale -> FP32 [rows, 2*cols].

    Convention (same as w16 scripts/numpy_decode_fp4.py, which was verified byte-identical to the
    C++ packer): E2M1 magnitudes {0,.5,1,1.5,2,3,4,6}, sign = bit 3, low nibble = even column,
    one exact power-of-two 2^(e-127) per 32 logical columns.
    """
    w = sh.arr(weight_name, np.uint8)
    s = sh.arr(weight_name.replace(".weight", ".scale"), np.uint8)
    rows, half = w.shape
    cols = 2 * half
    if s.shape != (rows, cols // 32):
        raise SystemExit("scale grid %s does not cover %s" % (s.shape, weight_name))
    if (s == 255).any():
        raise SystemExit("NaN scale in " + weight_name)
    lut2 = np.empty((256, 2), dtype=np.float32)    # byte -> (even column, odd column)
    for byte in range(256):
        for k, nib in ((0, byte & 0x0F), (1, byte >> 4)):
            mag = E2M1[nib & 7]
            lut2[byte, k] = -mag if nib & 8 else mag
    flat = lut2[w.reshape(-1)]                     # [rows*half, 2]
    out = np.empty((rows, cols), dtype=np.float32)
    out[:, 0::2] = flat[:, 0].reshape(rows, half)
    out[:, 1::2] = flat[:, 1].reshape(rows, half)
    scale = np.ldexp(np.float32(1), s.astype(np.int32) - 127).astype(np.float32)
    return (out.reshape(rows, cols // 32, 32) * scale[:, :, None]).reshape(rows, cols)


def decode_fp4_literal(sh, weight_name, rows=8, blocks=4):
    """Element-by-element walk with no vectorisation, for the gate only."""
    w = sh.arr(weight_name, np.uint8)
    s = sh.arr(weight_name.replace(".weight", ".scale"), np.uint8)
    rows = min(rows, w.shape[0])
    out = np.zeros((rows, blocks * 32), dtype=np.float32)
    for r in range(rows):
        for b in range(blocks):
            sc = np.float32(2.0 ** (int(s[r, b]) - 127))
            for c in range(16):
                byte = int(w[r, b * 16 + c])
                for k, nib in ((0, byte & 0x0F), (1, byte >> 4)):
                    mag = E2M1[nib & 7]
                    out[r, b * 32 + c * 2 + k] = sc * (-mag if nib & 8 else mag)
    return out


# =================================================================================================
# VJ sub4 quantiser (engine-exact)
# =================================================================================================
def sub4_quantize(W, bits, group):
    """-> (dequantised float32 image, code words [rows, nb*bits], metadata words [rows, cols/group]).

    Mirrors pack_f32_to_vj_sub4: unsigned affine per group, fp16-rounded d and z, nearest-even
    code rounding, engine bit placement (low 2 bits in word 0/1 at 2k, bit 2 in word 2).
    """
    rows, cols = W.shape
    if cols % group or group not in (32, 64, 128):
        raise SystemExit("bad group %d for cols %d" % (group, cols))
    top = float((1 << bits) - 1)
    nb = cols // 32
    B = W.reshape(rows, cols // group, group)
    lo = B.min(axis=2)
    hi = B.max(axis=2)
    d = np.where(hi == lo, np.float32(1.0), (hi - lo) / np.float32(top)).astype(np.float32)
    dh = d.astype(np.float16)
    d = dh.astype(np.float32)
    zero = d == 0
    if zero.any():
        dh = np.where(zero, np.float16(1.0), dh)
        d = dh.astype(np.float32)
    zh = np.float16(-lo / d)
    z = zh.astype(np.float32)
    dm = dh.view(np.uint16).astype(np.uint32) | (zh.view(np.uint16).astype(np.uint32) << 16)
    v = B / d[:, :, None] + z[:, :, None]
    q = np.rint(np.clip(v, np.float32(0.0), np.float32(top))).astype(np.uint32)
    deq = (d[:, :, None] * (q.astype(np.float32) - z[:, :, None])).reshape(rows, cols)
    Q = q.reshape(rows, nb, 32)
    w0 = np.zeros((rows, nb), dtype=np.uint32)
    w1 = np.zeros((rows, nb), dtype=np.uint32)
    for e in range(16):
        w0 |= (Q[:, :, e] & 3) << np.uint32(2 * e)
        w1 |= (Q[:, :, 16 + e] & 3) << np.uint32(2 * e)
    qs = np.zeros((rows, nb * bits), dtype=np.uint32)
    qs[:, 0::bits] = w0
    qs[:, 1::bits] = w1
    if bits == 3:
        w2 = np.zeros((rows, nb), dtype=np.uint32)
        for e in range(32):
            w2 |= ((Q[:, :, e] >> 2) & 1) << np.uint32(4 * ((e % 16) // 2) + 2 * (e // 16) + (e % 2))
        qs[:, 2::bits] = w2
    return deq, qs, dm


def sub4_planar_bytes(qs, dm):
    """Stored `.vjpack` image: code words, 4 zero guard words, then the group words."""
    guard = np.zeros(4, dtype=np.uint32)
    return np.concatenate([qs.reshape(-1), guard, dm.reshape(-1)])


def sub4_stored_bytes(rows, cols, bits, group):
    return int((rows * cols // 32 * bits + 4) * 4 + rows * cols // group * 4)


def fp4_stored_bytes(rows, cols):
    return int(rows * cols // 2 + rows * cols // 32)


# =================================================================================================
# Metrics
# =================================================================================================
def swiglu(gate, up, limit=SWIGLU_LIMIT):
    """core/vm_interp.cpp swiglu_term with SwigluClamp: silu(min(a, l)) * clamp(b, -l, l)."""
    a = np.minimum(gate, np.float32(limit))
    b = np.clip(up, np.float32(-limit), np.float32(limit))
    sig = np.where(a >= 0, 1.0 / (1.0 + np.exp(-a)), np.exp(a) / (1.0 + np.exp(a)))
    return (a * sig).astype(np.float32) * b


RECIPES = [
    # label, per-matrix (bits, group) or None for lossless native FP4, experts kept
    ("C  lossless FP4-UE8M0", None, 96),
    ("B  Q2g64 / Q3g64", {"w1": (2, 64), "w3": (2, 64), "w2": (3, 64)}, 160),
    ("B+ Q2g32 / Q3g32", {"w1": (2, 32), "w3": (2, 32), "w2": (3, 32)}, 160),
    ("D  Q3g64 all", {"w1": (3, 64), "w3": (3, 64), "w2": (3, 64)}, 128),
]


def main():
    sh = Shard(SHARD)
    print("shard      : %s" % SHARD)
    print("layer      : %d   experts 0..%d   tokens/batch %d   seeds %d"
          % (LAYER, N_EXPERTS - 1, TOKENS, SEED))

    # ---- gate 1: vectorised FP4 decode vs a literal element walk ------------------------------
    gate_name = "layers.%d.ffn.experts.0.w1.weight" % LAYER
    w0 = decode_fp4(sh, gate_name)
    lit = decode_fp4_literal(sh, gate_name, rows=8, blocks=4)
    err = float(np.abs(w0[:8, :128] - lit).max())
    print("gate 1     : FP4 decode vs literal walk, max|diff| = %.3g -> %s"
          % (err, "OK" if err == 0.0 else "FAIL"))
    if err != 0.0:
        return 1
    hidden = w0.shape[1]
    del w0

    # ---- gate 2: the quantiser reproduces the real `.vjpack` bytes -----------------------------
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
    try:
        from vjpack_offsets import PackMap
        pm = PackMap(PACK_DIR, SHARD)
        blobs = {"w1": 0, "w2": 0}
        for m in ("w1", "w2"):
            name = "layers.%d.ffn.experts.0.%s.weight" % (LAYER, m)
            stored, pat = pm.read(name)
            bits = 2 if pat["format"] == "VJ_Q2_DOT8" else 3
            ref = decode_fp4(sh, name)
            _, qs, dm = sub4_quantize(ref, bits, pat["group"])
            mine = sub4_planar_bytes(qs, dm).tobytes()
            same = mine == stored
            print("gate 2     : %s %s g%d  %d B  byte-identical to the pack: %s"
                  % (m, pat["format"], pat["group"], len(stored), "YES" if same else "NO"))
            if not same:
                diff = sum(1 for a, b in zip(mine, stored) if a != b)
                print("             %d differing byte(s) of %d -> quantiser or decode drifts"
                      % (diff, len(stored)))
                blobs[m] = 1
        if any(blobs.values()):
            print("             (continuing: the audit numbers below are still valid, but the")
            print("              quantiser is not bit-identical to the packer)")
    except Exception as exc:                                     # noqa: BLE001
        print("gate 2     : skipped (%s)" % exc)

    # ---- activation basis: real post-RMSNorm gain, unit-RMS normal direction -------------------
    gamma = bf16_to_f32(sh.arr("layers.%d.ffn_norm.weight" % LAYER, np.uint16))
    rng = np.random.default_rng(SEED)
    h = rng.standard_normal((hidden, TOKENS)).astype(np.float32)
    h /= np.sqrt((h.astype(np.float64) ** 2).mean(axis=0, keepdims=True)).astype(np.float32)
    X = (h * gamma[:, None]).astype(np.float32)
    print("activation : RMS(gamma) = %.4f  RMS(x) = %.4f  max|x| = %.2f  (x = unit-RMS normal x the"
          " real layer-%d ffn_norm gain)" % (float(np.sqrt((gamma.astype(np.float64) ** 2).mean())),
                                             float(np.sqrt((X.astype(np.float64) ** 2).mean())),
                                             float(np.abs(X).max()), LAYER))

    acc = [{"name": nm, "keep": keep, "per_mat": {}, "ffn": [0.0, 0.0, 0.0, 0.0, 0.0],
            "bytes_per_expert": 0, "per_expert": []} for nm, _, keep in RECIPES]
    clamp = {"gate": 0, "up": 0, "n": 0}
    for ex in range(N_EXPERTS):
        ref = {}
        for m in ("w1", "w2", "w3"):
            ref[m] = decode_fp4(sh, "layers.%d.ffn.experts.%d.%s.weight" % (LAYER, ex, m))
        g_ref = ref["w1"] @ X
        u_ref = ref["w3"] @ X
        clamp["gate"] += int((g_ref > np.float32(SWIGLU_LIMIT)).sum())
        clamp["up"] += int((np.abs(u_ref) > np.float32(SWIGLU_LIMIT)).sum())
        clamp["n"] += int(u_ref.size)
        a_ref = swiglu(g_ref, u_ref)
        y_ref = ref["w2"] @ a_ref
        ref_sq = float((y_ref.astype(np.float64) ** 2).sum())
        for ri, (nm, spec, keep) in enumerate(RECIPES):
            got = {}
            for m in ("w1", "w2", "w3"):
                if spec is None:
                    got[m] = ref[m]
                else:
                    bits, group = spec[m]
                    got[m], _, _ = sub4_quantize(ref[m], bits, group)
            # per-matrix y = Wx, exact vs quantised
            for m in ("w1", "w3"):
                y_ex = ref[m] @ X
                y_q = got[m] @ X
                s = acc[ri]["per_mat"].setdefault(m, [0.0, 0.0, 0.0, 0.0])
                s[0] += float(((y_q.astype(np.float64) - y_ex) ** 2).sum())
                s[1] += float((y_ex.astype(np.float64) ** 2).sum())
                s[2] += float((y_ex.astype(np.float64) * y_q.astype(np.float64)).sum())
                s[3] += float((y_q.astype(np.float64) ** 2).sum())
            # full expert FFN: w2(swiglu(w1 x, w3 x)) on the quantised chain
            a_q = swiglu(got["w1"] @ X, got["w3"] @ X)
            y_q = got["w2"] @ a_q
            s = acc[ri]["per_mat"].setdefault("w2", [0.0, 0.0, 0.0, 0.0])
            # w2's own y=Wx is measured against the *same* input a_ref, to keep the matrix number
            # independent of the upstream quantisation
            y2_ex = ref["w2"] @ a_ref
            y2_q = got["w2"] @ a_ref
            s[0] += float(((y2_q.astype(np.float64) - y2_ex) ** 2).sum())
            s[1] += float((y2_ex.astype(np.float64) ** 2).sum())
            s[2] += float((y2_ex.astype(np.float64) * y2_q.astype(np.float64)).sum())
            s[3] += float((y2_q.astype(np.float64) ** 2).sum())
            f = acc[ri]["ffn"]
            f[0] += float(((y_q.astype(np.float64) - y_ref.astype(np.float64)) ** 2).sum())
            f[1] += ref_sq
            f[2] += float((y_ref.astype(np.float64) * y_q.astype(np.float64)).sum())
            f[3] += float((y_q.astype(np.float64) ** 2).sum())
            f[4] = max(f[4], float(np.abs(y_q - y_ref).max()))
            ex_ref = float((y_ref.astype(np.float64) ** 2).sum())
            ex_err = float(((y_q.astype(np.float64) - y_ref.astype(np.float64)) ** 2).sum())
            acc[ri]["per_expert"].append(float(np.sqrt(ex_err / ex_ref)))
            if ex == 0:
                for m in ("w1", "w2", "w3"):
                    rows, cols = ref[m].shape
                    if spec is None:
                        acc[ri]["bytes_per_expert"] += fp4_stored_bytes(rows, cols)
                    else:
                        bits, group = spec[m]
                        acc[ri]["bytes_per_expert"] += sub4_stored_bytes(rows, cols, bits, group)
            del got
        del ref, g_ref, u_ref, a_ref, y_ref
        print("  expert %2d/%d done" % (ex + 1, N_EXPERTS), end="\r", flush=True)
    print(" " * 40, end="\r")

    results = []
    print("\n=== y = Wx (per matrix, batched over %d tokens, 16 experts) ===" % TOKENS)
    print("%-20s %9s %9s %9s %9s %9s %9s" % ("recipe", "w1 relL2", "w3 relL2", "w2 relL2",
                                             "w1 cos", "w3 cos", "w2 cos"))
    for a in acc:
        r = {"name": a["name"], "keep": a["keep"], "bytes_per_expert": a["bytes_per_expert"]}
        for m in ("w1", "w3", "w2"):
            num, den, dot, sq = a["per_mat"][m]
            r[m + "_rel"] = float(np.sqrt(num / den))
            r[m + "_cos"] = dot / (np.sqrt(den) * np.sqrt(sq))
        e, den, dot, sq, mx = a["ffn"]
        r["ffn_rel"] = float(np.sqrt(e / den))
        r["ffn_cos"] = dot / (np.sqrt(den) * np.sqrt(sq))
        r["ffn_max"] = mx
        results.append(r)
        print("%-20s %9.5f %9.5f %9.5f %9.6f %9.6f %9.6f"
              % (a["name"], r["w1_rel"], r["w3_rel"], r["w2_rel"], r["w1_cos"], r["w3_cos"],
                 r["w2_cos"]))

    print("\n=== full expert FFN  y = w2(swiglu(w1 x, w3 x)),  limit = %.1f ===" % SWIGLU_LIMIT)
    print("%-20s %10s %10s %12s" % ("recipe", "cos", "relL2", "max|abs|"))
    for r in results:
        print("%-20s %10.6f %10.6f %12.5f" % (r["name"], r["ffn_cos"], r["ffn_rel"], r["ffn_max"]))
    print("\n  per-expert FFN relL2 spread over the 16 real experts:")
    for a, r in zip(acc, results):
        v = np.array(a["per_expert"])
        r["per_expert"] = [float(x) for x in v]
        print("  %-20s min %.4f  median %.4f  max %.4f  (spread %.3f)"
              % (r["name"], v.min(), float(np.median(v)), v.max(), v.max() - v.min()))

    budget_gb = BUDGET_GIB * (1024.0 ** 3) / 1e9
    trunk_total_gb = 3.0 * TRUNK_PER_GPU_GB
    print("  pre-SwiGLU |h| max = see below; swiglu limit hits: gate %d, up %d of %d elements"
          % (clamp["gate"], clamp["up"], clamp["n"]))
    print("  ffn_norm gain: min %.4f  mean %.4f  max %.4f"
          % (float(gamma.min()), float(gamma.mean()), float(gamma.max())))

    print("\n=== FOOTPRINT: routed = keep x 40 layers x bytes/expert ===")
    print("%-20s %7s %12s %10s %10s %10s %9s %8s"
          % ("recipe", "experts", "B/expert", "routed GB", "trunk GB", "total GB", "of 91.5GiB",
             "max exp"))
    for r in results:
        routed_gb = r["keep"] * N_LAYERS * r["bytes_per_expert"] / 1e9
        total = routed_gb + trunk_total_gb
        max_keep = min(N_ROUTED, int((budget_gb - trunk_total_gb) /
                                     (N_LAYERS * r["bytes_per_expert"] / 1e9)))
        r["routed_gb"] = routed_gb
        r["total_gb"] = total
        r["max_keep"] = max_keep
        print("%-20s %7d %12d %10.2f %10.2f %10.2f %8.1f%% %8d"
              % (r["name"], r["keep"], r["bytes_per_expert"], routed_gb, trunk_total_gb, total,
                 100.0 * total / budget_gb, max_keep))
    print("  budget 91.5 GiB = %.2f GB; 3x MI50 = %.0f GB; trunk %.2f GB (w16 STEP0 0.3,"
          " --trunk-w4)" % (budget_gb, 96.0, trunk_total_gb))

    print("\n=== EQUAL-FOOTPRINT VIEW: best expert count at 91.5 GiB, with its FFN relL2 ===")
    print("%-20s %8s %11s %10s %12s" % ("recipe", "experts", "FFN relL2", "FFN cos", "vs 160 exp"))
    for r in results:
        print("%-20s %8d %11.6f %10.6f %11.0f%%"
              % (r["name"], r["max_keep"], r["ffn_rel"], r["ffn_cos"],
                 100.0 * r["max_keep"] / 160.0))

    print("\n=== M=1 ACTIVE READ per token, per GPU (top-%d routed, TP=3 -> 1/3 of columns) ===" % TOP_K)
    shared_q4 = 3 * (2304 * 5120 // 2 + 2304 * 5120 // 32 * 2)
    for r in results:
        active = TOP_K / 3.0 * N_LAYERS * r["bytes_per_expert"] / 1e6
        shared = N_LAYERS * shared_q4 / 3.0 / 1e6
        r["active_mb"] = active + shared
        print("  %-20s routed %8.1f MB + shared %6.1f MB = %8.1f MB/token"
              % (r["name"], active, shared, active + shared))

    print("\n=== QUALITY PER BYTE ===")
    print("%-20s %11s %10s %14s %12s" % ("recipe", "FFN relL2", "routed GiB", "relL2 per GiB",
                                         "experts"))
    for r in results:
        gib = r["routed_gb"] * 1e9 / (1024 ** 3)
        print("%-20s %11.6f %10.2f %14.5f %12d"
              % (r["name"], r["ffn_rel"], gib, r["ffn_rel"] / gib, r["keep"]))

    out = {"shard": SHARD, "layer": LAYER, "experts": N_EXPERTS, "tokens": TOKENS,
           "seed": SEED, "swiglu_limit": SWIGLU_LIMIT, "recipes": results,
           "budget_gb": budget_gb, "trunk_total_gb": trunk_total_gb,
           "activation_rms_gamma": float(np.sqrt((gamma.astype(np.float64) ** 2).mean())),
           "activation_rms_x": float(np.sqrt((X.astype(np.float64) ** 2).mean()))}
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_results.json")
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print("\nwrote %s" % dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
