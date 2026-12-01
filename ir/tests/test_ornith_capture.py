# SPDX-License-Identifier: AGPL-3.0-only
"""Independent NumPy oracle-format fixtures. No adapter/interpreter imports.

Files are temporary sparse planes, not model data. D=3072 and 123 uint4 IQ2
rows remain fixed for MoE; attention keeps 256-D heads, 272-byte KV cache rows,
8704-F32 QKV and 4096-byte mid dump extents even with smaller projections.
"""
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    print('SKIP: NumPy is required for independent reference fixtures')
    raise SystemExit(77)

F = np.float32
EXE = sys.argv[1]
RUNS = 0


def check(root, stage, m=1, code=0, contains="PASS ornith", mode=None):
    global RUNS
    args = [EXE, "ornith", str(root), stage, str(m)] + (mode or ["tolerance", "0.0002", "0.0002"])
    result = subprocess.run(args, text=True, capture_output=True, timeout=60)
    text = result.stdout + result.stderr
    assert result.returncode == code and contains in text, (args, result.returncode, text)
    RUNS += 1
    return text


def raw(path, a, extent=None):
    a = np.asarray(a)
    with open(path, "wb") as f:
        f.write(a.tobytes())
        if extent is not None:
            assert a.nbytes <= extent
            f.truncate(extent)


def manifest(root, d, ff=32, pos=3, heads=2):
    v = dict(D=d, local_ff=ff, gqa_il=3, pos0=pos, eps="1e-6", rope_base=10000,
             gqa_n_q_local=heads, gqa_n_kv_local=1, gqa_head_dim=256, gqa_rot_dim=64,
             dn_d8_w_stride=256, dn_d8_s_stride=256, m_list="1,5")
    for key, rows, cols in [("gdn_qkv", 10304, d), ("ssm_out", d, 4096),
                            ("gqa_qkv", 512*(heads+1), d), ("gqa_o", d, heads*256),
                            ("sh_gu", 64, d), ("sh_dn", d, 32)]:
        v[key+"_rows"] = rows
        v[key+"_cols"] = cols
        v[key+"_stride"] = ((cols//2+255)//256 | 1)*256
    (root/"weights").mkdir(parents=True)
    save_manifest(root, v)
    return v


def save_manifest(root, v):
    (root/"manifest.txt").write_text("".join(f"{k}={x}\n" for k, x in v.items()))


def q4(root, meta, name, dims, seed):
    rows, cols = meta[dims+"_rows"], meta[dims+"_cols"]
    rng = np.random.default_rng(seed)
    # First 32-column block is dense, others zero: non-square layouts, both
    # nibble halves, nonzero offsets and deliberately nonzero stride padding.
    codes = np.zeros((rows, cols//32, 32), np.uint8)
    codes[:, 0] = rng.integers(0, 16, (rows, 32), dtype=np.uint8)
    scales = np.zeros((rows, cols//32), dtype="<f2")
    offsets = scales.copy()
    scales[:, 0] = F(1/128)
    offsets[:, 0] = F(-7/128)
    packed = codes[:, :, :16] | (codes[:, :, 16:] << 4)
    qs = np.full((rows, meta[dims+"_stride"]), 0xD5, np.uint8)
    qs[:, :cols//2] = packed.reshape(rows, -1)
    dm = np.stack([scales, offsets], axis=-1)
    raw(root/"weights"/(name+"_qs.bin"), qs)
    raw(root/"weights"/(name+"_dm.bin"), dm)
    weights = (codes.astype(F)*scales[:, :, None].astype(F) + offsets[:, :, None].astype(F)).reshape(rows, cols)
    return weights, offsets.astype(F)


def quant(x, half=False):
    blocks = np.asarray(x, dtype=F).reshape(-1, 32)
    maxima = np.max(np.abs(blocks), axis=1)
    inv = np.divide(F(127), maxima, out=np.zeros_like(maxima), where=maxima != 0)
    scale = maxima/F(127)
    q = np.clip(np.rint(blocks*inv[:, None]), -127, 127).astype(np.int8)
    if half:
        scale = scale.astype("<f2").astype(F)
    decoded = (q.astype(F)*scale[:, None]).reshape(x.shape)
    ds = np.stack([scale, blocks.sum(axis=1)], axis=-1).astype("<f4")
    return decoded, q, ds


def write_q8(root, m, tag, stag, x, extent):
    decoded, q, ds = quant(x)
    raw(root/f"m{m}_{tag}.bin", q, m*extent)
    raw(root/f"m{m}_{stag}.bin", ds, m*extent//32*8)
    return decoded, ds[:, 1].reshape(m, -1)


def project(x, weight, orig_sums):
    w, offset = weight
    decoded_sums = x.reshape(x.shape[0], -1, 32).sum(axis=-1)
    return (x.astype(np.float64) @ w.T.astype(np.float64) +
            (orig_sums-decoded_sums).astype(np.float64) @ offset.T.astype(np.float64)).astype(F)


def sigmoid(x):
    return F(1)/(F(1)+np.exp(-x))


def norm_rope(x, norm, pos):
    y = (x / np.sqrt(np.mean(x.astype(np.float64)**2, axis=-1, keepdims=True)+1e-6)).astype(F)*norm
    angle = np.arange(pos, pos+x.shape[0])[:, None, None] * 10000.0**(-np.arange(32)[None, None, :]/32)
    a, b = y[:, :, :32].copy(), y[:, :, 32:64].copy()
    y[:, :, :32] = a*np.cos(angle)-b*np.sin(angle)
    y[:, :, 32:64] = a*np.sin(angle)+b*np.cos(angle)
    return y


def cache_file(root, m, tag, values):
    decoded, q, ds = quant(values, half=True)
    with open(root/f"m{m}_{tag}.bin", "wb") as f:
        for i in range(len(values)):
            f.write(ds[i*8:(i+1)*8, 0].astype("<f2").tobytes())
            f.write(q[i*8:(i+1)*8].tobytes())
    return decoded


def attention_fixture(root, zero=False):
    v = manifest(root, 32)
    wq = q4(root, v, "l3_gqa_qkv", "gqa_qkv", 11)
    wo = q4(root, v, "l3_gqa_o", "gqa_o", 23)
    norm = np.linspace(.8, 1.2, 256, dtype=F)
    raw(root/"weights/l3_q_norm.bin", norm)
    raw(root/"weights/l3_k_norm.bin", norm[::-1].copy())
    rng = np.random.default_rng(515)
    for m in (1, 5):
        src = rng.normal(0, .3, (m, 32)).astype(F)
        if zero:
            src.fill(0)
        x, sums = write_q8(root, m, "gqa_xq8", "gqa_xds", src, 32)
        qkv = project(x, wq, sums)
        raw(root/f"m{m}_gqa_qkv.bin", qkv, m*8704*4)
        qg = qkv[:, :1024].reshape(m, 2, 512)
        q = norm_rope(qg[:, :, :256], norm, 3)
        k = norm_rope(qkv[:, 1024:1280].reshape(m, 1, 256), norm[::-1], 3)
        vv = qkv[:, 1280:].reshape(m, 1, 256)
        oldk = rng.normal(0, .2, (3, 1, 256)).astype(F)
        oldv = rng.normal(0, .2, (3, 1, 256)).astype(F)
        if zero:
            oldk.fill(0)
            oldv.fill(0)
        oldk = cache_file(root, m, "gqa_k_cache", oldk)
        oldv = cache_file(root, m, "gqa_v_cache", oldv)
        k = np.concatenate([oldk, quant(k, True)[0]], axis=0)[:, 0]
        vv = np.concatenate([oldv, quant(vv, True)[0]], axis=0)[:, 0]
        scores = np.einsum("mhd,td->mht", q, k)*F(.0625)
        for t in range(m):
            scores[t, :, 3+t+1:] = -np.inf
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        mid = (np.einsum("mht,td->mhd", probs, vv)*sigmoid(qg[:, :, 256:])).reshape(m, 512)
        dqmid, sums = write_q8(root, m, "gqa_mid_q8", "gqa_mid_ds", mid, 4096)
        raw(root/f"m{m}_gqa_partial_out.bin", project(dqmid, wo, sums))
    return v


# Literal IQ2_S grid entries 0..3, independently known byte vectors. Alternate
# signs/scales in every subblock and both gate/up planes; later decoder test
# exercises all 1024 grid indices through an inverse packing roundtrip.
GRID = np.array([[8]*8, [43]+[8]*7, [25, 25]+[8]*6, [8, 43]+[8]*6], dtype=F)


def iq2_expert(e, ff):
    merged = np.zeros((ff, 1968), np.uint8)
    decoded = []
    for up in (False, True):
        weights = np.empty((ff, 3072), F)
        for r in range(ff):
            for sb in range(12):
                scale = F((1+(r+sb+e)%3)/(16384 if up else 8192))
                merged[r, 1920+sb*4+int(up)*2:1922+sb*4+int(up)*2] = np.frombuffer(struct.pack("<e", scale), np.uint8)
                for block in range(8):
                    bi = sb*8+block
                    scales = ((r+block+e)%8) | (((sb+3+int(up))%8)<<4)
                    merged[r, 1536+bi*4+int(up)*2+1] = scales
                    for j in range(4):
                        index = (r+sb+j+int(up))%4
                        signs = ((e*13+r*7+bi*3+j*29)&255)
                        off = bi*16+int(up)*8+j*2
                        merged[r, off:off+2] = [index, signs]
                        sign = np.where((signs >> np.arange(8)) & 1, -1, 1)
                        ds = scale*F(.5+((scales >> (4*(j//2)))&15))*F(.25)
                        weights[r, sb*256+block*32+j*8:sb*256+block*32+j*8+8] = GRID[index]*sign*ds
        decoded.append(weights)
    return merged, decoded


def sparse(path, size):
    with open(path, "wb") as f:
        f.truncate(size)


def moe_fixture(root):
    d, ff = 3072, 32
    v = manifest(root, d, ff)
    gu = q4(root, v, "l0_sh_gu", "sh_gu", 35)
    dn = q4(root, v, "l0_sh_dn", "sh_dn", 36)
    router = np.zeros((256, 3200), dtype="<f2")
    router[:, 0] = (np.arange(256)%37)/F(64)
    # The first eight experts have distinct, largest logits; no tie ambiguity.
    router[:8, 0] = np.arange(8)/F(16)+F(1)
    raw(root/"weights/l0_router_f16.bin", router)
    shgate = np.zeros(d, F)
    shgate[0:3] = [.4, -.1, .2]
    raw(root/"weights/l0_sh_gate.bin", shgate)
    sparse(root/"weights/l0_gu_iq2s.bin", 256*ff*1968)
    sparse(root/"weights/l0_dn_d8_w.bin", 256*d*256)
    sparse(root/"weights/l0_dn_d8_s.bin", 256*d*256)
    experts = []
    for e in range(8):
        merged, (gate, up) = iq2_expert(e, ff)
        with open(root/"weights/l0_gu_iq2s.bin", "r+b") as f:
            f.seek(e*ff*1968)
            f.write(merged.tobytes())
        codes = ((np.arange(d)[:, None]+np.arange(ff)[None, :]+e)%16).astype(np.uint8)
        levels = np.array([4, 12, 20, 28, 36, 44, 52, 62], F)[codes&7]*np.where(codes&8, -1, 1)
        scales = ((np.arange(d)%3+1)/F(4096)).astype(F)
        down = (levels*scales[:, None]).astype(F)
        w = np.zeros((d, 256), np.uint8)
        w[:, :16] = codes[:, :16] | (codes[:, 16:] << 4)
        # Embedded scale region is in w too. s.bin is a view starting at w+16,
        # with the same stride, not a second disk block format.
        w[:, 16:20] = scales.view(np.uint8).reshape(d, 4)
        s = np.zeros_like(w)
        s[:, :4] = w[:, 16:20]
        for tag, a in [("w", w), ("s", s)]:
            with open(root/f"weights/l0_dn_d8_{tag}.bin", "r+b") as f:
                f.seek(e*d*256)
                f.write(a.tobytes())
        experts.append((gate, up, down))
    rng = np.random.default_rng(69)
    for m in (1, 5):
        xn = rng.normal(0, .25, (m, d)).astype(F)
        xn[:, 0] = np.linspace(.8, 1.2, m)
        raw(root/f"m{m}_moe_xnorm.bin", xn)
        x, sums = write_q8(root, m, "moe_xq8", "moe_xds", xn, d)
        logits = (xn.astype(np.float64) @ router[:, :d].T.astype(np.float64)).astype(F)
        ids = np.argsort(-logits, axis=-1, kind="stable")[:, :8].astype("<u4")
        selected = np.take_along_axis(logits, ids, axis=1)
        probs = np.exp(selected-selected.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        raw(root/f"m{m}_moe_router_logits.bin", logits)
        raw(root/f"m{m}_moe_top_ids.bin", ids)
        raw(root/f"m{m}_moe_top_w.bin", probs.astype("<f4"))
        shared = project(x, gu, sums)
        h = shared[:, :32]*sigmoid(shared[:, :32])*shared[:, 32:]*sigmoid(xn @ shgate)[:, None]
        qh = quant(h)[0]
        shared = project(qh, dn, h.reshape(m, -1, 32).sum(axis=-1))
        out = np.zeros((m, d), F)
        for t in range(m):
            for slot, e in enumerate(ids[t]):
                gate, up, down = experts[e]
                g = (x[t].astype(np.float64) @ gate.T.astype(np.float64)).astype(F)
                u = (x[t].astype(np.float64) @ up.T.astype(np.float64)).astype(F)
                h = quant(g*sigmoid(g)*u)[0]
                y = (h.astype(np.float64) @ down.T.astype(np.float64)).astype(F)
                out[t] += y*probs[t, slot]
        raw(root/f"m{m}_moe_partial_out.bin", out+shared)
    return v


def mutate(path, stage, root, contains, index=0, fmt="f", value=9.0, code=1):
    with open(path, "r+b") as f:
        f.seek(index*struct.calcsize(fmt))
        old = f.read(struct.calcsize(fmt))
        f.seek(index*struct.calcsize(fmt))
        f.write(struct.pack("<"+fmt, value))
    check(root, stage, code=code, contains=contains)
    with open(path, "r+b") as f:
        f.seek(index*struct.calcsize(fmt))
        f.write(old)


def main():
    # CTest's working directory isolates fixture storage from shared system tmp.
    with tempfile.TemporaryDirectory(prefix="ornith-capture-", dir=os.getcwd()) as temp:
        base = Path(temp)
        att = base/"attention"
        meta = attention_fixture(att)
        for m in (1, 5):
            check(att, "attention", m, contains="compared=4")
        exact = base/"exact"
        attention_fixture(exact, zero=True)
        check(exact, "attention", mode=["exact"])
        for stage in ("ffn", "gdn"):
            check(att, stage, code=3, contains="unsupported:")
        check(att, "nonsense", code=2, contains="unknown Ornith stage")
        check(att, "attention", m=16, code=2, contains="m_list")
        check(att, "attention", mode=["tolerance", "nan", "0"], code=2, contains="invalid tolerance")
        check(att, "attention", mode=["tolerance", "-1", "0"], code=2, contains="invalid tolerance")
        for tag, message in [("gqa_qkv", "tensor=gqa_qkv layer=3 index=0"),
                             ("gqa_partial_out", "tensor=gqa_partial_out layer=3 index=0")]:
            mutate(att/f"m1_{tag}.bin", "attention", att, message)
        mutate(att/"m1_gqa_mid_q8.bin", "attention", att, "tensor=gqa_mid_dequant", fmt="b", value=127)
        mutate(att/"m1_gqa_mid_ds.bin", "attention", att, "tensor=gqa_mid_sum", index=1)
        mutate(att/"m1_gqa_k_cache.bin", "attention", att, "tensor=gqa_mid_dequant", fmt="e", value=100)
        mutate(att/"weights/l3_q_norm.bin", "attention", att, "invalid tensor binding", value=float("nan"), code=2)
        p = att/"weights/l3_gqa_qkv_dm.bin"
        payload = p.read_bytes()
        p.write_bytes(payload[:-1])
        check(att, "attention", code=2, contains="wrong-sized plane")
        p.write_bytes(payload+b"x")
        check(att, "attention", code=2, contains="wrong-sized plane")
        p.write_bytes(payload)
        original = (att/"manifest.txt").read_text()
        for bad in [original+"D=32\n", original.replace("D=32", "D=-32"),
                    original.replace("D=32", "D=4294967296"), original.replace("m_list=1,5", "m_list=1,1"),
                    original.replace("gqa_qkv_stride=256", "gqa_qkv_stride=1")]:
            (att/"manifest.txt").write_text(bad)
            check(att, "attention", code=2, contains="replay error:")
        (att/"manifest.txt").write_text(original)
        meta["gqa_n_kv_local"] = 2
        save_manifest(att, meta)
        check(att, "attention", code=3, contains="unsupported:")
        (att/"manifest.txt").write_text(original)
        mo = base/"moe"
        moe_fixture(mo)
        for m in (1, 5):
            check(mo, "moe", m, contains="compared=4")
        mutate(mo/"m1_moe_router_logits.bin", "moe", mo, "tensor=moe_router_logits layer=0 index=0")
        mutate(mo/"m1_moe_top_ids.bin", "moe", mo, "tensor=moe_top_ids layer=0 index=0", fmt="I", value=255)
        mutate(mo/"m1_moe_top_w.bin", "moe", mo, "tensor=moe_top_w layer=0 index=0")
        mutate(mo/"m1_moe_partial_out.bin", "moe", mo, "tensor=moe_partial_out layer=0 index=0")
        # Nonzero routed branch must affect final output, not merely be parsed.
        mutate(mo/"weights/l0_dn_d8_s.bin", "moe", mo, "tensor=moe_partial_out", value=1000000)
        p = mo/"weights/l0_gu_iq2s.bin"
        p.rename(p.with_suffix(".missing"))
        check(mo, "moe", code=2, contains="missing/wrong-sized plane")
        print(f"PASS Ornith capture: {RUNS} CLI checks; nonzero M=1/5 attention and MoE; exact zero case; malformed/unsupported/first mismatch")


if __name__ == "__main__":
    main()
