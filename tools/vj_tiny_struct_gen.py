#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Write a synthetic structural twin of a block-quantised sparse-MoE checkpoint.

The point of a twin is to exercise the pack path - container layout, hybrid block formats, expert pruning,
rotation, manifest - without the real checkpoint's 300 GiB. It is therefore *geometry driven*: everything it
writes comes from a spec JSON, so it names no model and hardcodes no architecture.

Spec (all sizes are the twin's, not a production model's)::

    {
      "arch": "twin", "seed": 7, "shards": 2,
      "hidden": 256, "layers": 2, "moe_inter": 128,
      "experts": 24, "experts_per_tok": 6, "shared_experts": 1,
      "vocab": 512, "q_lora": 64, "kv_lora": 64,
      "attn": {"heads": 8, "kv_heads": 1, "qk_nope": 32, "qk_rope": 16, "v_head": 32, "o_groups": 2},
      "router": {"scoring_func": "sqrtsoftplus", "topk_method": "noaux_tc", "norm_topk_prob": true,
                 "routed_scaling_factor": 1.5, "rms_norm_eps": 1e-20},
      "trunk_quant":   {"codes": "F8_E4M3", "scale": "F32",  "block": [32, 32]},
      "expert_quant":  {"codes": "F4_E2M1", "scale": "F8_E8M0", "block": [1, 32]},
      "external_table": {"name": "model.engram_tables.embed_tokens.weight", "bytes": 1048576},
      "reference_tensor": "model.layers.0.mlp.experts.0.w1.weight"
    }

The twin's FP4 bank is generated the way a real one is stored: a per-32 power-of-two block scale (UE8M0) and
E2M1 codes for the nearest representable value. `reference_tensor` is additionally decoded to FP32 with numpy
into `reference_fp32.bin`, so a tool's decode can be compared with an independent implementation byte for byte.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np

E2M1_MAGNITUDES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
FP8_E4M3_MAX = 448.0


# --------------------------------------------------------------------------------------------- codecs
def fp8_e4m3_encode(x: np.ndarray) -> np.ndarray:
    """Encode FP32 to E4M3 bytes: exact for values representable in the format, nearest otherwise."""
    x = np.asarray(x, dtype=np.float32)
    sign = np.signbit(x)
    a = np.abs(x).astype(np.float64)
    a = np.minimum(a, FP8_E4M3_MAX)
    out = np.zeros(a.shape, dtype=np.uint8)
    exp = np.zeros(a.shape, dtype=np.int32)
    man = np.zeros(a.shape, dtype=np.int32)
    nz = a > 0
    frexp_m, frexp_e = np.frexp(a[nz])          # a = m * 2^e, m in [0.5, 1)
    e = frexp_e - 1                              # value = 1.f * 2^e
    m3 = np.floor((frexp_m * 2.0 - 1.0) * 8.0 + 0.5).astype(np.int32)
    carry = m3 >= 8
    m3 = np.where(carry, m3 // 8, m3)
    e = e + carry
    sub = e < -6                                 # subnormal range of E4M3
    m3 = np.where(sub, np.floor(a[nz] * 1024.0 + 0.5).astype(np.int32), m3)
    e = np.where(sub, -6, e)
    exp[nz] = np.clip(e + 7, 0, 15)
    man[nz] = np.clip(m3, 0, 7)
    out = ((exp.astype(np.uint8) << 3) | man.astype(np.uint8)) & 0x7F
    out = np.where(sign, out | 0x80, out)
    return out.astype(np.uint8)


def fp8_e4m3_decode(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=np.uint8)
    exp = ((b >> 3) & 0x0F).astype(np.int32)
    man = (b & 0x07).astype(np.float64)
    v = np.where(exp == 0, np.ldexp(man, -9), np.ldexp(1.0 + man / 8.0, exp - 7))
    return np.where(b & 0x80, -v, v).astype(np.float32)


def ue8m0_encode_mx(peak: np.ndarray, elem_max: float = 6.0) -> np.ndarray:
    """The UE8M0 byte a block-FP4 encoder chooses: the shared exponent that maps the block's largest magnitude
    onto the format's largest element.

    OCP MX defines X = (-1)^S * 2^(E-bias) * M with ELEM_MAX = 6 for E2M1, and the block's shared exponent is
    E = floor(log2(amax)) - emax where emax = floor(log2(ELEM_MAX)) = 2. That leaves amax/scale in [4, 8), so the
    block's largest value lands on code 6 and the rest of the block spreads over the codes below it - which is
    what makes the format worth 4 bits. Scaling by `amax` instead (the naive choice) would put almost every
    value below half a step and quantise the block to zeros.
    """
    peak = np.asarray(peak, dtype=np.float64)
    out = np.full(peak.shape, 127, dtype=np.uint8)
    ok = peak > 0
    _, e = np.frexp(peak[ok] / elem_max)         # peak/elem_max = m*2^e  ->  scale = 2^e
    out[ok] = np.clip(e + 127, 0, 254).astype(np.uint8)
    return out


def ue8m0_decode(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=np.uint8)
    return np.ldexp(1.0, b.astype(np.int32) - 127).astype(np.float32)


def fp4_encode_blocked(values: np.ndarray, block: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """FP32 rows -> (E2M1 codes packed two per byte, one UE8M0 scale per `block`)."""
    rows, cols = values.shape
    assert cols % block == 0, "the twin's block must divide the row"
    v = values.reshape(rows, cols // block, block)
    peak = np.abs(v).max(axis=2)
    scales = ue8m0_encode_mx(peak)
    s = ue8m0_decode(scales)[:, :, None]
    scaled = np.where(s > 0, v / np.where(s > 0, s, 1.0), 0.0)
    # Nearest of the eight magnitudes, ties to the smaller magnitude.
    dist = np.abs(scaled[..., None] - E2M1_MAGNITUDES)
    mag = np.argmin(dist, axis=-1).astype(np.uint8)
    code = mag | np.where(scaled < 0, 8, 0).astype(np.uint8)
    code = np.clip(code, 0, 15).astype(np.uint8).reshape(rows, cols)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).astype(np.uint8)
    return packed, scales.reshape(rows, cols // block)


def fp4_decode_blocked(codes: np.ndarray, scales: np.ndarray, block: int = 32) -> np.ndarray:
    rows, half = codes.shape
    cols = half * 2
    lo = codes & 0x0F
    hi = codes >> 4
    codes_full = np.empty((rows, cols), dtype=np.uint8)
    codes_full[:, 0::2] = lo
    codes_full[:, 1::2] = hi
    mag = E2M1_MAGNITUDES[codes_full & 0x07]
    val = np.where(codes_full & 0x08, -mag, mag).astype(np.float32)
    s = ue8m0_decode(scales)
    return (val.reshape(rows, cols // block, block) * s[:, :, None]).reshape(rows, cols).astype(np.float32)


# --------------------------------------------------------------------------------------------- writer
class ShardWriter:
    """Collects tensors and writes them as safetensors shards plus the index."""

    def __init__(self) -> None:
        self.entries: list[tuple[str, str, list[int], bytes]] = []

    def add(self, name: str, dtype: str, shape: list[int], payload: bytes) -> None:
        self.entries.append((name, dtype, shape, payload))

    def add_array(self, name: str, dtype: str, arr: np.ndarray) -> None:
        self.add(name, dtype, list(arr.shape), np.ascontiguousarray(arr).tobytes())

    def write(self, out_dir: str, shards: int) -> dict[str, str]:
        total = sum(len(e[3]) for e in self.entries)
        per = max(1, total // max(1, shards))
        buckets: list[list[tuple[str, str, list[int], bytes]]] = [[] for _ in range(max(1, shards))]
        acc, which = 0, 0
        for e in sorted(self.entries, key=lambda t: t[0]):
            if which < len(buckets) - 1 and acc >= per:
                which += 1
                acc = 0
            buckets[which].append(e)
            acc += len(e[3])
        weight_map: dict[str, str] = {}
        names = []
        for i, bucket in enumerate(buckets):
            if not bucket:
                continue
            fname = f"model-{i + 1:05d}-of-{len(buckets):05d}.safetensors"
            header, blob, off = {}, bytearray(), 0
            for name, dtype, shape, payload in bucket:
                header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(payload)]}
                blob += payload
                off += len(payload)
                weight_map[name] = fname
            text = json.dumps(header, separators=(",", ":")).encode()
            pad = (8 - (len(text) % 8)) % 8
            text += b" " * pad
            with open(os.path.join(out_dir, fname), "wb") as f:
                f.write(struct.pack("<Q", len(text)))
                f.write(text)
                f.write(blob)
            names.append(fname)
        with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=1, sort_keys=True)
        return weight_map


def main() -> int:
    ap = argparse.ArgumentParser(description="write a synthetic structural twin of a block-quantised MoE checkpoint")
    ap.add_argument("--spec", required=True, help="spec JSON (see the module docstring)")
    ap.add_argument("--out", required=True, help="directory to write the twin into")
    args = ap.parse_args()

    spec = json.load(open(args.spec))
    rng = np.random.default_rng(spec.get("seed", 7))
    hidden = spec["hidden"]
    layers = spec["layers"]
    moe_inter = spec["moe_inter"]
    experts = spec["experts"]
    q_lora = spec["q_lora"]
    kv_lora = spec["kv_lora"]
    attn = spec["attn"]
    tq = spec["trunk_quant"]
    eq = spec["expert_quant"]
    tblock = tuple(tq["block"])
    eblock = tuple(eq["block"])
    os.makedirs(args.out, exist_ok=True)

    w = ShardWriter()
    reference = spec.get("reference_tensor")

    def trunk(name: str, rows: int, cols: int, scale: float = 0.02) -> None:
        """A blockwise-FP8 weight and its FP32 scale grid, as a hybrid checkpoint stores the trunk."""
        x = (rng.standard_normal((rows, cols)) * scale).astype(np.float32)
        codes = fp8_e4m3_encode(x)
        v = fp8_e4m3_decode(codes).reshape(rows, cols)
        br, bc = tblock
        grid = np.abs(v.reshape(rows // br, br, cols // bc, bc)).max(axis=(1, 3))
        grid = np.where(grid > 0, grid / FP8_E4M3_MAX, 1.0).astype(np.float32)
        w.add_array(name, tq["codes"], codes)
        w.add_array(name + "_scale_inv", tq["scale"], grid)

    def bf16_plain(name: str, rows: int, cols: int, scale: float = 0.02) -> None:
        """A BF16 weight with no scale companion (a projection a checkpoint declares in 16-bit)."""
        x = (rng.standard_normal((rows, cols)) * scale).astype(np.float32)
        bits = x.view(np.uint32)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16  # round to nearest even
        w.add(name, "BF16", [rows, cols], np.ascontiguousarray(bits.astype(np.uint16)).tobytes())

    def expert(name: str, rows: int, cols: int, scale: float = 0.05) -> None:
        """A routed expert projection in whatever format the spec's `expert_quant` names.

        FP4 (E2M1 under UE8M0 block scales) declares the logical shape [rows, cols] while its code plane holds
        rows*cols/2 bytes - the shape says what the matrix is, the byte count says how it is stored. FP8 experts
        additionally carry an FP32 block scale grid, exactly as the trunk does.
        """
        x = (rng.standard_normal((rows, cols)) * scale).astype(np.float32)
        # A heavy tail, so a quantiser (and the rotation) sees the dynamic range real expert weights have.
        x[:, ::17] *= spec.get("expert_tail_spike", 6.0)
        if eq["codes"].startswith("F4"):
            codes, scales = fp4_encode_blocked(x, eblock[1])
            w.add(name, eq["codes"], [rows, cols], np.ascontiguousarray(codes).tobytes())
            w.add_array(name + ".scale", eq["scale"], scales)
            if reference and name == reference:
                decoded = fp4_decode_blocked(codes, scales, eblock[1])
                np.ascontiguousarray(decoded, dtype=np.float32).tofile(os.path.join(args.out, "reference_fp32.bin"))
            return
        codes = fp8_e4m3_encode(x)
        v = fp8_e4m3_decode(codes).reshape(rows, cols)
        br, bc = eblock
        grid = np.abs(v.reshape(rows // br, br, cols // bc, bc)).max(axis=(1, 3))
        grid = np.where(grid > 0, grid / FP8_E4M3_MAX, 1.0).astype(np.float32)
        w.add(name, eq["codes"], [rows, cols], np.ascontiguousarray(codes).tobytes())
        w.add_array(name + ".scale", eq["scale"], grid)

    # ---- trunk
    trunk("model.embed_tokens.weight", spec["vocab"], hidden)
    trunk("model.lm_head.weight", spec["vocab"], hidden)
    w.add("model.norm.weight", "F32", [hidden], np.ones(hidden, dtype=np.float32).tobytes())
    for L in range(layers):
        p = f"model.layers.{L}."
        trunk(p + "self_attn.q_a_proj.weight", q_lora, hidden)
        trunk(p + "self_attn.kv_a_proj.weight", kv_lora, hidden)
        trunk(p + "self_attn.o_proj.weight", hidden, hidden // 2)
        mla = spec.get("mla_roles")
        if mla:
            # The low-rank attention projections a latent-attention trunk carries, under the leaf names such a
            # checkpoint uses; `wo_a` is declared in BF16 with no scale companion.
            heads, hd = attn["heads"], attn["qk_nope"] + attn["qk_rope"]
            og, ol = attn["o_groups"], mla["o_lora"]
            trunk(p + "attn.wq_a.weight", q_lora, hidden)
            trunk(p + "attn.wq_b.weight", heads * hd, q_lora)
            trunk(p + "attn.wkv.weight", kv_lora, hidden)
            bf16_plain(p + "attn.wo_a.weight", og * ol, heads * attn["v_head"] // og)
            trunk(p + "attn.wo_b.weight", hidden, og * ol)
        w.add(p + "input_layernorm.weight", "F32", [hidden], np.ones(hidden, dtype=np.float32).tobytes())
        # Router: the gate matrix and the noaux_tc correction bias, both indexed by source expert id.
        gate = (rng.standard_normal((experts, hidden)) * 0.05).astype(np.float32)
        # `router_transposed` reproduces a checkpoint that stores the gate with the expert axis on the columns: a
        # pruning pass must refuse that layout rather than pack a gate the pruned bank cannot address.
        if spec.get("router_transposed"):
            gate = np.ascontiguousarray(gate.T)
        w.add_array(p + "mlp.gate.weight", "F32", gate)
        w.add_array(p + "mlp.gate.e_score_correction_bias", "F32",
                    (rng.standard_normal(experts) * 0.01).astype(np.float32))
        for s in range(spec.get("shared_experts", 1)):
            trunk(f"{p}mlp.shared_experts.{s}.w1.weight", moe_inter, hidden)
            trunk(f"{p}mlp.shared_experts.{s}.w2.weight", hidden, moe_inter)
            trunk(f"{p}mlp.shared_experts.{s}.w3.weight", moe_inter, hidden)
        for e in range(experts):
            ep = f"{p}mlp.experts.{e}."
            expert(ep + "w1.weight", moe_inter, hidden)
            expert(ep + "w2.weight", hidden, moe_inter)
            expert(ep + "w3.weight", moe_inter, hidden)

    # ---- a lookup table too large to be resident: the pack must record it, not carry it.
    ext = spec.get("external_table")
    if ext:
        elems = max(1, int(ext["bytes"]) // 4)
        cols = hidden
        rows = max(1, elems // cols)
        w.add(ext["name"], "F32", [rows, cols],
              np.zeros(rows * cols, dtype=np.float32).tobytes())

    w.write(args.out, spec.get("shards", 2))

    # ---- config: the declarations the reader derives geometry from. Both spellings a hybrid checkpoint uses
    # (a global block-quant declaration plus a separate expert dtype) are present.
    cfg = {
        "architectures": [spec.get("arch", "twin")],
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "intermediate_size": moe_inter,
        "moe_intermediate_size": moe_inter,
        "n_routed_experts": experts,
        "n_shared_experts": spec.get("shared_experts", 1),
        "num_experts_per_tok": spec["experts_per_tok"],
        "vocab_size": spec["vocab"],
        "max_position_embeddings": 4096,
        "num_attention_heads": attn["heads"],
        "num_key_value_heads": attn["kv_heads"],
        "head_dim": attn["qk_nope"] + attn["qk_rope"],
        "q_lora_rank": q_lora,
        "kv_lora_rank": kv_lora,
        "qk_nope_head_dim": attn["qk_nope"],
        "qk_rope_head_dim": attn["qk_rope"],
        "v_head_dim": attn["v_head"],
        "o_groups": attn["o_groups"],
        "rms_norm_eps": spec["router"].get("rms_norm_eps", 1e-6),
        "scoring_func": spec["router"].get("scoring_func", "sqrtsoftplus"),
        "topk_method": spec["router"].get("topk_method", "noaux_tc"),
        "norm_topk_prob": spec["router"].get("norm_topk_prob", True),
        "routed_scaling_factor": spec["router"].get("routed_scaling_factor", 1.0),
        "expert_dtype": "fp4" if eq["codes"].startswith("F4") else "fp8",
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": list(tblock),
            "scale_fmt": "ue8m0" if eq["scale"].find("E8M0") >= 0 else "f32",
        },
    }
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1, sort_keys=True)
    print(f"twin: {args.out}: {layers} layer(s), {experts} experts, hidden {hidden}, "
          f"trunk {tq['codes']}/{tq['scale']} block {tblock}, experts {eq['codes']}/{eq['scale']} block {eblock}")
    if reference:
        print(f"twin: reference decode of {reference} -> {args.out}/reference_fp32.bin")
    return 0


if __name__ == "__main__":
    sys.exit(main())
