"""read_expert() against ggml's own dequantize_row_*, every value of a few experts."""
import sys, os, ctypes, numpy as np
sys.argv = sys.argv[:1]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "digits.py")).read(); exec(src[:src.index("def main():")])
g = ctypes.CDLL("/srv/dev-bulk/builds/llama.cpp-qwen4-cpu/bin/libggml-base.so"); off, ten = T.parse_gguf_index(T.GGUF); bad = 0
ip = ctypes.c_struct_ip if hasattr(ctypes, "c_struct_ip") else None
for L, n in ((1, "gate"), (1, "up"), (1, "down"), (5, "gate"), (30, "gate"), (30, "down")):
    info = ten[f"blk.{L}.ffn_{n}_exps.weight"]; dims, typ, at = info; name, size = {16: ("iq2_xxs", 66), 18: ("iq3_xxs", 98), 23: ("iq4_xs", 136)}[typ]
    for e in (0, 1535 if dims[2] > 1535 else dims[2] - 1):
        k = dims[0] * dims[1]; nb = k // 256 * size
        with open(T.GGUF, "rb") as f: f.seek(off + at + e * nb); raw = f.read(nb)
        out = np.empty(k, np.float32); fn = getattr(g, "dequantize_row_" + name); fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int64]; fn.restype = None; fn(raw, out.ctypes.data, k)
        q, s = read_expert(T.GGUF, off, info, e); mine = (q.astype(np.float32) * s[:, :, None]).reshape(-1); rel = T.rel_l2(mine, out); ok = rel < 1e-6; bad |= not ok
        print("PASS" if ok else "FAIL", f"layer {L} {n} {name} expert {e}: relL2 {rel:.1e}, largest |digit| {abs(q.astype(int)).max()}")
sys.exit(bad)
