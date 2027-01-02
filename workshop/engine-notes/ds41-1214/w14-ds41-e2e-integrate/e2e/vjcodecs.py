"""Numpy codecs shared by the generator and the reference (bf16 / e4m3 / e2m1 / e8m0)."""
import numpy as np

def bf16(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    nan = np.isnan(x)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    out = u.astype(np.uint32).view(np.float32)
    return np.where(nan, np.float32(np.nan), out)

def bf16_bits(x):
    return (bf16(x).view(np.uint32) >> 16).astype(np.uint16)

def bf16_from_bits(b):
    return (b.astype(np.uint32) << 16).view(np.float32)

# --- e4m3fn (no inf, max 448) -------------------------------------------------------------
def _e4m3_table():
    vals = []
    for code in range(0x7F):           # 0x7F is NaN
        e, m = code >> 3, code & 7
        vals.append(m / 512.0 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7))
    return np.array(vals, dtype=np.float64)
E4M3_POS = _e4m3_table()             # index == code for positive values (codes 0..0x7E)

def e4m3_encode(x):
    """float -> e4m3 byte, round-to-nearest-even, saturating at 448."""
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), 448.0)
    hi = np.clip(np.searchsorted(E4M3_POS, a, side="left"), 1, len(E4M3_POS) - 1)
    lo = hi - 1
    dl, dh = a - E4M3_POS[lo], E4M3_POS[hi] - a
    pick_hi = (dh < dl) | ((dh == dl) & (lo & 1 == 1))
    code = np.where(pick_hi, hi, lo).astype(np.uint8)
    return np.where(np.signbit(x), code | 0x80, code).astype(np.uint8)

def e4m3_decode(b):
    b = np.asarray(b, dtype=np.uint8)
    v = E4M3_POS[np.minimum(b & 0x7F, 0x7E)]
    return np.where(b & 0x80, -v, v).astype(np.float32)

def e4m3_round(x):
    return e4m3_decode(e4m3_encode(x))

# --- e2m1 ---------------------------------------------------------------------------------
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float64)

def e2m1_round(x):
    """float -> nearest e2m1 value (ties to even code), saturating at +-6."""
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), 6.0)
    hi = np.clip(np.searchsorted(E2M1, a, side="left"), 1, 7)
    lo = hi - 1
    dl, dh = a - E2M1[lo], E2M1[hi] - a
    pick_hi = (dh < dl) | ((dh == dl) & (lo & 1 == 1))
    v = E2M1[np.where(pick_hi, hi, lo)]
    return np.where(np.signbit(x), -v, v).astype(np.float32)

def e2m1_codes(x):
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), 6.0)
    hi = np.clip(np.searchsorted(E2M1, a, side="left"), 1, 7)
    lo = hi - 1
    dl, dh = a - E2M1[lo], E2M1[hi] - a
    pick_hi = (dh < dl) | ((dh == dl) & (lo & 1 == 1))
    c = np.where(pick_hi, hi, lo).astype(np.uint8)
    return c | np.where(np.signbit(x) & (c != 0), 8, 0).astype(np.uint8)

def e8m0_decode(b):
    return np.ldexp(1.0, np.asarray(b, dtype=np.int32) - 127).astype(np.float32)

def pow2_ceil_log2(v):
    """2^ceil(log2(v)) for float32 v>0 via IEEE bits (fast_log2_ceil of kernel.py)."""
    v = np.asarray(v, dtype=np.float32)
    bits = v.view(np.uint32)
    e = ((bits >> 23) & 0xFF).astype(np.int32) - 127 + ((bits & 0x7FFFFF) != 0)
    return e, np.ldexp(1.0, e).astype(np.float32)

# --- quantisers used by the model's activation path --------------------------------------
def act_quant_inplace(x, block=32, rb=True):
    """kernel.act_quant(round_scale=True, inplace=True): fused quant+dequant, block over last dim."""
    x = np.asarray(x, dtype=np.float32)
    sh = x.shape
    z = x.reshape(-1, sh[-1] // block, block)
    amax = np.maximum(np.abs(z).max(-1, keepdims=True), np.float32(1e-4))
    _, s = pow2_ceil_log2(amax * np.float32(1 / 448.0))
    q = e4m3_round(np.clip(z / s, -448, 448))
    y = (q * s).astype(np.float32)
    return (bf16(y) if rb else y).reshape(sh)

def act_quant_pair(x, block=32):
    """act_quant (not inplace): returns dequantised float32 (fp8 codes * e8m0 scale); used by Linear."""
    return act_quant_inplace(x, block, rb=False)

def fp4_act_quant_inplace(x, block=32, e4m3_scale=False, rb=True):
    x = np.asarray(x, dtype=np.float32)
    sh = x.shape
    z = x.reshape(-1, sh[-1] // block, block)
    amax = np.abs(z).max(-1, keepdims=True)
    if e4m3_scale:
        amax = np.maximum(amax, np.float32(6 * 2.0 ** -9))
        s = e4m3_round(amax / np.float32(6.0)).astype(np.float32)
    else:
        amax = np.maximum(amax, np.float32(6 * 2.0 ** -126))
        _, s = pow2_ceil_log2(amax * np.float32(1 / 6.0))
    q = e2m1_round(np.clip(z / s, -6, 6))
    y = (q * s).astype(np.float32)
    return (bf16(y) if rb else y).reshape(sh)
