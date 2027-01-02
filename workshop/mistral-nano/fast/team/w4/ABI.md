# M5N drafter lm_head only — W4A8 projection

`ops/kernels/m5n/vj_m5n_draft_w4.hip` exports four C symbols `vj_m5n_draft_w4_m1`, `vj_m5n_draft_w4_m2`, `vj_m5n_draft_w4_m3`, `vj_m5n_draft_w4_m4`. Choose by actual M. One by-value `vegajet::m5n::DraftW4KA` from `ops/kernels/m5n/vj_m5n_draft_w4_abi.hpp` (40 bytes, alignment 8):

```cpp
struct DraftW4KA {
    const uint8_t* wq;    // +0
    const uint16_t* wd;   // +8, fp16 bits
    const int8_t* xq;     // +16
    float* y;             // +24
    uint32_t rows;        // +32, local vocab, 1..262144
    uint32_t y_stride;    // +36, float elements >= rows
};
```

Launch `grid=((rows+255)/256,1,1)`, `block=(256,1,1)`, 0 dynamic LDS. K=3072. Little-endian, nonoverlapping planes. Pad rows to next multiple of **32** (zero pad). For local vocab row n and K block u=0..95, index `b=((n/32)*96+u)*32+n%32`. `wd[b]` is one binary16 multiplier; `wq[16*b+i] = (q[32*u+i]&15) | ((q[32*u+16+i]&15)<<4)` for i=0..15 using this row's signed two's-complement q in [-8,7]. No zero point. Align wq to 16, wd to 2. Plane sizes padded_rows * 1536 and padded_rows * 192 bytes.

`xq` 16-byte aligned, **3456 bytes per M row**: 3072 signed int8 values then 96 little-endian float32 block multipliers at offset 3072 (M5N_INLINE_SCALES). Output `y[r*y_stride+n]` fp32, unpadded local logits. No bias, reduction, top-k, mapping or verification changes. Caller offsets y for a shard; keep Q8 verifier separate.
