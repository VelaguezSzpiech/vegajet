# SOL dual split — offline gfx906

`fast_compile_gate.py --json --max-vgpr 40` and `vj_strict_gate.py` passed. ELF `.text` including alignment: **11,044 B**. Both kernels: 160-byte by-value argument at offset 0, wave64, zero scratch, SGPR/VGPR spills, MUL32, BFE64 and hazards. Projection uses a bounded u24 row multiply.

| entry | WG × threads | VGPR / SGPR | LDS B | code B | x4 / vmcnt(0) |
|---|---:|---:|---:|---:|---:|
| prep | 49 × 512 | 36 / 53 | 6636 | 6768 | 51/20 = 2.55 |
| proj | 224 × 256 | 36 / 40 | 6408 | 4132 | 17/11 = 1.545 |

Projection clears 1.5; the diagnostic audit flags ratios below 2.5. Four waves per WG, 896 waves launched. No GPU measurements: actual residency, HBM throughput, token parity and latency remain unverified.

**Patch:** `core/vm_engine.cpp` +44/−10 only. `git apply --check` and C++17 syntax check on a staged patched copy passed. Set `VJ_DS41_SOL_DUAL_SPLIT=1` with scalar raw SOL; default off. Place the split HSACO alongside the original. Extends rank-local counter allocation by 6,400 B after its 256-byte header. Emits two ordered packets per SOL dual with separate implicit blocks and retained plan indices, accounting for WO-B compaction and head cuts. The original dual-chain matcher does not match the split symbols.

Prep reuses `sol_mix` and `collapse` unchanged, preserving nominal Q8 outputs. Projection stages the published row once per WG and uses `sol_dual_lane` for eight rows per WG (160 Q + 64 KV groups), with last-arrival `rms_quant_row_fast<256>`.

**CPU:** `g++ -std=c++17 -O2 -ffp-contract=off -fno-strict-aliasing -I../repo -I../repo/ops/kernels oracle.cpp -o oracle && ./oracle` passed. Bitwise schedule replay against repository HC, original `tb_row_lane` and fast RMS CPU helpers: gamma present/absent, zero input, all 6,400 packed bytes, all 1,792 outputs and RMS modes 0/1/2. One-bit corruption detected. This tests CPU arithmetic and mapping, not device execution or inter-dispatch visibility.
