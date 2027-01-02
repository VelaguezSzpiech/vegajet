# Fused SOL dual — gfx906, offline only

`vj_ds41_sol_dual.hsaco` retains the symbol, 104 × 512 launch (48 mix + 40 Q + 16 KV), wave64, and one 160-byte by-value argument at offset 0. No host changes. `bash build.sh` runs the requested fast gate; `python3 verify.py` checks CPU parity, strict gate, ELF and ISA.

| Build | VGPR / SGPR | LDS B | .text B | static x4 / vmcnt(0) |
|---|---:|---:|---:|---:|
| W59 tile_pair | 38 / 88 | 20,720 | 8,572 | 0.79 |
| Candidate | 40 / 85 | 8,432 | 11,988 | 67 / 30 = 2.233 |

**PASS:** zero scratch, SGPR/VGPR spills, MUL32, BFE64, flat and audited hazards. The advisory threshold is 2.5, so the gate still flags the ratio despite exceeding 1.8.

- W59's binary hash matches the promoted object. Its collapse **already reads H once** (81,920 logical bytes/WG). No additional 4.59 MB saving vs W59. Each lane now retains two or three float4s through RMS; only stripes 1 and 3 cross waves through LDS. The five FMA steps and ordered reduction are unchanged. The partials barrier protects reuse of the exchange space for PackedRow.
- Projection carries the next first-row block across each row pair, stopping at stripe 4. ISA: three W4 x4 and three scale loads before the first wait; ten W4 x4 loads and two vmcnt(0) waits before output stores, plus partial waits. Unrolling the paired mix loop also raises the whole-kernel static ratio. Neither ratio measures HBM utilization.
- `verify.py` checks both projection loops against the HIP sources, excluding scheduling constraints. `oracle.cpp` replays W59 vs candidate schedules and repository CPU helpers: gamma on/off × random/zero H, RMS chains, Q8 bytes/scales, 6,400-byte packed row, 229,376 lane comparisons, all Q/KV rows, mix and RMS modes 0/1/2. One-bit corruption detected. Repository privacy audit passed.

No GPU run. Device output/token parity, synchronization behavior and 40-layer latency remain unverified.
