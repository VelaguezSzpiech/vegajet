# Spec — Hardware support tiers (MI50 → MI60 → MI100 → older Radeon)

Instruction set (ISA), not marketing name, decides the effort. Cards in the same ISA share every `.hsaco`. A new ISA means rebuilding and reverifying every kernel.

| Tier | ISA | Cards | VRAM | Peak BW | Key ISA facts | Work needed | Target |
|---|---|---|---|---|---|---|---|
| **1 — Reference** | gfx906 | MI50 32 GB, MI50 16 GB, MI60 32 GB, Radeon Pro VII 16 GB, Radeon VII 16 GB | 16–32 GB | 1,024 GB/s | `v_dot4_i32_i8`, `v_dot8_i32_i4`, packed FP16, 1:2 FP64 (1:4 on Radeon VII) | Profiles only: CU-scaled grids (60 vs 64 CU), 16 GB arena caps, RAS→WARN where ECC is absent, USERPTR fallback without large BAR | **v0.1.5 — Jan 4** |
| **2 — Port** | gfx908 | Instinct MI100 32 GB | 32 GB | 1,229 GB/s | 120 CUs, **MFMA matrix cores**, AGPR accumulation registers, Wave64 | (a) Rebuild all kernels for gfx908 and re-run the spill/ELF gate + parity → parity at ~1.2× MI50 bandwidth. (b) MFMA-based prefill and batched-decode GEMMs → large prefill gains | **v0.3 — Mar 29** (parity Feb) |
| **3 — Fallback** | gfx900 | Instinct MI25 16 GB, Vega 56/64, Vega Frontier | 8–16 GB | 410–484 GB/s | **No `v_dot4`/`v_dot8`**, packed FP16 present | Fallback quant kernels (`v_mad_u32_u24` / FP16 unpack). ~45% of MI50 bandwidth, so mostly small models | **v0.4, community-led** |
| **Later** | gfx90a | MI210 / MI250(X) | 64–128 GB | 1.6–3.2 TB/s | Still served by ROCm today | Lower urgency; revisit at v1.0 | post-1.0 |
| **Out of scope** | gfx803 | RX 470/480/570/580, MI6/MI8 | 4–8 GB | 224–512 GB/s | Weak KFD support, no packed math | Not worth the effort. Say so publicly | — |

## Mixing rules
- **Same ISA in one tensor-parallel group.** MI50 + MI60 + Pro VII mix freely with bandwidth-proportional sharding.
- **Different ISAs** (MI50 + MI100) run as **separate pipeline stages** or **separate swarm workers**, never in one TP group.
- 16 GB and 32 GB cards mix freely. AutoPack budgets each one separately.

## Per-card auto-profile (written to `hw_profile.json`)
`unique_id, sku, isa, n_cu, vram_bytes, measured_bw, bar0_size, xgmi_links[], ecc_supported, ras_blocks, power_cap_default, pcie_gen/width`.
- `n_cu` comes from `/sys/class/kfd/kfd/topology/nodes/*/properties` and sets grid size to `4 × n_cu`.
- `ecc_supported = false` → RAS checks downgrade to WARN.
- `bar0_size < VRAM` → no direct peer writes → USERPTR staging transport.

## Qualification program (we don't own every card)
1. `vegajet doctor --report` writes an anonymised JSON (no hostnames, no serials, hashed `unique_id`).
2. The user opts in to upload it to a GitHub Discussion thread or the catalog repo.
3. A card is marked **"Community-verified"** after 3 independent passes of `vegajet qualify` (parity + 10-minute soak + 0 ECC delta).
4. Buy one used MI100 for Tier 2 development; budget about $500–900.

## Verify before publishing the matrix
- Radeon Pro VII ECC support (AMD markets it with ECC; the Milky Way table says "Off").
- MI50 FP64: AMD lists **6.6 TFLOPS**, MI60 7.4, Radeon VII 3.46, Pro VII 6.5.
- XGMI: quote AMD's "up to 184 GB/s peer-to-peer" wording instead of "2 × 100 GB/s".
