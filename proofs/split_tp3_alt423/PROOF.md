# Proof: `split_tp3_alt423` — Balanced 3:3:3 Resident + Alternating 4:2:3 / 3:2:4 Cold TP3

## 1. Exact Byte Derivation (from `meta/iq1m_allocation.txt` + GGML block geometry)
- Every expert has `gate [2304, 5120]`, `up [2304, 5120]`, `down [5120, 2304]` (`W = 2304 * 5120 = 11,796,480` weights/matrix = `46,080` superblocks of 256).
- Exact GGML superblock sizes: `IQ1_S = 50 B`, `IQ1_M = 56 B`, `IQ2_XXS = 66 B`, `IQ2_XS = 74 B`, `IQ2_S = 82 B`.
- Sum over 40 layers × 384 experts = `114,874,122,240 B = 106.985 GiB` (mean expert `E = 7,478,784 B = 7.479 MB`).
- Active experts per raw token (`40 × 6 = 240`): `1,794,908,160 B = 1,794.91 MB`.
- Dense backbone (excl. external Engram): `6,164,615,168 B = 5.741 GiB` (`2.24 GiB/card` under TP3 with CPU `token_embd`).
- 1M CSA KV cache (`[2,8,14,20]` with ratios `[2,2,2,1]`): `2,621,440 × (288 + 68) B + 5 MiB = 0.88 GiB/card`.
- Raw non-expert VRAM per card = `2.24 + 0.88 + 0.95 = 4.07 GiB/card` → `26.13 GiB/card × 3 = 78.39 GiB` resident experts (`73.3%`) and `28.60 GiB` RAM-tier experts (`26.7%` random miss rate; fits under the `31.3 GiB` TTM pool limit).

## 2. Per-Layer PCIe Transfer Arithmetic (MEASURED UPDATE 3 links)
Measured H2D links: `BW = [14.06, 7.16, 14.07] GB/s` (joint `35.29 GB/s`).
For `m` misses in one layer (`0..6`, `E = 7.479 MB`):
- **Symmetric TP3 `3/3/3`** (`768/768/768`, `1/3` per link): bottlenecked by Rank 1 (x8):
  `t_333(m) = m * (E / 3) / 7.16 GB/s = 348.2 * m us` (effective `21.48 GB/s`).
- **Alternating TP3 `4/2/3 & 3/2/4`** (`1024/512/768` on even experts, `768/512/1024` on odd; exact multiples of 256 IQ blocks):
  For `ne = ceil(m/2)`, `no = floor(m/2)`:
  `t_423(m) = max((4*ne + 3*no)/9 / 14.06, (2*m)/9 / 7.16, (3*ne + 4*no)/9 / 14.07) * E`
  - `m = 1`: `max(236.4, 232.1, 177.2) = 236.4 us` (`31.64 GB/s` effective)
  - `m = 2`: `max(413.7, 464.2, 413.4) = 464.2 us` (`32.22 GB/s` effective)
  - `m = 3`: `max(650.2, 696.3, 590.6) = 696.3 us` (`32.22 GB/s` effective)
- **Whole-expert EP3** (`any_rank`): `m = 1` cannot stripe → `531.5 us`; `m = 2` → `531.9 us`; `m = 3` → `1044.5 us`.
- **Layer Split (PP3: 14/12/14)**: single active link → `685.6 * m us`.

## 3. 40-Layer Token Time Forecast (`m ~ Binomial(6, p)`, `60 us/layer` SDMA overlap)
- GPU base (TP3): dense (`2.24 GiB / 550 GB/s = 4.37 ms + 1.50 ms` attn/HC/norm) + experts (`0.60 GB / 520 GB/s = 1.15 ms`) + 80 BAR0 AR (`1.20 ms`) + 540 launches (`0.85 ms`) = **`9,070 us`**.
- At `p = 26.7%` (random placement, 78.4 GiB VRAM):
  - **Baseline (`TP3-333`)**: `9,070 + 20,300 (net PCIe) = 29,370 us` (`34.1 tok/s`).
  - **Chosen (`TP3-alt423`)**: `9,070 + 12,910 (net PCIe) = 21,980 us` (`45.5 tok/s`, **−7,390 us / 1.34× faster**).
  - **Layer Split (`PP3`)**: `18,330 + 41,930 = 60,260 us` (`16.6 tok/s`, **2.74× slower**).
- At `p = 13.4%` (2× hot placement): `TP3-alt423` = `15,190 us` (`65.8 tok/s`) vs `TP3-333` = `18,850 us` (`53.1 tok/s`).

## 4. Iron Rule Proxy Scaling
`iron-rule offload --model ds41_giga_fitq_tp3 --offload-frac 0.267 --overlap` confirms `layer_split` (57.3 ms, `DDR4_BW_BOUND`) loses severely to `pcie_stream` (35.5 ms on 3.19 GB/tok routed bytes at proxy 24 GB/s). Scaling `ds41_giga_fitq_tp3`'s `3.19 GB/tok` to IQ1_M's `1.795 GB/tok` (`×0.563`) and replacing the 24 GB/s proxy with measured joint 32.2 GB/s gives `14.9 ms` raw / `12.9 ms` overlapped PCIe — matching our derivation.
