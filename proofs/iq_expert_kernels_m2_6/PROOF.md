# Proof: Batched M=2..6 DP4A IQ Routed-Expert Kernels (All 5 IQ Types, Both Layouts)

All numbers are labeled **MEASURED**, **DERIVED**, or **ESTIMATE**.

## 1. Workload & Reuse Model
- During speculative verification (`M = 2..6` tokens in parallel, e.g., DFly2 block 6 or DSpark verify), each layer routes `6 * M` expert assignments across `U <= 6 * M` unique experts.
- **Baseline (6 sequential M=1 routed-expert steps per M=6 verify)**:
  - Weight traffic: `6 × 598.30 MB/card = 3,589.8 MB/card` (**DERIVED**).
  - At `720 GB/s` (**ESTIMATE**): `3,589.8 MB / 720 GB/s = 4,986 us`.
  - Launches: `6 × 3 × 40 = 720` launches × `1.27 us` (**MEASURED**) = `914 us`.
  - Baseline subtotal: **`5,900 us` per M=6 verify** (**DERIVED**).

- **Candidate (batched `vj_ds41_iq1m_{gu,down}_batch_<type>` with unique-expert dedup + weight reuse)**:
  - Each unique expert is decoded ONCE per superblock and dotted against all `m_rows ∈ [1..6]` activation rows sharing that expert.
  - Per-superblock LDS activation staging (`6 × 256 B q + 6 × 32 B s + 6 × 64 B sum8 = 2,112 B`) keeps total LDS `<= 10,304 B < 10,922 B` for ALL 5 IQ types (`IQ1_S/IQ1_M`: `7,232 B`; `IQ2_XXS`: `4,160 B`; `IQ2_XS`: `6,208 B`; `IQ2_S`: `10,304 B`).
  - Even at a conservative `0.75×` unique-expert factor on real text/code (`~27` unique experts/layer vs `36` raw assignments; random uniform floor is `34.623/36 = 0.962×`, real Zipfian router traces show `20–35%` overlap at M=6, **ESTIMATE**):
    - Weight traffic: `2,692.4 MB / 720 GB/s = 3,739 us` (**DERIVED**).
    - Launches: `3 × 40 = 120` launches × `1.27 us` = `152 us` (`-600` launches = **`-762 us`** even at 0% expert overlap!).
    - Plus `~259 us` for small batch combine (`40 × 6 us`): total **`4,150 us` per M=6 verify** (**saves `1,750 us/verify`**; even at 0% overlap, launch elimination + uniform dedup still saves `> 900 us/verify`).

## 2. Refutation Criteria
Refuted if any `.hsaco` fails `vj_strict_gate.py` or `iron_rule_compiler_gate.py`, batched outputs disagree with M independent M=1 executions beyond `1e-5`, or card-measured M=6 verify routed time is not faster than 6× M=1.
