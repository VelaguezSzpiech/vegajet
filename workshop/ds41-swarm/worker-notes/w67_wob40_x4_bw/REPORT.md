# WO-B mega — offline gfx906 candidate

`vj_ds41_raw_wob_mega.hsaco` keeps the original symbol, 40 × 512 launch, 368-byte explicit argument (hidden block starts at 368; ELF total 624), and BAR0 publication protocol. Fast and strict ABI gates passed: 40 VGPR, 48 SGPR, 8,440 B LDS, 15,576 B `.text`; zero scratch, spills, MUL32, BFE64 and reported hazards. `SHA256SUMS` is SHA-256, bytes, basename.

`candidate.s` shows four paired x4 loads at 0x4fa8–0x4fc0, plus two at 0x4ffc/0x5008 for nb ≥ 96 before the first wait at 0x5020. Third-stripe scales load later to avoid a spill. The 128-block path adds a fourth stripe. Router staged reads are cached; next-strip prefetch at 0x3d58 precedes all four full-wave XOR32 permutes and lane masking. `x[256]` stays in LDS.

**Whole-kernel x4/wait missed 1.2**: repo 24/62 = 0.387, candidate 26/60 = 0.433 (`baseline.json`, `gate.json`). For projection weights alone, static x4/vmcnt(0) is 8/3 = 2.67, not a runtime measurement. No GPU execution, timing, PCIe coherence or 0.7 s swap verification.

`oracle.cpp` replays the repo's serial `tile_lane` against the compiled-in paired helper over all 5,120 rows/rank. Both TP3 cases (2048/3072/4096 and 3072/2048/3072) passed bitwise lane, reduction, FP16 wire and modeled HC/RMS/Q8, logits and Top6 checks. One-bit wire corruption detected in both banks. CPU replay is not device or end-to-end generated-token parity. Repo privacy audit passed.

```sh
export VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1
bash build.sh
python3 ../repo/tools/vj_strict_gate.py --max-vgpr 40 --kernarg-map abi.map vj_ds41_raw_wob_mega.hsaco
g++ -std=c++20 -O2 -ffp-contract=off -I../repo -I../repo/ops/kernels -I../repo/include oracle.cpp -o oracle && ./oracle
```
