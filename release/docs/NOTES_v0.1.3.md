# VegaJet v0.1.3 — Phase A gate (draft release notes)

**Status: draft, no tag.** Written for the VJ-111 gate from `docs/release/GATES.md` §1, the rig run
of 2026-12-01 (`rig-results/2026-12-01`) and the CPU gate night on `wip/release-1202`. A row is
"verified" only where an artifact exists; every other row is named below as open.

`v0.1.3` is a **source release**: no binary package (the first package is gate B, `v0.2.0`). It is the
first release cut on `sprint/v0.2-base` after the sprint's first contact with the 3-card rig, so it
carries the fixes that first contact produced plus the infrastructure items Phase A asks for.

## What is verified on the GPU (rig 2026-12-01)

3× Instinct MI50 32 GB (gfx906), TheRock / ROCm 7.12.0, PCIe only (no XGMI), 150 W caps.

- **J1 golden capture** PASS on the frozen oracle (`tools/golden_capture.py`, `--tp 2 --cards 0,1`).
- **J2 parity, TP=2** — Tier-1 code 32/32, MTP-K4 129/129, Hybrid 129/129.
- **J2 parity, TP=3**, at the pinned split (MoE 352/320/352, GDN 5/5/6) — Tier-1 32/32 and Hybrid
  129/129. **MTP-K4 at TP=3 is 4/129 and is reported, not gated** (owner decision DEC-010; see
  *Known limitations*).
- **Zero spill, zero ECC delta** — every `private_segment` 0 B, UE 0 / DE 0, at TP=2 and TP=3.
- **Doctor** — `vegajet doctor --json` 30 PASS / 0 WARN / 0 FAIL on three cards; no power, clock or
  VBIOS write in any job.
- **GPU compile** — 42/42 gfx906 code objects through the `hsaco` gate, 0 B private segment.
- **Measured throughput (rig 2026-12-01).** Raw TP=3 decode ~178 tok/s (v0.1.2 baseline 175.6);
  Hybrid at TP=2 on two different card pairs 342–352 tok/s and 129/129; Hybrid at TP=3 with the
  pinned split 415–424 tok/s and 129/129 (`CHANGELOG.md`, Unreleased). These are development-build
  numbers on the reference model, not a benchmark of a packaged binary.

## What is verified on CPU only

The full CPU gate night on `wip/release-1202` (`GATE_NIGHT.sh A`): configure, Release build with
`-Werror`, the whole CTest suite apart from the two GPU-only tests (`vegajet_layer_test`,
`vj300_links_pcie`), the CPU CI stages (`opt`, `san` under ASan+UBSan, `selftests`, `privacy`), the
tool self-tests, `tools/privacy_audit.sh` `rc=0`, and the oracle freeze check. `ci-cpu` passes 4/4
stages; the `san` stage ran 263 tests with 0 failures.

## What open rows keep this a draft

- **A7 (175.6 tok/s ±1 %)** and the part of **A6** that depends on it: the 2026-12-01 raw TP=3 number
  (~178) is above the 1 % band's upper edge (177.3), and it came from a J1 perf step whose Hybrid
  parity was 29/129 before the sharder fix. A clean `--max-drop 1` run of the current build is what
  closes A7. This note does not claim 178 tok/s as a pass.
- **A12 (prerequisite evidence)**: VJ-105, VJ-109 and VJ-403-devices are closed on the rig; VJ-107's
  10k-dispatch AQL soak and power-under-load run have no artifact yet.

## Known limitations

- **MTP-K4 speculative decoding is not exactly lossless at TP=3** (DEC-010). The M>1 verify kernels
  are not batch-invariant with M=1 decode, and at TP=3 a near-tied token flips with the GDN/MoE split
  (measured 3–62/129 on the prose trace, 4/129 at the pinned split). TP=2 is exact on every metric;
  TP=3 is gated on Tier-1 32/32 + Hybrid 129/129 at the pinned split. Raw decode is exact everywhere.
- **VJ-208 has no SDMA return path.** The KFD runtime has no SDMA queue, so the cold-expert bench
  returns through a compute copy and the `kfd-sdma` qualifier fails by rule; ring, latency (p99
  451 µs) and parity (1.2e-7) pass on an MI50.
- **`test_vk_dense` fails on RADV (MI50)** by 1.3e-4 at one element; it passes on llvmpipe. Vulkan is
  not part of Phase A.
- **One intermittent GPU page fault in 7 TP=2 loads** around the J1 capture (`ornith_gpu.cpp:4817`);
  not reproduced in 2 reruns. Tracked with the frozen-oracle batch.
- **`vegajet serve` at TP=3** is not re-qualified in this release; prefill throughput and long-context
  decode are not measured.
- Hardware-blocked ids (no hardware, not "supported"): VJ-301 (XGMI bridge), VJ-307 (MI100/gfx908),
  VJ-312 (MI25/gfx900), VJ-310 (Radeon VII on Windows), VJ-401 (RoCE NICs), VJ-402 / VJ-311 (second
  node).

## Upgrade

```bash
git switch sprint/v0.2-base && git pull --ff-only
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release      # + the gpu-gfx906 preset for the GPU build
cmake --build build -j
vegajet doctor --json | head
vegajet bench model.GGUF --tp 3
```

Rollback switches from v0.1.2 stay valid (`VEGAJET_VERIFY_GEMM_X=0`, `VEGAJET_SUPER_X=0`).

## Prior notes

`release/ALPHA_NOTES.md` keeps the v0.1.2 entry unchanged above this one; the change list for this
release is the "Unreleased" section of `CHANGELOG.md` at the tag commit.
