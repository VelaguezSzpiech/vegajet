# Lane 9E — opt-in draft-row MoE budgeting

**Offline scope:** gfx906 compilation, ELF/ISA inspection and CPU emulation. No device or queue run. No measured latency, real router capture, acceptance-rate, KL or generation-quality claim.

## Result and quality boundary

The new list builder preserves the original 16 expert IDs, slot positions and FP32 weights on each tile base. With the same inputs the emulated anchor outputs were bit-identical to the original path. This is a **per-pass** invariant, not lossless speculative decoding. `tools/hy41/slots/serve/wide_spec.hpp:226–232` can commit a draft-row prediction after its input matches the preceding prediction. Budgeting that row can change the next token and its cached state. Exact committed sequences would require full verification/replay before commitment, outside this lane. Leave the feature off for lossless operation.

Only `VJ_HY41_ACCEPT_MOE=1` enables the new packet. Configure before process start; plans cache their static arguments. `VJ_HY41_ACCEPT_MOE_TAIL` defaults to 0.08 (allowed `(0,0.10]`); `VJ_HY41_ACCEPT_MOE_MIN_K` defaults to 10 (1–15). Zero tail, K=16, invalid settings, and unset/0 enable select the original kernel and 32-byte packet. No new dispatch, scratch allocation, synchronization packet, or hot-replay environment lookup. There is a cold assembly flag check. The original kernel, GU and down sources are unchanged.

`core/hy41_wide_step.hpp` derives the mask from the actual validated tile bases (0x11, 0x111, 0x249 for 4+4, 4+4+4, 3+3+3+3; nonuniform widths supported). The plan key already encodes each row's distance from its tile base. `SynthGuard::dispatch` routes native packets through `wide::spans`, now checking the new ABI, mask coverage, policy, five local extents and pairwise non-overlap. Place the new HSACO alongside the original in the wide module directory; the engine loads additional HSACOs from that directory. The old module remains required.

## Kernel and safety review

- One 192-thread workgroup. Validate all IDs before pruning; bad IDs or duplicates produce the same whole-list fallback and sticky status as `dr_list12`. Invalid shapes produce an empty list. No weight or partial writes on fallback.
- `choice512` ranks on probability **plus bias** but emits weights from probabilities alone. Rank by actual FP32 weight, breaking ties by dropping later slots first. Only a draft singleton (`masks[id] == 1 << row`) qualifies. This protects all shared experts, even draft-only shares. Every removal saves one unique expert. Cap the cheapest prefix by `16-min_k` and cumulative fraction of the original total, with a 2 ppm rounding margin. Set dropped weights to +0 and scale surviving weights by `total/kept` on changed drafts only. This restores router mass to FP precision, not necessarily the norm of the resulting activation.
- `vj_hy41_gu_s64_m12.hip:990–992,1031–1053,1099–1133` guards work by `D*48`, iterates `row_mask`, and writes only served `x` and `boost` slots. `vj_hy41_down_rt_m12.hip:320–349` also uses the mask and expects `2*D` completions per tile. However, **the last wave reads every one of the 16 slots** (`:351–365`). Merely deleting entries or zeroing `wt` is incorrect on reused scratch.
- The list kernel supplies +0 to exactly the missing down partials: `24 * 2 * 64 * 4 = 12,288` bytes per removed route. The wave ballot owns a disjoint 64-slot range; each hole gets 12 vector stores per lane, with half-waves covering consecutive tiles. Retained partials are untouched. The extra writes and single-workgroup cost must be included in any hardware benchmark.
- LDS initialization, atomic mask/slot construction, singleton removal and histogram phases are separated by workgroup barriers. Only the unique owning lane can erase a singleton. The same fanout/ID sort yields one owner per entry; unused entries are zero. No changes to queue barriers or GU/down counters. An initial diagnostic flagged undrained terminal stores; the final ISA explicitly drains at exit and passed the audit. Ownership analysis and serial cooperative-fiber emulation do not constitute a hardware race detector.

## Offline measurements

128 seeded synthetic layers per shape and weight profile. Each draft reuses seven anchor IDs; remaining IDs use skewed draws without replacement from 512. Weights are unsorted log-normal scores normalized to 3.998. The overlap approximates the supplied unique-count ranges; the weight profile is **not** fitted to model data. Mass below is before renormalization.

| M | Log-score sigma | Mean unique before → after | Reduction | Minimum retained draft mass |
|---|---:|---:|---:|---:|
| 8 | 0.85 | 79.48 → 62.72 | 21.09% | 92.00199% |
| 12 | 0.85 | 113.34 → 89.58 | 20.96% | 92.00198% |
| 8 | 0 (flat control) | 79.37 → 73.37 | 7.56% | 93.75000% |
| 12 | 0 (flat control) | 113.53 → 104.53 | 7.93% | 93.75000% |

Flat weights allow only one drop per draft at 8%, so the 15–25% target cannot hold universally. The requested millisecond savings remain untested.

## Verification and artifacts

- `build/vj_hy41_rows_list_m12_accept.hsaco`: wave64, 192 threads, 64-byte by-value kernarg at offset 0. **27 VGPR, 44 SGPR, 6,536 B LDS, 6,284 B `.text`, 0 private bytes, 0 VGPR/SGPR spills, no dynamic stack.** No flat accesses, `s_bfe_i64` or LDS-direct loads. `tools/vj_strict_gate.py` strict ABI/resource gate and `--audit --require-audit-pass` passed. See `build/*.notes`, `build/*.isa`, `build/strict_gate.log`, `build/audit.log`.
- `tools/hy41_ffn_build.sh` with `ONLY=vj_hy41_rows_list_m12_accept` reproduced the standalone HSACO byte-for-byte, SHA-256 `44c5ddd4faa21798cafc38546f638295a1ff4b2af96a97b6e78b1df60407adc8`. Manifest class `stream`, no waiver; kernel attribute caps VGPR at 40.
- ASan/UBSan test `tests/test_hy41_rows_list_m12_accept.cpp`: independent greedy oracle, masks/slots, counts, ties, varying budgets, malformed IDs and shapes, sticky status, exact all-anchor fallback, poisoned partials, exclusive slot ownership, finite output, reset counters and real emulated GU/down. Controls: original dense route for anchor comparisons; dense route with post-budget weights for all-row comparisons. An early test incorrectly compared this latter control's input to the original weights; the test now snapshots each call's actual input.
- **14/14 full emulated pipeline comparisons passed under ASan/UBSan:** M=8 and 12 for gate/up/down triples `16/16/18`, `22/22/18`, `22/22/21`, `22/18/21`, `18/18/21`, `21/21/23`, `23/23/23`. All anchor rows matched the lossless output bit-for-bit, and all rows matched their dense-zero control bit-for-bit. No sanitizer errors, nonfinite output, or non-reset completion counters. See `build/test_<gate>_<up>_<down>.log`; to reproduce nondefault formats add `-DVJ_HY_GFMT=<gate> -DVJ_HY_UFMT=<up> -DVJ_HY_FMT=<down>` to the test compile.
- Original list regression and an in-memory all-anchor substitution both passed all 4,900 cases including 4,108 invalid, comparing all 3,900 list bytes and sticky status. The existing wide-step regression passed with unset/0. For enabled coverage an in-memory variant changed only the old packet assertion to check the extended packet, tile bases, weight and down-part addresses. 236 PASS lines per mode with matching plan summaries, including replay. See `build/test_{original,all_anchors,wide,wide_zero,wide_on}.log`.
- `9e.patch` (SHA-256 `d17acddab7bf8f2ad199dd84e6dd3feb91c0e66b45a0bfd5b71a4c2f71596002`) contains six scoped files. The source worktree's Git metadata points outside this lane, so a private Git index/object store under `build/` captured the original scoped files before editing. Generated with `git add -N` and `git diff`; `git diff --check`, reverse check, clean forward apply and byte comparison passed. Privacy audit passed on the applied changed-file snapshot (not shared history).

### Reproduce from `source/`

```bash
export TMPDIR="$PWD/../build" HIP_PLATFORM=amd HCC_AMDGPU_TARGET=gfx906
n=vj_hy41_rows_list_m12_accept
hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm \
  -I. -fuse-cuid=none -std=c++17 -x hip ops/kernels/$n.hip -o ../build/$n.bundle
clang-offload-bundler-18 --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
  --input=../build/$n.bundle --output=../build/$n.hsaco
llvm-readelf-18 -n ../build/$n.hsaco
llvm-objdump-18 -h -d ../build/$n.hsaco
python3 -B tools/vj_strict_gate.py --max-vgpr 40 --max-lds 8192 --src ops/kernels/$n.hip \
  --kernarg-map ../build/abi.map --require-abi-set ../build/$n.hsaco
python3 -B tools/vj_strict_gate.py --audit --require-audit-pass ../build/$n.hsaco
g++ -std=c++20 -O2 -DHY41_EMU -I. -Iinclude -ffp-contract=off -fno-strict-aliasing \
  -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie \
  tests/test_hy41_rows_list_m12_accept.cpp -o ../build/test_accept
../build/test_accept
```
