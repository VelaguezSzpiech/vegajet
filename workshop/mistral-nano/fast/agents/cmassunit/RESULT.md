# RESULT

## Deliverable
- `mass_test.cpp` (107 lines, `< 115` limit, no local absolute paths): standalone CPU SIMT test targeting `tests/m5n_route12/` for actual `ops/kernels/m5n/vj_m5n_mass.hiph` (`m5ntail::prune_tail_wave`) against `tools/m5n/m5n_fast_mass.hpp` (`fast_mass::tail`).
- Uses `tests/m5n_fast_emu/hip/hip_runtime.h` and `emu::launch` / `emu::wave_exchange` with `__builtin_amdgcn_ballot_w64` and `__builtin_amdgcn_readlane` host shims matching `tests/m5n_route12/cpu.cpp` (exercises the non-`M5N_EMU` device path).

## Logs and Temporary Artifacts
- `build.log`: compiler + `verified-build` output (`2026-12-29T01:45:59Z	1737/1737	mass-test build rc=0`, 1 compile attempt of 3 max).
- `test.log`: test execution output (`PASS m5n_mass cpu: ties/min-keep/thresholds/zeros/guards/2000 random`).
- `tmp/check`: compiled test binary.

## Verification
- Compile command (exact):
  `bash "$B/verified-build" mass-test clang++ -std=c++20 -O2 -ffp-contract=off -I"$P/tests/m5n_fast_emu" -I"$P" mass_test.cpp -o tmp/check`
- Exit status: `0` (protected hash check `1737/1737`).
- Run command: `./tmp/check` -> exit status `0`, output:
  `PASS m5n_mass cpu: ties/min-keep/thresholds/zeros/guards/2000 random`

## Coverage
- **Ties & rightmost tie-breaking**: all-equal row (`0.125f` x10) and unsorted row with 4 tied minima at lanes `{1, 3, 5, 9}` checking exact `keep_mask` transitions (`0x3ff -> 0x1ff -> 0x1df -> 0x1d7 -> 0x1d5`).
- **Min keep (`kMinKeep = 6`)**: checked at `permille = 1000` (and `320` on the step row) confirming at most 4 lanes dropped.
- **Exact thresholds**: dyadic `1/1024`-scaled rows summing to `1000/1024`, testing `threshold - 1` vs exact `threshold` at each drop boundary.
- **Zero weights with positive total**: alternating zeros at `permille = 0` verifying exact mask `0x0afu` (dropped zeros `{4, 6, 8, 9}` distinct from kept zeros `{0, 2}`).
- **Guards**: all `+0.0f`, mixed `-0.0f`/`+0.0f` (sign bits preserved), negative+positive zero-sum, `qNaN` at lane 0 and lane 9, and `permille` in `{1001u, 0xffffffffu}`; verifies `fast_mass::tail` throws `std::runtime_error` and `prune_tail_wave` returns `0x3ffu` with all 64 lanes bit-exact unchanged.
- **Inactive-lane guard**: lanes `10..63` seeded with `{qNaN, -inf, -1.0f, 0.0f, 1e-20f, 3.4e38f}` on every launch and asserted bit-exact untouched.
- **Random rows**: 2000 seeded positive normalized rows (uniform, heavy-tail `u^4`, forced ties, random scaling `0.25..4.0`) across `permille` in `{0, 1, 50, 100, 150, 200, 300, 500, 999, 1000}`; asserts exact `keep_mask` across all 64 lanes and bit-exact `std::bit_cast<uint32_t>` equality with `fast_mass::tail`.

## Notes
- No files outside `/srv/dev-bulk/builds/m5n/fast/agents/cmassunit` were modified.
- No performance claims.
- Uses `assert` (consistent with `tests/m5n_route12/cpu.cpp`), so do not build with `-DNDEBUG`.
