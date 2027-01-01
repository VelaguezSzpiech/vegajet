# DS41 Verify host overhead — offline result

`lane.patch` applies to the clean `92b74550a7cc39627eddacea23e93b45761e7b3a` checkout in `checked/`. SHA-256 `af3776b77ed361ecf09c40c2e6b40f6264fb72afa4f0584e79fecbe1f0837818`. Set `VJ_DS41_VERIFY_HOST_ZERO=1` in addition to the baseline settings. The existing `VJ_DS41_VERIFY_ZERO_HOST` switch still controls raw seed / raw Engram binding. No kernel changes or new HSACOs; `hsaco/` is empty, so the HSACO gate does not apply.

## What changed

- **Readback:** `ds41_check_status` already used `download_many`, not three sequential SDMA calls. KFD uses pinned `kfd_memcpy_u32` AQL copies and publishes all ranks before waiting. The opt-in combines all statuses and the necessary prediction records in one `download_many` wave (TP=3: four records for a tropical/plain or unsharded head, six for a sharded pair head). All sticky statuses must succeed before publishing predictions. The existing transport fallback is retained. No status is inferred from a valid argmax.
- **Rollback:** `readback+undo_ms` also includes restoration of rejected circular writes. For independent ranges, copy only the earliest saved version per overwritten slot, in at most two contiguous spans per writer even after multiple wraps. Aliasing/unsupported ranges use the original reverse loop. This does not eliminate genuine GPU rollback work.
- **Uploads:** `engram_path=none` is not a predicate for dropping bytes. With no Engram host there was already no transfer. The raw route recorded `engram_route` and upload bytes but left `engram_step.path` at `none`. `vj_ds41_verify_enraw` consumes those bytes. The patch reports the actual raw route, combines raw seed and Engram broadcasts at each flush via `StepUploads`, and skips raw uploads only when all destinations and the requested bytes match the resident image exactly. The image is invalidated before a write and updated only after success. No reuse of decoded scratch. Changed rows still transfer: an unconditional 76–152 KB saving would be incorrect. Staged asynchronous cuts still flush separately.
- **Replay:** full-template caching is enabled by the opt-in. Cold grid, packet and collective checks are retained. Shape-invariant hits use compact position/epoch writes, retain the UC stamp and check sparse BAR0 epoch streams and rank agreement. Full, untagged KFD hits key launch specs by the validated entry identity and stable address, avoiding the metadata hash, lookup and kernarg pointer rewrite. Reload clears the spec cache; device-level shape, ring and fence checks remain. Stamped or partial submissions retain the generic KFD guards. Dynamic validation is deliberately not zero.

## Evidence

Applied the patch to an independent local checkout of the above HEAD and ran the following inside `checked/` (CPU only, clang++ 18, no CMake build):

```sh
export TMPDIR="$PWD/../tmp"
flags='-std=c++17 -DVEGAJET_CPU_ONLY -I. -Iinclude'
nice -n 15 clang++ $flags -O0 -c core/vm_engine.cpp -o ../checked_vm.o
nice -n 15 clang++ $flags -O2 -ffunction-sections -fdata-sections tests/test_ds41_verify_host_zero_cpu.cpp core/ds41_dispatch_hot.cpp -Wl,--gc-sections -o ../checked_oracle
../checked_oracle
nice -n 15 clang++ $flags -O2 -ffp-contract=off tests/test_ds41_verify_m12_cpu.cpp -o ../checked_m12
../checked_m12
bash tools/privacy_audit.sh
```

All passed. The standalone oracle checks M=2–12 predicted IDs and float bits for pairs, plain head layouts, ties, NaN/Inf/sentinel rows, per-rank status and transport failure, byte-exact rollback for every keep length and wrap cases, raw image invalidation, and replay kernarg bytes/epoch mirrors. Negative controls include corrupting the winner and a stale or divergent epoch. The existing M7–12 dense/owner/GU/down/HC/AR/router/cache test passed. `git diff --check`, `git apply --check` and privacy audit passed.

**CPU microbenchmark only:** synthetic M=12, three ranks × 950 patches, 1,000 warm iterations: old 33.882 µs/step, compact 19.850 µs/step. This measures the replay loop, not the complete MRI expansion phase. No GPU execution, device access or live timing. Full-model bit parity, live `<0.05 ms` expansion, and the total PCIe/step gain remain unverified. For live validation compare identical drafts/positions with the explicit switch off/on, including partial accepts, short/long cuts, changed versus repeated Engram inputs, and cold versus warm unstamped submissions.
