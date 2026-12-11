<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# CPU CI portability repair

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.

## Done in branch `p/ci-green`

- Ubuntu 24.04's NumPy 1.26.4 regenerates identical fixture inputs but F32
  logits differ from the committed goldens by up to 1.38e-6 absolute on this
  CPU/BLAS combination. Inputs, metadata, positions, file sets, and extents
  remain exact. Computed logits alone use `abs(a-b) <= 2e-6 + 2e-6*abs(b)`;
  every element must be finite. This is tighter than the interpreter parity
  tolerances. A second generation must still be byte-exact on the same host.
  Negative comparison tests reject input bit drift, extent changes, nonfinite
  values, and meaningful logit drift. No fixture or production math changed.
- NumPy-dependent Python tests return 77 only for a missing NumPy package;
  CTest declares `SKIP_RETURN_CODE 77`. Broken dependencies still raise errors.
- Doctor fixtures clear inherited XDG config/cache directories and restore
  them afterward. A separate test proves explicit XDG locations are honored.
- The materialization test's allocation tracker replaced throwing new/delete
  but not nothrow new. ASan's nothrow allocator returned headerless storage to
  the replacement delete during stable_sort, causing a heap-buffer-overflow.
  Route scalar/array nothrow allocation through the same accounting and test
  both paths. Streaming memory-bound assertions and sanitizer gates stay on.
- The regression report previously included CTest Disabled/Skipped entries
  in its `failed` names, although the stage verdict correctly used CTest's
  exit status. Filter those names and test failed/crashed/timeout retention.

## Next step

Merge the branch and observe hosted CI. CPU verification does not qualify GPU
execution; no rig job is needed for these test-only portability repairs.
