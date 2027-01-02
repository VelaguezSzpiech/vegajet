VJ-Rescue-1213 / Tier 1 exact output addendum — offline only, GPU HOLD

All paths relative to /srv/dev-bulk/builds/vj-rescue-1213. START.md deadlines unchanged (implementation before 2026-12-13 18:06:06 UTC; final cutoff 22:06:06 UTC). CHECKPOINT.md remains controlling. No edits to the archived HANDOFF.md, PROGRESS.md or original manifest.

exact.patch is the same instrumentation for both trees: A=d50aa3d (exact-A), B=514b5f0 (exact). No change to device code, launches, queue, judge verdict or oracle. Private worktrees are for offline verification, not qualified clean live baselines. Apply the same reviewed patch on both arms before a future supervised comparison; retain clean-parent/build-signature requirements. Discard only the isolated instrumentation to roll back. Verify original and new evidence with sha256sum -c HANDOFF.sha256 and sha256sum -c EXACT.sha256.

Red: exact-red.log from the unmodified B shape serializer, no digest. Green: exact-green.log and exact-A-green.log use the real C++ capture helper, Summary serializer and judge parser with synthetic host data. exact-synthetic/ contains fixture output, not performance or device evidence. A1/B/A2 equality exits 0. Changing the sign bit of the final float (+0 to -0) in any one arm fails; independent Python hashlib checked both byte streams. Missing files/digests, malformed digests, repeated files, multiple documents, bad oracle, kernel, byte count, failed status, truncated readback and all seven wrong shape fields fail. exact-common.log and exact-parser.log cover existing checks.

Offline replay in bash from rescue root:
  source ./offline.sh
  cd "$R"
  git -C control apply --check "$R/exact.patch"
  git -C trial apply --check "$R/exact.patch"
  for tree in exact-A exact; do
    cmake -G Ninja -S "$tree" -B "$tree-build" -DVEGAJET_CPU_ONLY=OFF -DVEGAJET_ROCM_PATH="$VEGAJET_ROCM_PATH" -DVEGAJET_GFX_ARCH=gfx906 -DCMAKE_BUILD_TYPE=Release
    ninja -j3 -C "$tree-build" bench_op_moe_iq
    python3 -B "$tree/tests/test_vj_moe_iq_aba.py" -v
  done
  python3 -B exact/tools/vj_moe_iq_aba.py exact-synthetic/{A1,B,A2}
  # Expected rejection, exit 1:
  python3 -B exact/tools/vj_moe_iq_aba.py exact-synthetic/{A1,B-bit,A2}

Controller integration (comparison only, no automatic launch): retain all HANDOFF.md preconditions. For the single filtered type=22,k=16,rows=1536,cols=512,experts=512,split_x=true,x_stride=2048 fixture, measure() checks each synchronized read against the post-staleness-mutation oracle. After timing, shape.digest is lowercase SHA-256 over all 24,576 actual final fenced FP32 outputs (98,304 native bytes, slot-major then row-major); status is validated separately and excluded. Kernel is the loaded name. The existing Tier 1 judge retains this per-shape digest but does not enforce three-arm equality itself.

Only after all three supervised runs are independently accepted and drained, require this additional check on their distinct operator.stdout artifacts, in chronological order:
  python3 -B exact/tools/vj_moe_iq_aba.py "$A1/operator.stdout" "$B/operator.stdout" "$A2/operator.stdout"
Any nonzero exit blocks acceptance. The comparator cannot attest device, binary, run freshness, input identity, sequence, health or drain; the controller must bind those independently. Do not feed it merged console logs or recycled fixture files. No device parity, speed or clearance inferred.
