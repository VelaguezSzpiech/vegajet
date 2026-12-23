# Optional gfx906 FITQ t3/32 packer

This opt-in concerns the **packer**, not the inference backend. Default builds
and invocations use the CPU encoder. The HIP-enabled executable links
`libamdhip64`; it only schedules GPU packing with `--fmt fitq_t3 --fitq-gpu`.
The CPU still needs AVX2/F16C. Use a Release build, not fast-math.

```sh
cmake -S . -B build-fitq -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON \
  -DVEGAJET_FITQ_GPU=ON -DVEGAJET_ROCM_PATH="$ROCM_PATH"
cmake --build build-fitq -j2 --target vj_fp8_pack bench_fitq_gpu fitq_gpu_reference fitq_gpu_emulate
# CPU only; generate once, with this revision and the same benchmark switches.
build-fitq/fitq_gpu_reference build-fitq/reference.bin
build-fitq/fitq_gpu_emulate --reference build-fitq/reference.bin
```

For an authorized single-card run, expose only the intended card. Run
`build-fitq/bench_fitq_gpu --reference build-fitq/reference.bin`. Without
`--reference FILE`, the benchmark generates the full CPU answers in-process,
which takes seconds. Either mode first compares a small live CPU case, then
checks **every byte** of each full image, including FP16 scales. A mismatch
or HIP error is fatal. Timing is one host-wall encode per shape, including
preparation, allocations, copies, synchronization and refits, not file I/O or
source decode. The three-card figure assumes ideal scaling; measure the real
pack separately. The default mix is one plain 5120x768 down and two weighted
768x5120 gate/up per expert. Use `--plain` before `--reference` for no VJH1,
or `--wide` for width 2304 (including the special 20-bin down shortlist).
Use matching switches before the filename when generating the CPU fixture.

After parity checks, add `--fitq-gpu` to the existing pack command. Up to
three visible gfx906 devices are used, capped by `--threads`. Each device
has one exclusive reusable scratch arena. CPU workers prepare signed FWHT,
RMS normalization, cuts and RNE targets before acquiring the next free GPU.
The original CPU shortlist products are cached per device. A Wave64 searches
one tile, with packed (score, ordinal) minima and exact seam rescoring. The
weighted path retains all 32 closed paths on-device, performs the left-to-right
conditional sweep within each independent H128 block and evaluates the scale
refit. Signed rotations, global trace damping, FP16 RNE and the output layout
remain host-side. Draft and non-FITQ tensors keep their existing paths.

## Packing across leases

Start in a fresh output directory. Keep the same binary, inputs (including
keep lists, overlays and calibration), paths and conversion options. Add your
usual recipe flags to `pack` before running either command:

```bash
pack=(build-fitq/vj_fp8_pack "$SOURCE" --out "$OUT" --fmt fitq_t3 --fitq-gpu --threads 12)
"${pack[@]}" --max-seconds 1500
# During the next lease, only if pack.resume exists:
"${pack[@]}" --resume --max-seconds 1500
```

The positive wall budget starts at process entry, including planning. It is
**soft**: workers finish in-flight tensors (at least one per invocation),
then the writer drains them in order and syncs the payload. Allow headroom
for slow reads, writes and sync. A clean pause exits 0 with `pack.resume`
and no manifest or index. Repeat the second command as needed, or omit its
budget to finish without another pause. Completion exits 0 with `pack.json`,
`pack.idx` and `pack-0000.vjdata` and no checkpoint. Use the same command
with `--verify-index` alone in place of the budget and resume flags to audit.

Resume re-plans, checks the ordered job list, file identities/timestamps and
exact prefix length, then appends at the next tensor. This does not checksum
or re-encode the prefix. As before, `--mtp-keep-experts` reads weights during
planning; use an explicit MTP list to avoid re-ranking. Thread count and
metrics settings may change; metrics cover only the current invocation.
This supports clean stops, not recovery after a kill, I/O error or modified
files. Do not copy, edit or concurrently write a partial pack.

For offline checks without a HIP installation, `fitq_gpu_emulate` is an
explicit CPU-only target even with `VEGAJET_FITQ_GPU=OFF`. With no arguments
it compares random, zero and sparse cases against the CPU encoder. With a
fixture it additionally checks both full matrices. It exercises the shared
integer and weighted phases, **not** device shuffles, dot intrinsics, transfer
or synchronization; this cannot certify hardware parity or throughput.
