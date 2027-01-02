# Lane 2 — offline PASS, draft lm_head W4A8 only

| M | VGPR | SGPR | LDS / scratch / SGPR spills / VGPR spills | text bytes | signed `v_dot8_i32_i4` per 32 weights |
|---|---:|---:|---|---:|---:|
| 1 | 11 | 41 | 0 / 0 / 0 / 0 | 696 | 12 |
| 2 | 14 | 57 | 0 / 0 / 0 / 0 | 1056 | 20 |
| 3 | 16 | 58 | 0 / 0 / 0 / 0 | 1412 | 28 |
| 4 | 17 | 58 | 0 / 0 / 0 / 0 | 1760 | 36 |

## Staging and integration

Root: `/srv/dev-bulk/builds/m5n/fast/team/w4`. `ABI.md` specifies all offsets, sizes, plane layouts and alignment. P-relative production files: `ops/kernels/m5n/vj_m5n_draft_w4.hip` and `ops/kernels/m5n/vj_m5n_draft_w4_abi.hpp`. Both already matched the read-only checkout at comparison time. No checkout, ledger, index or shared manifest writes by this lane. Test-only files: `tests/test_m5n_draft_w4.cpp`, `tools/m5n/draft_w4_fixture.hpp`, `tools/m5n/draft_w4_probe.hip`.

The host's `VJ_Q4_DOT8=1` build stanza names the module `long20_draft_w4.co`; the four `stream` symbols and 40-byte compact ABI entries are already in P. For a draft batch `1 <= M <= 4`, take a copy of the prepacked rank-local `DraftW4KA` for the selected vocabulary. Point `xq` at the first **inline** activation row (`+ first*3456` bytes, not a split Q8/scale buffer), `y` at this rank's fp32 logits, and set `y_stride` in floats. After the input producer, dispatch `s.q.dispatch(s.w4[M-1], a, true, (a.rows+255)/256, 1, 1, 256)`; order the existing consumer after the projection. No candidate selection or mapping in this kernel. Keep target verification on the original Q8 weights and path. No host routing, full-vocabulary A/B or deployment done here.

One lane owns a local vocabulary row. Each iteration consumes one K32 block in ascending order, with scalar read-only activation loads, a 16-byte N32 W4 code load and a 2-byte scale load. The identity `x = 16*s4(x>>4) + s4((x&15)^8) + 8` yields two signed dots per packed dword per M row plus four signed weight-sum dots shared across M. The corrected integer dot feeds one fp32 FMA per block. No K pairing, split reduction or activation LDS.

## Reproduction

`bash check.sh all` builds in this directory with `VJ_ALLOW_GPU=0` and local TMPDIR, checks all 1,737 protected hashes after each build, regenerates the local manifest gate from P, runs strict gate (`--max-vgpr 40 --no-atomics --require-abi-set`, no manifest bypass), counts signed dot opcodes and runs the ASan/UBSan CPU test. See `checks.log`, `obj/long20_draft_w4.{co,isa,notes}`, `SHA256SUMS`. The probe embeds the gated `.co` byte-for-byte. TheRock supplies HIP and objdump, installed ROCm supplies llvm-readelf.

CPU: all real10 W4 codes and fp16 scales matched P's `DraftPlanes` byte-for-byte. Actual lane body with emulated dot8 and bounded SRD reads matched an independent unpacked scalar reference bit-for-bit for M1..4 over all ten input rows, 12 N sizes (1..1024 including strip, wave and workgroup tails), strided outputs and guards. All 4,096 signed W4 × signed A8 pairs passed individually. This checks W4 semantics, **not** agreement with Q8 logits or draft quality.

## Simulator probe for owner (built, not run)

```bash
cd /srv/dev-bulk/builds/m5n/fast/team/w4
export VJ_ALLOW_GPU=0 TMPDIR="$PWD/tmp" PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib
sha256sum --quiet -c SHA256SUMS || exit 1
for m in 1 2 3 4; do
  SUMMARY="$PWD/sim$m.json" /srv/dev/projects/irongate/sim/forecast \
    "$PWD/obj/probe" /srv/dev-bulk/builds/m5n/release/work/diag/real10.bin "$m" 1024 \
    >"sim$m.log" 2>&1 || exit 1
done
```

The probe requires forecast's fakekfd environment. M1/2/3/4 use captured input rows starting at 0/1/3/6. It checks every output and all canaries. The capture is a real **dense** Q8 matrix converted to W4, not real lm_head weights. Optional local N from 1 to 262144; N > 1024 repeats those weight rows, only for shape testing. No simulator, GPU, speed or quality claim.
