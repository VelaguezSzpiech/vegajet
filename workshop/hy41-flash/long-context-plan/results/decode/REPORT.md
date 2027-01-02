# Independent CPU checks for D01 and D02 — 2026-12-29 12:37–12:41 CET

CPU only. No GPU, `gpuq` reservation, queue, server, push or subagent was used. All runs used
fresh invocations of existing binaries/scripts, `python3 -B`, `PYTHONDONTWRITEBYTECODE=1`,
`OPENBLAS_NUM_THREADS=1`, and `TMPDIR` under this directory. All outputs/artifacts are in this
directory (`/srv/dev/projects/hy41-flash/long-context-plan/results/decode`).

## Binary/source checks (before execution)

`file` and `ldd` were checked for every executable. All CPU test/harness executables are x86-64
ELF binaries dynamically linked only to libstdc++/libgcc/libm/libc (the simulator additionally
to `fakekfd.so`), with no `/dev/kfd` string. The two engine artifacts `hy41_flash`
(`copy2host` and `split2`) were **checked but never executed**.

| Artifact | SHA256 (freshly computed) |
|---|---|
| `spf/copy2host/hy41_flash` | `72a2fc6e26ed6f885f8dd4206ff17d46b1a2462917c08a36cf86493d3621dfaf` (matches F-copy expected) |
| `spf/split2/hy41_flash` | `a9ff2a8477e7e076843e0794395b1ff298d83711717084638e38887e0a835945` (matches F-screen expected) |
| `spf/split2/vj_hy41_stripe_index.hsaco` | `6620aae0814294bc3a2db210e377934c1ff623f65963e44da4643b03a94a7371` (matches F-screen expected) |
| `spf/copy2` | `2777a9bf37607e5b9a50dfb7219894e9bd8b72ed8dbada99a95a391ea3b2f03f` |
| `spf/copy-sanitize` | `8e7fcab17142ca51f285f50faad3ee91ef78bc7ad1d0aa7e35ebb699b7d718ed` |
| `spf/screen_rows` | `acce3cd7a38ec267698a1c8e7808dbacc6641d099f9549642efb9041b4c76ed0` |
| `spf/far_refine` | `33e4141ea58d52b8c3fb6e393255ac9c461dd4bd732969aaeb4209745e628c0a` |
| `spf/direct_plan` | `f7091aa7e11470d92e1c5ab69765d0188034e03675a7ab0aef98b58fe131c372` |
| `spf/sim` | `dc142f9a46e7689880fb28c02aef897ec72f0644d35709957b65a1a592258f07` |
| `spf/copy2host/replay_all` | `2fb39e7a278c5dea50131db92a5f5ebcaeaa69953cb27aa88109fc0e7f177a4c` |
| `spf/split2/replay_all` | `199507f8acbe698f14bdefa4d11515091a253d1473f286ab6397212f51b4aa58` |
| `patches/F-01-screen.md` | `8243c79e37f0f08f5259a9591dc458034c52eb500e305ecc1a01b07dd5f1109a` |
| `patches/F-01-screen.patch` | `fa99f65f45c01f41229f38a694c2c47ad62eafe6dcd2c06319007d7d96d87f2c` |
| `patches/F-02-copy-index.md` | `dd49b229389e03b7a3988a691589983d37f4c5f41eaac32ab7d9b02ca2961fa7` |
| `patches/F-02-copy-index.patch` | `f437936f458a85d2a969d48c30702f71fad25cae5cba9bee21190707dc79c6e5` |

## D01 — F-copy host index (`VJ_HY41_COPY_INDEX`)

Correctness (fresh):
- `copy-sanitize` (ASan+UBSan build): `PASS 99329 copy index checks, 40368 random hits; overlap, ties, long chains, growth`, rc=0.
- CPU launch stand-in (`copy2host/replay_all`, 96-token replay, screen on): 492,438 launches,
  3,695,040 address arguments, `JUNK CHECK PASS`, 0 outside-upload buffers on all three cards.
  Launch traces `launch.0/1/2` with copy-index **off** vs **on** are byte-identical:
  `launch.0` `8981a67d5fb25ba8e89c8d6510920079aa3330bdcf89f56a7ec121032fc9f18f`,
  `launch.1` `a8a8b938e1c7c3bae2709a53684d22115606a10946cb30100756cadd81152973`,
  `launch.2` `09dc613c7719dc99d2aac81397ab0f468bc0637b71b0c98b3397963bf9583c97`.
  Both arms used `COPY_TEST=1`, `VJ_HY41_SCREEN_ROWS=1`, `COPY_INDEX=0/1`; no difference.

Performance (fresh `copy2`, median over its alternating 5 baseline / 4 indexed trials; includes
construction/destruction; synthetic fresh and edit cases; single fresh run on shared CPU):
- code 65,536: fresh saved 40.66 µs/lookup, edit 32.51 µs/lookup
- code 200,000: fresh 136.22 µs, edit 92.60 µs
- code 980,144: fresh 760.70 µs, edit 569.54 µs
- tool 65,536: fresh 41.34 µs, edit 30.11 µs
- tool 200,000: fresh 129.11 µs, edit 99.30 µs
- tool 980,144: fresh 803.89 µs, edit 566.91 µs
  (copy counts unchanged: code 294 tokens 289/107 rounds, 5/9 or 187/204 copies; tool 203 tokens 190/76 rounds, 13/18 or 127/141.)

`agent.py` offline proxy (fresh, uses stored M3 profiles; not observed GPU throughput):
code/tool proxy 126.0/131.8 tok/s at 64K, 125.7/130.1 at 200K, 109.6/111.0 at 980K; break-even
extra µs/round 9364/11160, 7417/8800, 6374/7196.

## D02 — F-screen deep search (`VJ_HY41_SCREEN_ROWS`)

Correctness (fresh):
- `screen_rows`: `PASS 3813644 score bounds pairs, tail and inactive row guards`, rc=0.
- `far_refine`: `PASS 22995 exhaustive cells, local and both peers, tails and ties`, rc=0.
- `direct_plan`: `PASS direct width 0: 720 plan cases`; with `VJ_HY41_DIRECT=4`:
  `PASS direct width 4: 720 plan cases`; with `VJ_HY41_DIRECT=4 VJ_HY41_SCREEN_ROWS=1`:
  `PASS direct width 4: 720 plan cases`; with screen only: `PASS direct width 0: 720 plan cases`.
- `hy41_hazard_check.py` on delivered `hsaco:vj_hy41_far_screen_rows`:
  `PASS vj_hy41_far_screen_rows: 353 instructions, 0 places` (1/1 kernels).
- `flow.py` on delivered `hsaco`: `vj_hy41_far_refine` 4345 instr 0 hazards,
  `vj_hy41_far_screen_rows` 353 instr 0 hazards, `vj_hy41_stripe_scan` 4605 instr 0 hazards.
- Combined stand-in replay above also exercised the F-01 screen dispatch with copy-index on/off;
  `JUNK CHECK PASS`, 492,438 launches, 3,695,040 address args, 0 outside buffers.

Performance: the existing D02 performance path is the fake-KFD CPU simulator (`spf/sim`).
A fresh `record.py --summary ... sim split2/vj_hy41_stripe_index.hsaco 980143 4 2` was started
with `DEEP` set to the M3 stripe module, but did not finish within its 100 s timeout (rc=124,
`d02_sim.log`); consistent with the shared-machine simulator pauses documented in
DECODE-LONG. **No fresh simulated µs number is claimed here.** Existing `split2/sim-980143-4-2.json`
is prior evidence only (not fresh): query 11.104 µs, scan 70.573 µs, screen 60.964 µs,
refine 45.194 µs.

## Limits / non-claims

- CPU only; no GPU execution, no hardware parity, no recall, no end-to-end tok/s, no promotion
  or default change is claimed. `hy41_flash` was not run.
- D01 numbers are synthetic host microbench/proxy on a shared machine (one fresh run; not
  device performance). D02 has no completed fresh performance measurement within the 4-minute
  budget/timeout.
- Raw logs: `d01_cpu.log`, `d02_cpu.log`, `d02_extra.log`, `d01_replay.log`,
  `d01_replay_off.log`, `d02_sim.log`, plus replay trees under this directory.
