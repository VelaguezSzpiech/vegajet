# Solo A/B Harness (`bpair`)

Standalone CPU oracle, AMDGPU ISA simulator (`forecast`) A/B harness, and cold-L2 A/B harness comparing two compatible solo kernels (`solo4`, `solo8`, `solo_down`; control default `/srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_solo.hip` at `c257eb23`, plus a second candidate `.hip` source argument with identical `GemvSetFastKA` ABI and grid).

All source trees (`P=/srv/dev/projects/m5n-fast`, `B=/srv/dev-bulk/builds/m5n/fast`, `R=/srv/dev-bulk/builds/m5n/release`) were left unmodified. All compiles and code-object extractions ran via `bash "$B/verified-build"` with `VJ_ALLOW_GPU=0`.

## Concrete Files

Located under `/srv/dev-bulk/builds/m5n/fast/agents/bpair`:

- Fixtures & ABI:
  - `abi`: kernarg byte map (`solo4=640`, `solo8=640`, `solo_down=640`).
  - `fixture.hpp`: capture loader (`$R/work/diag/real20.bin`, `$R/work/ten100.xSt4H2/route.bin`), packed Q8 layout builder, and unpacked scalar reference (`Data::ref`).
  - `down_fixture.hpp`: slim down projection fixture (`slim::Projection`) for `K in {512, 1280, 1536, 1600, 1632, 4096}`, `M=1`, `D=3072` (including latent route slices for `K=1600,1632`).
  - `prefix.hpp`: pure-CPU `OpenCpu` GDP gate + BF16 router reference (`nh=8`, `R=512`) derived from `B/joint/solo/m1prefix/prefix.h`.
- Harness & Oracle Sources:
  - `cpu_oracle.cpp`: standalone CPU oracle verifying M1 up `S4=6912` (`{1024,3072,1536,512,768}`) and `S8=6144` (`{1024,3072,1536,512}`) across `real`/`route` and `gate=0/1`, plus M1 down `K=512,1280,1536,1600,1632,4096` at `N=3072`, with alternating `0xaa`/`0x55` poison and `pad=32` guard checks.
  - `probe_up.hip`: isolated M1 up A/B probe loading `ctrl.co` and `cand.co` via `hipModuleLoad` / `hipModuleLaunchKernel` (comparing directly against `c257eb23` solo, not old `tile2d`), preserving alternating arm order, alternating `0x55`/`0xaa` output & gate/router poison, `pad=32` pre/post/stride guards, `0xff` scratch guards, and `64 MiB` `scrub` L2 flush in cold mode (`-DPROBE_ONLY` for `sim-up`, GPU build for `cold-up`).
  - `probe_down.hip`: isolated M1 down A/B probe loading `ctrl.co` and `cand.co` via `hipModuleLoad` / `hipModuleLaunchKernel` for `K in {512, 1280, 1536, 1600, 1632, 4096}`, preserving alternating arm order, alternating `0x55`/`0xaa` output & `G=32` guard poison, `0xff` scratch guards, and `64 MiB` `scrub` L2 flush in cold mode (`-DPROBE_ONLY` for `sim-down`, GPU build for `cold-down`).
- Scripts & Built Binaries:
  - `build_solo_tests.sh`: builds only isolated up/down tests (`cpu_oracle`, `sim-up`, `sim-down`, `cold-up`, `cold-down`) and `ctrl.co`/`cand.co` + disassembly + `vj_strict_gate.py --max-vgpr 40 --kernarg-map abi --require-abi-set` + `sha256sum` manifest (`out/<tag>/build.sha256`).
  - `run_cpu_oracle.sh`: runs `cpu_oracle` against `$R/work` (`VJ_ALLOW_GPU=0`), logging to `logs/cpu_oracle.log`.
  - `run_sim_ab.sh`: runs CPU simulator (`irongate/sim/forecast`) A/B smoke across all 14 cases (`S4=6912`, `S8=6144` x `real`/`route` x `gate=0/1`, and `down` `K=512,1280,1536,1600,1632,4096` at `N=3072`), saving logs and JSON summaries under `logs/<tag>/`.
  - `run_cold_ab.sh`: cold-L2 GPU A/B runner (refuses to run unless `VJ_ALLOW_GPU=1`) covering M1 `S4=6912`, `S8=6144` (`gate=0/1`) and `down` `K=512,1280,1536,1600,1632,4096` (`41` paired alternating trials + 2 warmup pairs).
  - Compiled deliverables: `cpu_oracle`, `sim-up`, `sim-down`, `cold-up`, `cold-down`.
  - Stock-vs-stock outputs & logs: `out/stock_vs_stock/{ctrl.co,cand.co,ctrl.isa,cand.isa,ctrl.gate,cand.gate,build.log,build.sha256}`, `logs/cpu_oracle.log`, `logs/stock_vs_stock/{sim-*.log,sim-*.json,sim_summary.txt}`.

## Reproducible Commands

```bash
cd /srv/dev-bulk/builds/m5n/fast/agents/bpair

# 1. Build isolated up/down tests + stock-vs-stock code objects (or pass candidate .hip)
VJ_ALLOW_GPU=0 ./build_solo_tests.sh
# With a candidate kernel (second source argument; control defaults to c257eb23 vj_m5n_solo.hip):
# VJ_ALLOW_GPU=0 ./build_solo_tests.sh /path/to/candidate_solo.hip
# Or explicit control + candidate:
# VJ_ALLOW_GPU=0 ./build_solo_tests.sh /srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_solo.hip /path/to/candidate_solo.hip

# 2. Run standalone CPU oracle
VJ_ALLOW_GPU=0 ./run_cpu_oracle.sh

# 3. Run CPU simulator A/B comparison (S4=6912, S8=6144 gate/non-gate real/route, down K=512..4096)
# Note: add SIM_NOPAUSE=1 if a standing server holds VRAM on >=2 cards.
VJ_ALLOW_GPU=0 ./run_sim_ab.sh --no-build
# Or build + simulate a candidate kernel directly:
# VJ_ALLOW_GPU=0 ./run_sim_ab.sh /path/to/candidate_solo.hip

# 4. Run cold-L2 GPU A/B comparison (requires gpuq reservation + VJ_ALLOW_GPU=1; NOT run here)
# VJ_ALLOW_GPU=1 ./run_cold_ab.sh /path/to/candidate_solo.hip
```

## Verification (`VJ_ALLOW_GPU=0`, CPU only)

- `bash -n build_solo_tests.sh run_cpu_oracle.sh run_sim_ab.sh run_cold_ab.sh`: passed (exit 0).
- `VJ_ALLOW_GPU=0 ./build_solo_tests.sh`: passed (`BUILD PASS tag=stock_vs_stock`); all compiles/extractions logged through `B/verified-build`; `vj_strict_gate.py` passed (`solo4` 31 VGPR, `solo8` 39 VGPR, `solo_down` 19 VGPR, 0 spills, `<=40` VGPR, ABI `640` B). Two-source-argument path (`./build_solo_tests.sh "$P/ops/kernels/m5n/vj_m5n_solo.hip" tmp/cand_smoke.hip --kernels-only --tag smoke2`) also verified and cleaned up.
- `VJ_ALLOW_GPU=0 ./run_cpu_oracle.sh`: passed all 14 cases (`ALL CPU ORACLE CHECKS PASS` in `logs/cpu_oracle.log`).
- `SIM_NOPAUSE=1 SIM_WORKERS=4 VJ_ALLOW_GPU=0 ./run_sim_ab.sh --no-build`: passed all 14 full-grid simulator cases (`M=1 N=6912 S=4` and `M=1 N=6144 S=8` for `real`/`route` and `gate=0/1`, plus `M=1 N=3072` `K=512,1280,1536,1600,1632,4096`), with `CPU/ctrl/cand+guards exact` and `delta_us=0.000` in `logs/stock_vs_stock/sim_summary.txt` (stock vs stock).
- GPU refusal guards with `VJ_ALLOW_GPU=0`: `./run_cold_ab.sh`, `./cold-up`, and `./cold-down` all exited with `rc=2` without touching any GPU.
- `sha256sum --quiet -c /srv/dev-bulk/builds/m5n/fast/PROTECTED.sha256`: `PROTECTED_SHA256_OK`.
