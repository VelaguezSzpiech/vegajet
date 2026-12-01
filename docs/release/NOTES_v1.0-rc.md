# VegaJet v1.0-rc (draft release notes)

**Status: draft, no tag.** Written for the VJ-404 gate from `git log --format='%s' 8bc6001..HEAD`
grouped by task id. This is a release candidate: the API surface is the thing being frozen, and
the notes deliberately separate **code-complete** from **qualified** so nobody publishes a support
claim the rig has not earned.

`v1.0-rc` freezes `libvegajet-kfd` at `VJ_KFD_1.0`, the CLI and the wire protocol. Breaking changes
after this point require a new major version, not a patch.

## By task id

| ID | Change on the branch | Evidence |
|---|---|---|
| VJ-400 | Row source (mmap, io_uring `O_DIRECT`, preadv fallback), bounded streaming expert loader with prefetch + LRU, exact VRAM/DDR/disk capacity planner; `vj_capacity_bench` plan tests | **CPU-verified (partial)**; loader bandwidth on the rig and the GPU upload / DDR offload backend **awaiting rig** |
| VJ-401 | `RoceTransport` over dlopen'ed libibverbs, fake-verbs conformance suite, `VJ-E0049..0052` refusal codes | **CPU-verified**; the 2-host RoCEv2 allreduce < 6 µs at 4 KiB is **awaiting hardware** (`hw:roce-nics`, `ops/rig_jobs/VJ-401.sh`) |
| VJ-402 | `--role prefill\|decode\|both`, 48 B `kv_ship` manifest with CRC-32C, KV page shipping over `pp::Link` into the decode radix cache (use-after-free fixed); `test_kv_ship`, `test_scheduler_remote` | **CPU-verified**; the serve flag that ships KV and the 2-node GPU run **awaiting hardware** |
| VJ-403 | `libvegajet-kfd` C ABI (`include/vegajet/kfd.h`), hidden visibility, `VEGAJET_KFD_1` version script, `nm` + `abidiff` ABI gates, C consumer test | **CPU-verified**; the real-KFD build and the `sdk-v1` tag are **owner actions** |
| VJ-404 | This gate (`docs/release/GATES.md` §4) | **Open** |

## ABI freeze

- Header: `include/vegajet/kfd.h`; library `libvegajet-kfd.so.1`, SONAME `VEGAJET_KFD_1`.
- Export list is the whitelist in `abi/vegajet_kfd.symbols`; `tools/abi_check.sh` fails on any
  added, removed or renamed symbol, and `abidiff` fails on a changed struct layout.
- `sdk-v1` is tagged by the owner only after the VJ-404 gate night; the example consumer in the
  tree is the compatibility fixture.

## Not claimed

- The two-node paths (disaggregated prefill/decode, RoCE allreduce) have CPU fixtures and no live
  two-host run: no latency or bandwidth number is quoted here.
- Capacity mode is CPU-modelled; the emulated plan's 0.90 efficiency bar is a gate item, not a
  result.
- The AutoCut contract rev 3 (draft PR #9, VJ-207) and the gpt-oss cold-expert split (draft PR #10,
  VJ-209) are **awaiting contract approval** and are not merged, so nothing in this API freeze
  depends on them; approving either after the rc is a new minor version, not a patch.
- gfx900 and MI100 hardware support is not part of `v1.0`; the scripts for those cards refuse to
  run without the hardware.

## Gate gaps blocking the tag

`docs/release/GATES.md` §4: parity (RC3), perf (RC4), zero-spill (RC5), ECC (RC6), capacity mode
(RC9), disaggregation (RC10) and the transport matrix (RC11) need the rig; RC12 (docs numbers) and
RC13 (`sdk-v1`, licensing) need the owner. The CPU rows RC1/RC2/RC7/RC8 pass with
`bash ops/rig_jobs/GATE_NIGHT.sh rc` except the `nm`/`abidiff` row, which needs the KFD library
from the GPU build and is reported as a skip (exit 3) rather than a pass.
