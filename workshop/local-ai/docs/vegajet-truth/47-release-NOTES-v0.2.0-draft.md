# VegaJet v0.2.0 — "Plug & Play" (draft release notes)

**Status: draft, no tag.** Written for the VJ-222 gate from `git log --format='%s' 8bc6001..HEAD`
grouped by task id, `docs/release/GATES.md` §2 and the rig run of 2026-12-01
(rig-results/2026-12-01). Every row says what is proven on CPU, what the rig has now verified, and
what is still open. A published announcement may quote only the verified columns; anything in the
rig column stays out of marketing text until the artifact is in `gate-evidence/B/`.

**File location.** The gate rows (B0, B10) name `docs/release/NOTES_v0.2.0.md`, the path this file
has always had. `release/docs/` holds what ships (`CLI_REFERENCE.md`, `OPERATIONS.md`,
`NOTES_v0.1.3.md`); if the integrator copies this file there at tag time, the gate row moves with it —
either way there must be exactly one copy in the release commit.

Phase B turns a source build into an installable appliance: one setup command, an embedded web UI,
a Windows client, distro packages, and a signed model catalog. Parity and throughput claims are
unchanged from `v0.1.2` — this release adds packaging and operator surface, not new engine math.

## Highlights

- `.vjpack` v2: per-tensor placement, per-card capacity plan, streaming CPU materialization with
  bounded memory and per-rank SHA-256; `vegajet plan --write-pack` and `vj_pack_verify`.
- The web UI ships inside the binary: `vegajet serve` serves `ui/` with a strict CSP, plus JSON
  routes for Rig, Plan, Logs and Advisor.
- A remote client for Windows (`vegajet.exe`) with its own CI workflow.
- TGZ/DEB/RPM packages from CPack, built against the glibc floor, with the `.hsaco` bundle and a
  SHA-256 manifest; `packaging.yml` runs an install test on Debian 12 and Ubuntu 24.04.
- `vegajet setup`, `vegajet doctor --fix` (dry run by default, user-level fixes only) and a
  resumable, SHA-256-verified model pull from a signed catalog.
- `vj-eval`: KLD, a six-task suite, `--screen 100`, compare mode; the AutoCut bisection driver
  writes `.vjscore` v1.
- A planner that matches the Python reference on 160 fixtures, and AutoCut routing on the CPU path.

## By task id

| ID | Change on the branch | Evidence |
|---|---|---|
| VJ-200 | Standalone planner (`planner/`, `vj_planner`), 160 fixtures match `tools/vegajet_plan.py` | **CPU-verified** |
| VJ-201 | `.vjpack` v2 writer/reader, per-tensor placement, per-card capacity, streaming materialization, `vj_pack_verify` | **CPU-verified**; real-model plan + pack-verify **verified on the rig 2026-12-01** (the pack loads and every result line is identical with and without it; LM head only) |
| VJ-202 | `eval/` vj-eval: KLD from dumped logits, six-task suite, screen mode | **CPU-verified** |
| VJ-203 | `VEGAJET_LOGITS_DUMP` logprob dumps; KLD reads them | **CPU-verified**; real-model KLD from the J1 logits dump **awaiting rig** |
| VJ-204 | IR graph + validator + CPU interpreter; Ornith capture; schema-2 GPU binding and replay of L3 attention / L0 MoE | **CPU-verified**; full-layer parity **awaiting owner** (frozen-oracle trace hook) and rig J3/J6 |
| VJ-205 | GGUF v2/v3 adapter, dense/MoE/gpt-oss lowering, RoPE scaling (none/linear/YaRN/Llama3/LongRoPE), `vj_ir_run`; 32 parity + 33 rejection cases, worst logit error 8.3e-7 | **CPU-verified**; schema-2 GPU parity **awaiting rig** |
| VJ-206 | AutoCut `q(p)` bisection driver, `.vjscore` v1, isotonic fit | **CPU-verified (partial)**; `serve` does not apply `VJ_AUTOCUT_P` yet — owner decision |
| VJ-207 | AutoCut estimate and refusal path, `vegajet autocut --explain`; draft PR #9 adds the measured `q(p)` input (`autocut --score FILE`) and the quality-first/speed-first counterfactuals | **CPU-verified (partial)**; PR #9 is a **draft awaiting AutoCut contract rev 3 approval**; measured curves depend on VJ-206 |
| VJ-208 | Cold-expert AVX2 path and the fixed-slot ring `OffloadBackend` | **CPU-verified (host)**; KFD/SDMA qualifier harness not written, rig run **awaiting rig** |
| VJ-209 | AutoCut expert masking before routing, capacity offload with explained refusal; numpy refs max error 7.2e-7 | **CPU-verified (partial)**; the gpt-oss cold path is on **draft PR #10, awaiting contract approval**; concrete quantized cold backend (PR #8) still open |
| VJ-210 | GPU family classifier (`core/gpu_family.*`) over seven sysfs fixtures, exact byte/CU inventory | **CPU-verified**; real sysfs **verified on the rig 2026-12-01** (`doctor --json` 30 PASS / 0 WARN / 0 FAIL on 3 cards) |
| VJ-211 | USERPTR staging transport, injectable KFD ops | **CPU-verified**; small-BAR host run **awaiting rig** (owner-confirmed host) |
| VJ-212 | Blocking upstream-clang `hsaco` CI for gfx906 + gfx908 with a pinned 113-kernel audit baseline | **CPU-verified**; TheRock build audit **awaiting rig**; 4 kernels still excluded |
| VJ-213 | `vegajet qualify`: parity, 10-minute soak, RAS/ECC delta; anonymised report; aggregator | **CPU-verified**; **verified on the rig 2026-12-01** (`vegajet qualify` PASS) |
| VJ-214 | `vegajet_fit.py` advisor + Ed25519 catalog signing | **CPU-verified**; the ±10 % accuracy report (B7) is **still open** |
| VJ-215 | Embedded UI served from the binary with strict CSP; `/vj/v1/rig`, `/vj/v1/plan`, `/vj/v1/logs`, `/vj/v1/advisor` (ranks the in-binary planner catalog, exact-origin CORS allow-list) | **CPU-verified**; signed VJ-214 catalog in the C++ advisor and the advisor job route are still the owner's |
| VJ-216 | Windows remote client (`client/win/`), `windows.yml` | **CPU-verified**; MSVC build + mock-server test and MinGW cross build green on GitHub (PR #8); the LAN run on a Windows box is **awaiting rig** |
| VJ-217 | CPack TGZ/DEB/RPM, hsaco bundle + manifest, `packaging.yml` install test | **CPU-verified**; **verified on the rig 2026-12-01** (packaging step PASS); make the workflow blocking after its next green |
| VJ-218 | `doctor --fix` (dry run default), signed-catalog model pull with resume + SHA-256, wizard wiring | **CPU-verified** |
| VJ-219 | Auto serve/bench defaults from the GPU profile + planner, `--report`/`--compare`, VJ-E codes | **CPU-verified**; real-rig defaults exercised by VJ-220 **on the rig 2026-12-01** (PASS) |
| VJ-220 | Quickstart, troubleshooting, 13 doc tests; CPU blocks pass on Debian 12, Ubuntu 24.04, Fedora 41 | **CPU-verified**; **verified on the rig 2026-12-01** (GPU half PASS) |
| VJ-221 | OpenAPI, MIT client, C ABI draft, tested router recipes + mock replay | **CPU-verified**; **verified on the rig 2026-12-01** (chat, streamed chat, OpenAI and Anthropic SDK recipes) |
| VJ-222 | This gate (`docs/release/GATES.md` §2) | **Open** — CPU rows green 2026-12-01; B5/B6/B7/B8/B9/B10 open, see the gate table |

## Install (unchanged shape, new entry point)

```bash
./vegajet setup          # or: sudo dpkg -i vegajet_0.2.0_amd64.deb
vegajet doctor
vegajet models pull ornith-122b
vegajet serve model.GGUF --tp 3
```

Supported distros for the gate: Debian 12, Ubuntu 24.04, Fedora 41. No ROCm install and no manual
driver step is required; the kernel range check is 6.12–7.0.

## Verified Universal Engine Baseline (`feat/universal-engine` @ `ad1fda6`)

Measured on `3× AMD Instinct MI50 32 GB` (`gfx906`, PCIe BAR0 P2P, `150 W` cap, `-DVEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12`), **`0 UE / 0 CE / 0 DE`** (`rasStop=null`, `ceDelta={}`), **`TMem = 44–48 °C`** (`< 65 °C`):

- **Offline Gates:** `EQ1/EQ3 GATE: PASS (13/13 kernels)`, `vj_vm_straight.hsaco` (`VGPR<=63`, `0` SGPR spills, `0 B` spill, `.text=23,148 B`, `lds_dword=0`), `vj_vm_verify.hsaco` (`M=2..12`, `VGPR<=64`, `0` SGPR spills, `0 B` spill, `.text=22,656 B`, `lds_dword=0`), `vj_moe_eq2.hsaco` (`VGPR<=63`, `0` SGPR spills, `0 B` spill, `.text=7,404 B`, `lds_dword=0`), `vj_prefill_w4a8.hsaco`/`vj_prefill_seq.hsaco` (`VGPR<=63/54`, `0` SGPR spills, `0 B` spill, `.text=3,064/6,700 B`, `lds_dword=0`); CPU `-Werror` `ctest`: `332/336` passed (4 pre-existing unrelated failures: `test_cli_reference`, `test_interp_dense_qwen3`, `test_interp_qwen4exp_e2e`, `test_universal_e2e`); `tools/privacy_audit.sh`: `PASS (rc=0)`.
- **`Qwen4-35B-A3B-UD-Q4_K_XL` (`TP=3`):**
  - Raw `M=1` Decode (`VEGAJET_MTP_K=0`, default): **`99.6–104.1 tok/s` warm** (`9.60–10.04 ms/tok` wall, `9.18–9.23 ms/tok` GPU), **`4/4` token-identical parity**, `81/81` straight-line launch coverage.
  - Batched Prefill (`VEGAJET_SWEEP_PP=512`, `VEGAJET_PREFILL_W4A8=1`): **`924.5 tok/s` (`553.8 ms`)**, `2/2` parity.
  - Opt-In Speculative Verify (`M=2..12` unblocked, `2/2` parity): `VEGAJET_MTP_K=1 + VEGAJET_EQ2_MOE_UNION=1` = `64.6 tok/s` warm (`15.47 ms/tok`, `0.55` mean accept); `VEGAJET_MTP_K=2 + VEGAJET_SPEC_CASCADE=1` = `52.0 tok/s` warm (`19.24 ms/tok`, `0.28` mean accept). Keep `VEGAJET_MTP_K=0` and `VEGAJET_EQ2_MOE_UNION=0` default-off until verify super-kernel fusion eliminates the `2.4×` verify step overhead.
- **`Flint Q8_0` (`TP=3`, cross-architecture):** Raw `M=1` Decode = **`73.1 tok/s` (`13.69 ms/tok`)** (~100% Rank 1 HBM2 saturation via double-buffered `vj_vm_gemm.hip`).

## Verified on the rig (2026-12-01, historical `v0.1.x` Ornith baseline)

3× MI50 32 GB (gfx906), TheRock 7.12, PCIe only, 150 W caps. Rig rows of `GATES.md` §2 covered by
that run:

- **Parity** TP=2: 32/32 + MTP 129/129 + Hybrid 129/129; TP=3 at the pinned split: 32/32 + Hybrid
  129/129, MTP 4/129 informational (DEC-010). Spill 0 B, UE/DE 0/0.
- **Measured throughput** (development build): raw TP=3 ~178 tok/s; Hybrid 342–352 tok/s at TP=2 and
  415–424 tok/s at TP=3 with the pinned split, both 129/129. These are the only throughput numbers
  this release may quote.
- **`vegajet qualify` (VJ-213)** PASS, **packaging step (VJ-217)** PASS, **quickstart GPU half
  (VJ-220)** PASS, **serve smoke + client recipes (VJ-221)** PASS — chat, streamed chat, OpenAI and
  Anthropic SDK recipes.
- **`.vjpack` (VJ-201, opt-in `--pack`)** loads on the real model and every result line is identical
  with and without it. It serves the LM head only so far (833.6 MiB of 4.38 GB), so there is no
  load-time gain yet.
- **C ABI device consumer (VJ-403-devices)** PASS: 1 device, 240 SIMD, 32 GiB.

## Not claimed in this release

- Phase B changed packaging and operator surface, not engine math: raw decode and Hybrid throughput
  are the `v0.1.2` kernels. Quote only the measured numbers above; there is no new benchmark of a
  packaged binary.
- **`.vjpack` serves only the LM head.** Per-tensor placement and the streaming materializer are
  exercised on the CPU and the pack is verified on the real model, but GPU upload of the remaining
  tensors and the serving wiring are not in this release.
- **VJ-208 has no SDMA return path.** The KFD runtime has no SDMA queue, so the cold-expert bench
  returns through a compute copy and the `kfd-sdma` qualifier fails by rule. Ring, latency (p99
  451 µs) and parity (1.2e-7) pass on an MI50. The SDMA return is pending.
- **MTP-K4 speculative decoding is not exactly lossless at TP=3** (DEC-010): the M>1 verify kernels
  are not batch-invariant with M=1 decode, a near-tied token flips with the GDN/MoE split (3–62/129
  on the prose trace, 4/129 at the pinned split). TP=2 is exact on every metric; TP=3 is gated on
  32/32 + Hybrid 129/129 at the pinned split; raw decode is exact everywhere.
- **`test_vk_dense` fails on RADV (MI50)** by 1.3e-4 at one element (passes on llvmpipe). Vulkan is a
  Phase C item and a beta flag here.
- **TP=1 cannot hold Ornith-122B-AD-D4** (42.8 GiB/GPU > 32 GiB), so gate B's TP 1,2,3 matrix is only
  producible for TP=2 and TP=3 on the reference model.
- The advisor's ±10 % accuracy is not yet evidenced, and the client-side advisor ranks only the
  in-binary planner catalog: the signed VJ-214 catalog is not served yet.
- The Windows client builds and passes its mock-server test in CI (PR #8) but has not run against a
  real node: treat it as a preview.
- AutoCut's measured-curve input (PR #9, VJ-207) and the gpt-oss cold path (PR #10, VJ-209) are
  draft pull requests **awaiting contract approval** — neither ships in this tag.
- Cross-vendor backends (Vulkan) and multi-rig pipeline parallelism are Phase C work.

## Gate status at the 2026-12-01 draft

**CPU rows, all green** (`bash ops/rig_jobs/GATE_NIGHT.sh B`, 2026-12-01): B1 (configure, `-Werror`
build, `ctest`, `opt` 264/264, `san` 263/263, `selftests`, `privacy`), B2 privacy `rc=0`, B3 UI static
test both ways, B4 mock API smoke (health, one model, UI html, `data: [DONE]`), B4b packaging tests +
`cpack` (TGZ/DEB/RPM). The earlier red `test_transport_roce` on the `san` stage is fixed: the VJ-401
test fake now drops a delivery into a deregistered region instead of writing into freed memory.

**Rows that are not closed** — each one blocks the tag until its artifact exists or the integrator
names it here as a known limitation:

| Row | What is missing |
|---|---|
| B0 | The release commit itself: `project(VegaJet VERSION 0.2.0)`, this file at its release path, `CHANGELOG.md` |
| B5 | UI acceptance: ten scripted browser steps with screenshots on a LAN box |
| B6 | `doctor --json` preflight block on the rig and a `--max-drop 2` score; TP=1 is impossible on this model |
| B7 | Advisor accuracy report (VJ-214, two models within ±10 %) |
| B8 | One Windows LAN run with the exe SHA-256 and Windows version |
| B9 | First token on three distros from the packages (Debian 12, Ubuntu 24.04, Fedora 41) |
| B10 | The bundle itself: `tools/gate_evidence.py --gate B ... ` then `--verify gate-evidence/B` |

Open code gaps: VJ-206 is partial (`serve` does not apply `VJ_AUTOCUT_P`), and draft PRs #9 (VJ-207) and
#10 (VJ-209) need contract approval before their code counts as merged.

## Hardware-blocked ids

Not "supported", code-complete at most: VJ-301 (XGMI bridge), VJ-307 (MI100/gfx908), VJ-312
(MI25/gfx900), VJ-310 (Radeon VII on Windows), VJ-401 (RoCE NICs), VJ-402 / VJ-311 (second node).
