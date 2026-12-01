# VegaJet v0.2.0 — "Plug & Play" (draft release notes)

**Status: draft, no tag.** Written for the VJ-222 gate from `git log --format='%s' 8bc6001..HEAD`
grouped by task id. Every row says what is proven **on this branch with CPU tests** and what is
still **awaiting the rig**. A published announcement may only quote the CPU column as verified;
anything in the rig column stays out of marketing text until the gate night produces the artifact.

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
| VJ-201 | `.vjpack` v2 writer/reader, per-tensor placement, per-card capacity, streaming materialization, `vj_pack_verify` | **CPU-verified**; real-model plan + pack-verify **awaiting rig** (MANUAL_RUN VJ-201) |
| VJ-202 | `eval/` vj-eval: KLD from dumped logits, six-task suite, screen mode | **CPU-verified** |
| VJ-203 | `VEGAJET_LOGITS_DUMP` logprob dumps; KLD reads them | **CPU-verified**; real-model KLD **awaiting rig** (MANUAL_RUN J1) |
| VJ-204 | IR graph + validator + CPU interpreter; Ornith capture; schema-2 GPU binding and replay of L3 attention / L0 MoE | **CPU-verified**; full-layer parity **awaiting owner** (frozen-oracle trace hook) and rig J3/J6 |
| VJ-205 | GGUF v2/v3 adapter, dense/MoE/gpt-oss lowering, RoPE scaling (none/linear/YaRN/Llama3/LongRoPE), `vj_ir_run`; 32 parity + 33 rejection cases, worst logit error 8.3e-7 | **CPU-verified**; schema-2 GPU parity **awaiting rig** |
| VJ-206 | AutoCut `q(p)` bisection driver, `.vjscore` v1, isotonic fit | **CPU-verified (partial)**; `serve` does not apply `VJ_AUTOCUT_P` yet — owner decision |
| VJ-207 | AutoCut estimate and refusal path, `vegajet autocut --explain`; draft PR #9 adds the measured `q(p)` input (`autocut --score FILE`) and the quality-first/speed-first counterfactuals | **CPU-verified (partial)**; PR #9 is a **draft awaiting AutoCut contract rev 3 approval**; measured curves depend on VJ-206 |
| VJ-208 | Cold-expert AVX2 path and the fixed-slot ring `OffloadBackend` | **CPU-verified (host)**; KFD/SDMA qualifier harness not written, rig run **awaiting rig** |
| VJ-209 | AutoCut expert masking before routing, capacity offload with explained refusal; numpy refs max error 7.2e-7 | **CPU-verified (partial)**; the gpt-oss cold path is on **draft PR #10, awaiting contract approval**; concrete quantized cold backend (PR #8) still open |
| VJ-210 | GPU family classifier (`core/gpu_family.*`) over seven sysfs fixtures, exact byte/CU inventory | **CPU-verified**; real sysfs **awaiting rig** (doctor) |
| VJ-211 | USERPTR staging transport, injectable KFD ops | **CPU-verified**; small-BAR host run **awaiting rig** (owner-confirmed host) |
| VJ-212 | Blocking upstream-clang `hsaco` CI for gfx906 + gfx908 with a pinned 113-kernel audit baseline | **CPU-verified**; TheRock build audit **awaiting rig**; 4 kernels still excluded |
| VJ-213 | `vegajet qualify`: parity, 10-minute soak, RAS/ECC delta; anonymised report; aggregator | **CPU-verified**; qualify on the rig **awaiting rig** |
| VJ-214 | `vegajet_fit.py` advisor + Ed25519 catalog signing | **CPU-verified**; ±10 % accuracy report **awaiting rig** |
| VJ-215 | Embedded UI served from the binary with strict CSP; `/vj/v1/rig`, `/vj/v1/plan`, `/vj/v1/logs`, `/vj/v1/advisor` (ranks the in-binary planner catalog, exact-origin CORS allow-list) | **CPU-verified**; signed VJ-214 catalog in the C++ advisor and the advisor job route are still the owner's |
| VJ-216 | Windows remote client (`client/win/`), `windows.yml` | **CPU-verified**; MSVC build + mock-server test and MinGW cross build green on GitHub (PR #8); the LAN run on a Windows box is **awaiting rig** |
| VJ-217 | CPack TGZ/DEB/RPM, hsaco bundle + manifest, `packaging.yml` install test | **CPU-verified**; make the workflow blocking after its first green; GPU package step **awaiting rig** |
| VJ-218 | `doctor --fix` (dry run default), signed-catalog model pull with resume + SHA-256, wizard wiring | **CPU-verified** |
| VJ-219 | Auto serve/bench defaults from the GPU profile + planner, `--report`/`--compare`, VJ-E codes | **CPU-verified**; real-rig defaults **awaiting rig** (VJ-220) |
| VJ-220 | Quickstart, troubleshooting, 13 doc tests; CPU blocks pass on Debian 12, Ubuntu 24.04, Fedora 41 | **CPU-verified**; GPU half of the quickstart **awaiting rig** |
| VJ-221 | OpenAPI, MIT client, C ABI draft, tested router recipes + mock replay | **CPU-verified**; MANUAL_RUN VJ-221 **awaiting rig** |
| VJ-222 | This gate (docs/release/GATES.md §2) | **Open** — see the gate table |

## Install (unchanged shape, new entry point)

```bash
./vegajet setup          # or: sudo dpkg -i vegajet_0.2.0_amd64.deb
vegajet doctor
vegajet models pull ornith-122b
vegajet serve model.GGUF --tp 3
```

Supported distros for the gate: Debian 12, Ubuntu 24.04, Fedora 41. No ROCm install and no manual
driver step is required; the kernel range check is 6.12–7.0.

## Not claimed in this release

- Throughput and parity numbers are the `v0.1.2` scorecard (TP=3, Ornith-122B, 129/129, ECC 0/0).
  Nothing in Phase B re-measured them on the rig for this tag.
- The advisor's ±10 % accuracy is not yet evidenced, and the client-side advisor ranks only the
  in-binary planner catalog: the signed VJ-214 catalog is not served yet.
- The Windows client builds and passes its mock-server test in CI (PR #8) but has not run against a
  real node: treat it as a preview.
- AutoCut's measured-curve input (PR #9, VJ-207) and the gpt-oss cold path (PR #10, VJ-209) are
  draft pull requests **awaiting contract approval** — neither ships in this tag.
- Cross-vendor backends (Vulkan) and multi-rig pipeline parallelism are Phase C work.

## Gate gaps blocking the tag

From `docs/release/GATES.md` §2: UI acceptance (B5), GPU matrix/parity (B6), advisor accuracy
(B7), Windows LAN run (B8) and the three-distro install (B9) have no artifact yet; VJ-206 is partial
(`serve` does not apply `VJ_AUTOCUT_P`), and draft PRs #9 (VJ-207) and #10 (VJ-209) need contract
approval before their code counts as merged. The CPU rows pass except B1's `san` stage, which is red
on the load-dependent `test_transport_roce` race in the VJ-401 test fake (`GATE_NIGHT.sh B` exits
non-zero on it).
