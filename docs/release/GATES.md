# Release gates — VJ-111, VJ-222, VJ-313, VJ-404

One page per gate: every check as a row, the exact command, the state on `sprint/v0.2-base` as
reported by `docs/plan/STATUS.md`, and what the owner does at the end. Sources:

| Gate | Release | Plan section |
|---|---|---|
| VJ-111 | `v0.1.3` (Phase A) | `docs/plan/TECH_PHASE_A_INFRA.md` §"VJ-111 — nightly gate / release" |
| VJ-222 | `v0.2.0` "Plug & Play" (Phase B) | `docs/plan/TECH_UI_WINDOWS_DOCKING.md` §3 |
| VJ-313 | `v0.3.0` (Phase C) | `docs/plan/TECH_PHASE_C.md` §9 |
| VJ-404 | `v1.0-rc` | `docs/plan/TECH_PHASE_D.md` §6 |

**State vocabulary.** `MET (CPU)` = the check is a CPU check and passes on this branch.
`NEEDS RIG` = the check needs the GPU rig (or two hosts / a Windows box) and has a step in
`ops/rig_jobs/MANUAL_RUN.sh` or a job list in `ops/rig_jobs/`. `NEEDS OWNER` = a human decision,
signature, or tag. `NOT MET` = a prerequisite is still partial on the branch. No agent creates a
tag, pushes, or connects to the rig (`AGENTS.md`, `LANE_RULES.md`).

**CPU half of every gate.** `bash ops/rig_jobs/GATE_NIGHT.sh A|B|C|rc` runs the CPU rows below,
prints a PASS/FAIL/SKIP table, and exits non-zero on any failure (3 when a row was skipped, so a
green table is never mistaken for a closed gate). `--dry-run` prints the commands only.

**Current CPU state at HEAD (this is why A1/B1 say NOT MET).** Full CTest is red on one test:
`test_vegajet_fit` fails because `docs/errors.json` grew to 52 codes (VJ-401 added `VJ-E0049..0052`)
while `tests/python/test_vegajet_fit.py` still asserts `len(codes) <= 48` and `docs/ERRORS.md` was
not regenerated for the four new codes. Reproduce with
`ctest --test-dir build-gate -R '^test_vegajet_fit$' --output-on-failure`. The fix belongs to the
lane that merged VJ-401 (raise/split the cap, regenerate `docs/ERRORS.md`); the gate does not ship
around it and no lane may edit the test to make the gate green.

**Privacy.** `tools/privacy_audit.sh` returns `rc=0` on this branch (`PRIVACY AUDIT: PASS` over the
working tree and the commit range since `8bc6001`). The GEMINI/CLAUDE symlink failures quoted in the
Phase B/C/D plan text and §7 of `TECH_PHASE_D.md` are historic: `CLAUDE.md` and `GEMINI.md` are
regular files here and the audit no longer stops. Do not weaken the audit to make a gate green.

---

## 1. VJ-111 — Phase A gate → `v0.1.3`

Acceptance (`TECH_PHASE_A_INFRA.md`): full-rig nightly against the VJ-105 goldens, **175.6 tok/s
±1 %**, **129/129** exact parity, zero spill, zero ECC delta, power/thermal inside limits, all
prerequisite evidence on file. The throughput tolerance is set explicitly to 1 % with
`--max-drop 1`; the helper default (2 %) is the Phase B number, not this gate's.

| # | Check | Exact command | State |
|---|---|---|---|
| A1 | Release CPU build, `-Werror`, full CTest | `cmake -S . -B build-gate -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON && cmake --build build-gate -j2 && ctest --test-dir build-gate --output-on-failure` | **NOT MET at HEAD** — build green (606 targets), CTest red on `test_vegajet_fit` (see the note above) |
| A2 | CPU CI stages (`opt`, `san`, `selftests`, `privacy`) | `python3 tools/ci_regression.py --cpu-only --jobs 2 --report ci-report-a.json` | **NOT MET at HEAD** — `selftests` and `privacy` pass; `opt`/`san` run CTest and inherit the `test_vegajet_fit` failure |
| A3 | Privacy audit | `bash tools/privacy_audit.sh; echo rc=$?` → `rc=0` | MET (CPU) |
| A4 | Tool self-tests (regression gate, bench diff, hsaco audit) | `python3 tools/ci_regression.py --self-test` | MET (CPU) |
| A5 | Golden capture on the frozen oracle | `MANUAL_RUN.sh` step **J1** (`tools/golden_capture.py`, writes `manifest.json`) | NEEDS RIG |
| A6 | GPU matrix TP 1,2,3 with **1 %** tolerance | `python3 tools/ci_regression.py --gpu-matrix 1,2,3 --max-drop 1 --baseline-dir rig-results/baseline --model "$VEGAJET_MODEL_PATH" --vegajet build/gpu-gfx906/vegajet --out-dir rig-results/gpu-matrix` — this is `MANUAL_RUN.sh` step **J2** with `--max-drop 1` added; J2 itself runs the 2 % helper default and does **not** satisfy A6 on its own | NEEDS RIG |
| A7 | 175.6 tok/s ±1 % | inside A6: `tp3.json` throughput vs baseline, `--max-drop 1`; baseline scorecard in `rig-results/baseline` | NEEDS RIG |
| A8 | 129/129 exact parity | inside A6: `parity` stage of `ci_regression.py` (32/32 code + 129/129 speculative, complete) | NEEDS RIG |
| A9 | Zero spill | inside A6: `spill` stage, every `private_segment` = 0 B and reported | NEEDS RIG |
| A10 | Zero ECC delta | inside A6 (`ue`/`de` stages) plus `tools/vj_commit_gate.sh` step 5 (`COMMIT_GATE_ECC: UE=0 DE=0`) | NEEDS RIG |
| A11 | Power/thermal limits | `MANUAL_RUN.sh` step **J1** `vegajet doctor` + `hw_profile` capture; no power/clocks/VBIOS change anywhere | NEEDS RIG |
| A12 | Prerequisite evidence on file | `docs/plan/STATUS.md` Phase A rows: VJ-105 (J1), VJ-107, VJ-109 (GPU compile job = VJ-212) | NEEDS OWNER — VJ-107 is **Partial** (T-25 power fix, AQL deadlock patch), so A12 is **NOT MET** |
| A13 | Archive sanitized logs + manifests | `gate-evidence/A1..A12` + `sha256sum gate-evidence/* > gate-evidence/SHA256SUMS` | NEEDS OWNER |

Blocking gaps: A5–A11 have never run on the rig; A12 fails because VJ-107 is partial. A gate with
a partial prerequisite is not "tag with known issues" unless the owner downgrades it in writing in
the release notes.

Packaging is not a Phase A criterion: `v0.1.3` is a source release. The first packaged artifact is
gate B (row B4b), and both later gates re-use those packages.

Owner tag (after A1–A13 are green or explicitly downgraded):

```bash
git switch sprint/v0.2-base && git pull --ff-only
git status --porcelain            # must be empty
git tag -s v0.1.3 -m "VegaJet v0.1.3"
git push origin v0.1.3            # owner only; agents never push
```

---

## 2. VJ-222 — Phase B gate → `v0.2.0` "Plug & Play"

Entry (`TECH_UI_WINDOWS_DOCKING.md` §3.1): dependencies VJ-201/209/210/211/212/213/214/215/216/
218/219/220/221 closed; clean tree at the gate commit; rig idle; version bumped in
`project(VegaJet VERSION ...)`; `CHANGELOG.md` and release notes updated.

| # | Check | Exact command | State |
|---|---|---|---|
| B0 | Entry: version bumped, `CHANGELOG.md` updated, notes drafted | `grep -n 'project(VegaJet VERSION 0.2.0' CMakeLists.txt` (owner edit, not a lane edit), `CHANGELOG.md`, `docs/release/NOTES_v0.2.0.md` | NEEDS OWNER |
| B1 | CPU build + CI report | `cmake -S . -B build-gate -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build-gate -j2 && python3 tools/ci_regression.py --cpu-only --jobs 2 --report ci-report.json` — pass: `opt`, `san`, `selftests`, `privacy` all passing | **NOT MET at HEAD** — `selftests`/`privacy` pass, the full CTest stage inherits the `test_vegajet_fit` failure |
| B2 | Privacy audit | `bash tools/privacy_audit.sh; echo rc=$?` → `rc=0` | MET (CPU) |
| B3 | UI static test (both ways) | `python3 -m unittest tests.python.test_ui_static` and `ctest --test-dir build-gate -R '^test_ui_static$' --output-on-failure` | MET (CPU) |
| B4 | Mock API smoke (no GPU) | `build-gate/vegajet serve --mock --port 8080 &` then `curl -fsS :8080/health`, `/v1/models`, `/`, one streamed chat turn ending in `data: [DONE]`; pass: health `status: ok`, one model, UI html, DONE line | MET (CPU) |
| B4b | Packaging: TGZ/DEB/RPM + hsaco manifest + wizard wiring | `ctest --test-dir build-gate -R '^test_packaging_' --output-on-failure` then `cpack --config build-gate/CPackConfig.cmake -B gate-evidence/packages`; pass: three package formats built, the TGZ lists a `.hsaco` bundle, `test_packaging_hsaco_manifest` and `test_packaging_setup_wizard` green | MET (CPU) — install test on the three distros is B9 |
| B5 | UI acceptance, ten scripted manual steps | `TECH_UI_WINDOWS_DOCKING.md` §3.2 step 4 (LAN browser; focus, streaming, stop, API snippet, logs, advisor, plan slider, color scheme, offline, 400 px) | NEEDS OWNER (browser + screenshots) |
| B6 | GPU matrix + parity + preflight, TP 1,2,3 | `build-gate/vegajet doctor --json > gate-doctor.json` then `python3 tools/ci_regression.py --gpu-matrix 1,2,3 --preflight --vegajet build-gate/vegajet --model "$VJ_MODEL" --baseline-dir rig-results/baseline --report gate.json` — pass: 0 B spill, 0 UE/DE, 32/32 + 129/129 complete, throughput within `--max-drop 2` (default), preflight exits 0 | NEEDS RIG |
| B7 | Advisor accuracy ±10 % | VJ-214 report: predicted vs measured for ≥2 models, both within ±10 %; attach the JSON | NEEDS RIG |
| B8 | Windows client LAN run | CI artifacts from §2.5 + one LAN run (§2.6) with exe SHA-256 and Windows version | NEEDS RIG (Windows box) |
| B9 | Install and first token on three distros | `./vegajet setup && vegajet doctor && vegajet models` — pass: token in <10 min, no ROCm install, no manual driver step; the three distros named in the notes | NEEDS RIG (3 distros) |
| B10 | Evidence bundle + clean tree | `mkdir -p gate-evidence && cp ci-report.json gate.json gate-doctor.json gate-evidence/ && sha256sum gate-evidence/* > gate-evidence/SHA256SUMS && git status --porcelain` (empty) | NEEDS OWNER |

Known gaps from `STATUS.md`: VJ-215 and VJ-216 are **Partial** (advisor route answers 501; first
Windows CI run pending), VJ-209 is partial on the cold path. B6/B7/B8 fail closed while those are
partial; the gate is deferred rather than tagged.

Owner tag:

```bash
git status --porcelain            # must be empty
git tag -s v0.2.0 -m "VegaJet v0.2.0 Plug & Play"
git push origin v0.2.0
```

---

## 3. VJ-313 — Phase C gate → `v0.3.0`

The gate is a checklist artifact, not a tag: output `release/docs/PHASE_C_GATE.md` plus a JSON
scorecard under `results/`; the owner tags. Every item is **green or explicitly flagged** with a
follow-up issue id — nothing in between.

| # | Check | Exact command | State |
|---|---|---|---|
| C1 | Full commit gate (GPU compile + CPU build + both CTest runs + privacy + doctor + ECC) | `tools/vj_commit_gate.sh` | NEEDS RIG (the GPU build needs the TheRock 7.12 toolchain; CPU half is A1/B1) |
| C2 | Doctor report | `./build-cpu/vegajet doctor --report results/doctor.json` | NEEDS RIG |
| C3 | Privacy audit | `bash tools/privacy_audit.sh; echo rc=$?` → `rc=0` | MET (CPU) |
| C4 | CI regression on the GPU build | `python3 tools/ci_regression.py --gpu-matrix 1,2,3 --vegajet build-gpu/vegajet --model "$VEGAJET_MODEL_PATH" --out-dir results/regression --report results/regression.json` (the plan's `--build build-gpu --json results/regression.json` spelling does not exist in the tool; these are the real flags) | NEEDS RIG |
| C5 | Reference perf, no regression > 1 % vs `v0.2.0` | `tools/rig_queue.sh --rig --priority 0 --label phase-c-gate -- ./scripts/fast_bench.sh --tp 3` | NEEDS RIG |
| C6 | `0 UE / 0 DE` during the gate job | six RAS blocks in C1 and C5 logs | NEEDS RIG |
| C7 | CHANGELOG + `release/docs/CLI_REFERENCE.md` cover every new default and env var | review of the diff against `v0.2.0` | NEEDS OWNER |
| C8 | Packaging still installs the Phase C build | `cpack --config build-gpu/CPackConfig.cmake -B results/packages && ctest --test-dir build-gpu -R '^test_packaging_' --output-on-failure` | NEEDS RIG |

Item table (from `TECH_PHASE_C.md` §9; states from `STATUS.md`):

| Item | Code-complete evidence | Qualified evidence | State now | If unqualified |
|---|---|---|---|---|
| VJ-302 | C302-1..5 merged, `--spec=auto` | 3-workload table, 129/129 | CPU seam merged; frozen-oracle draft hook not applied → NEEDS OWNER | ship `auto` with prose guard only if the 3-workload test passes, else default `legacy` |
| VJ-303 | sidecar + SlimSpec kernel + schedule, default lossless | acceptance/tok-s table | **Plan** (owner hidden-state hook) → NOT MET | stays opt-in (`--draft-mode full` default) |
| VJ-304 | formats in planner/registry/pack, 0 spill in CI | KLD + `vj-eval` per plan, tok/s | CPU formats merged (Q3/Q2 encoder, AutoPack fallback); GPU kernels pending → NEEDS RIG | Q3 only for routed experts; Q2 stays capacity-mode opt-in |
| VJ-305 | plan builder + kernel merged, default off | +10 % on MoE or stays off | CPU plan + reference executor proven; HIP kernel pending → NEEDS RIG | documented experiment, no claim |
| VJ-306 | promoter + stage merged, default off | +10 % skew / −1 % uniform | CPU promoter proven; GPU refill pending → NEEDS RIG | default off, flag stays |
| VJ-308 | image builds, qemu boot green | 3-board boot matrix | static tests only; mkosi build + boot pending → NEEDS RIG | code-complete only, no "supported" claim |
| VJ-309 | Vulkan CI green on RADV + lavapipe | RADV on the rig | lavapipe slice merged; RADV e2e pending → NEEDS RIG | beta flag, `--backend kfd` default |
| VJ-310 | caps probe logic | Windows record ≥ 50 % | Vulkan slice shares VJ-309; no Windows record → NEEDS RIG | flag `hw:radeon-vii-windows` |
| VJ-311 | frame/executor/TCP merged | PP=2 ≤ 0.2 ms/tok added | CPU loopback merged; 2-rig run pending → NEEDS RIG | flag; PP stays experimental |

Pass: every row green or flagged with an issue id; privacy 0 hits; `0 UE / 0 DE`; no perf
regression > 1 % vs `v0.2.0`; CLI reference updated for every new default and env var.

Owner tag:

```bash
git tag -s v0.3.0 -m "VegaJet v0.3.0"
git push origin v0.3.0
```

---

## 4. VJ-404 — `v1.0-rc` gate (procedural)

Entry: VJ-400, VJ-402, VJ-403 and VJ-313 green; `main` CI green on every ref; `git ls-remote
--heads origin` shows only `main`; release branch cut the morning of the gate. Gate night is Day
21, whole rig, conductor session. Any red defers the date, not the scope.

| # | Gate | Exact command | Pass | State |
|---|---|---|---|---|
| RC1 | Build matrix | `cmake -S . -B build-rc -DVEGAJET_CPU_ONLY=ON` (CPU) and the GPU build (`tools/vj_commit_gate.sh` step 1) | both green, `-Werror` | CPU half MET; GPU build NEEDS RIG toolchain |
| RC2 | Unit + integration | `ctest --test-dir build-rc --output-on-failure` | 100 % pass | MET (CPU) |
| RC3 | Parity | reference set via `tools/rig_queue.sh --rig --label rc-parity -- python3 tools/ci_regression.py --gpu-matrix 1,2,3 ...` | 129/129 bit-exact | NEEDS RIG |
| RC4 | Perf | scorecard vs `v0.3.0` baseline (`tools/scorecard.py` output) | no regression > 1 % or owner-approved in writing | NEEDS RIG |
| RC5 | Zero spill | ELF audit + load-time assert (`scripts/isa_audit.py` report) | 0 B private segment on every kernel | NEEDS RIG |
| RC6 | ECC | six RAS blocks during the gate job | 0 UE / 0 DE delta | NEEDS RIG |
| RC7 | Privacy | `bash tools/privacy_audit.sh; echo rc=$?` | `rc=0`, no findings | MET (CPU) |
| RC8 | ABI | `ctest --test-dir build-rc -R '^test_kfd_abi_(gate|symbols)$' --output-on-failure` plus `tools/abi_check.sh build-rc/libvegajet-kfd.so.1` | exit 0, `nm` whitelist exact | MET (CPU) — the plan's `./scripts/abi_gate.sh` does not exist in this tree; the two CTest targets are the same check |
| RC9 | Capacity mode | `vj_capacity_bench` emulated plan | efficiency ≥ 0.90, prediction ±10 % **or** documented refusal | NEEDS RIG |
| RC10 | Disagg | `vj_disagg_bench` 200 requests | 0 failures, 0 rejects, TTFT gate | NEEDS RIG (2 nodes) |
| RC11 | Transport | 2-node AR matrix | §3.3 table, or "code-complete, unqualified" label | NEEDS RIG (2 hosts, RoCE NICs; `ops/rig_jobs/VJ-401.sh`) |
| RC12 | Docs | README numbers from the scorecard only; `CHANGELOG.md`; release notes | no unsourced number | NEEDS OWNER |
| RC13 | SDK | `sdk-v1` ABI dump committed, example builds | yes | NEEDS OWNER (`sdk-v1` tag, licensing decision VJ-103) |
| RC13b | Packages from the release build | `cpack --config build-rc/CPackConfig.cmake -B gate-evidence/packages` + the three-distro install from those files | each package installs and reaches a token | NEEDS RIG |

Release mechanics: cut `release/v1.0-rc` from `main`, freeze merges to it, run RC1–RC13b in order
(any failure stops the sequence — no partial gate), owner reviews the report, then tags and
publishes with the AGPL text and the "code-complete vs qualified" table. Rollback is `v0.3.0`;
the rc branch is deleted if the gate fails twice.

Owner tag:

```bash
git tag -s v1.0-rc -m "VegaJet v1.0-rc"
git push origin v1.0-rc
```

---

## 5. Hardware-only qualification rows (not gates)

These checks have no CPU half at all. They are listed here because a gate may not claim their
hardware while these are unqualified.

| Task | Hardware | Script | State |
|---|---|---|---|
| VJ-307 | MI100 / gfx908 (`hw:mi100`) | `ops/rig_jobs/VJ-307.sh` | needs MI100 card; MFMA prefill kernels not written → NOT MET |
| VJ-312 | MI25 / gfx900 (`hw:gfx900`) | `ops/rig_jobs/VJ-312.sh` | needs MI25 card; fallback kernels not written → NOT MET |

Both scripts refuse to run when the matching `gfx_target_version` is absent from
`/sys/class/kfd/kfd/topology/nodes/*/properties`, and both are SKIP rows in `MANUAL_RUN.sh`.
