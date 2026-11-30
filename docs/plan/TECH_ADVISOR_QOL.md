<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Technical plan — Advisor + easy-run QoL (VJ-214, VJ-217, VJ-218, VJ-219, VJ-220)

Status: **CPU half of VJ-214 and the VJ-219 error catalogue are done** (this lane).
The packaging, wizard, GPU bench and distro-doc items below are planned, not
claimable as done until their acceptance evidence exists.

## 1. What is already done (this branch)

- [x] `tools/vegajet_fit.py` — `vegajet fit` advisor: hw profile (schema 1) or
  `--cards mi50-32:3`, catalog JSON, ranked table and `--json`; imports the
  solver from `tools/vegajet_plan.py` (no copy); explains every non-fit.
- [x] Catalog integrity: detached SHA-256 manifest (sha256sum line or JSON
  `files` map), `--sha256`, `--require-signature`, stdlib `hashlib` only.
  Ed25519 is explicitly deferred (Section 3.2).
- [x] Stable error codes `VJ-E0001..VJ-E0040` in `docs/errors.json` plus
  generated `docs/ERRORS.md`; messages collected from `core/` and `cli/`.
- [x] CPU tests `tests/python/test_vegajet_fit.py` (20 cases, fixtures in
  `tests/fixtures/fit/`), registered as `test_vegajet_fit` by
  `cmake/lanes/fit.cmake`.
- [x] `vegajet fit` handles catalog entries that are not in the planner's
  built-in table by registering their dimensions from the catalog.

Not done yet: the C++ `vegajet fit` subcommand, catalog repo/CI, Ed25519,
packaging, wizard, `doctor --fix`, `vegajet bench`, auto defaults, docs runs.

## 2. Fastest integration order

The dependencies in `backlog/ISSUES_v3_SPRINT.csv` are VJ-218 ← VJ-217, VJ-214;
VJ-220 ← VJ-218. Do not serialize the CPU work behind packaging:

1. **VJ-214 advisor (CPU)** — done. Wire `cli/main.cpp` `fit` to the same
   inputs/output contract before touching packaging; the Python tool is the
   reference oracle for the C++ port.
2. **VJ-219 error catalogue (CPU)** — done for the catalogue. Next: a small
   generator (`tools/errors_gen.py`) that scans the `*err =` / `fail()` sites
   and refuses a message without a code, then the `vegajet bench` scorecard.
3. **VJ-218 wizard CPU paths** — `setup` checks, `models` download/verify,
   `service` unit, `doctor --fix` allow-list. This unblocks VJ-220 and can be
   developed against the mock sysfs/doctor backend without a GPU.
4. **VJ-217 packaging** — install script and OCI image first (they exercise
   the same file layout and SHA-256 hsaco bundle), then AppImage, then
   deb/rpm. Everything is CPU-buildable; the GPU path is only exercised on
   the rig.
5. **VJ-219 bench + auto defaults (rig)** — the only part that needs the rig;
   land the JSON schema and scorecard renderer on CPU, then fill the measured
   numbers on the 1-card lane.
6. **VJ-220 docs** — container matrix for the install path; Quickstart's GPU
   section is recorded once on the rig and linked, not re-run per distro.

Parallel split that keeps the critical path short: OpenCode owns 217/219
packaging+bench, Gemini A owns 214/218 Python paths, one rig lane runs the
GPU acceptance. No item waits on the IR/AutoCut chain.

## 3. VJ-214 — advisor and signed catalog

### 3.1 CLI and data flow

```
hw_profile.json (schema 1) ─┐
--cards mi50-32:3           ├─► cards[] ─► tools/vegajet_plan.plan() frontier
catalog.json + .sha256 ─────┘        │
                                     ├─► best quality that clears --speed-floor
                                     └─► rank by catalog goal score × retention
```

- Card mapping is by `(CU count, VRAM GiB)`: 60/32 → mi50-32, 60/16 → mi50-16,
  64/32 → mi60, 64/16 → mi25, 120/32 → mi100. An unknown pair is `VJ-E0036`.
- Ranking is goal-specific (`coding`, `chat`, `reasoning`, `overall`,
  `long-context`); long-context defaults to a 128k context. Every quality
  figure is labelled `est` or `meas` (community `vj-eval`).
- Non-fits report the smallest quant that meets the quality floor and the
  VRAM + offload budget it missed; dense models explicitly say they cannot
  offload or prune.
- C++ port contract: same JSON schema `vegajet-fit/1`, same ranking rule. CI
  diffs the C++ output against the Python tool on the three fixture rigs.

### 3.2 Catalog trust

- Shipped now: SHA-256 over the exact catalog bytes. The manifest is detached
  (`.sha256`), so a compromised mirror must also replace the manifest, which
  the client only accepts from the pinned trust root. `sha256sum -c` can
  verify the same file out of band.
- Next step (not implemented): detached Ed25519 over the catalog bytes, with
  the public key compiled into the binary or pinned in the package. The repo
  has no `cryptography` dependency, so the options are, in order:
  1. vendor a ~200-line pure-Python Ed25519 verifier (RFC 8032, `hashlib`);
  2. link libsodium in the C++ client only (runtime path unchanged);
  3. accept a `cryptography` build-time dependency for the catalog CI only.
  Decide when the catalog repo exists; do not block VJ-214 on it.
- Catalog repo CI: hourly Hugging Face discovery for the curated org list,
  daily score refresh, one human + bot review before `recommended`, publish
  JSON + `.sha256` (and later `.sig`).

### 3.3 Acceptance

- Signature/manifest verified in tests (done).
- Predictions within ±10% on the reference rig: compare `--json` tok/s with a
  measured `vegajet bench` run for two models; attach both JSON files to the
  PR. Until then the solver's roofline is labelled a placeholder.

## 4. VJ-217 — installer, AppImage, deb/rpm, OCI

Tooling, smallest-first:

| Artifact | Tooling | Notes |
|---|---|---|
| `install.sh` | POSIX `sh`, `shellcheck` | Copies binary + hsaco bundle, writes udev rule only with consent, never edits kernel cmdline. |
| AppImage | `linuxdeploy` + `appimagetool` | `--appimage-extract-and-run` documented for FUSE-less hosts. |
| `.deb` / `.rpm` | CPack (`CPackDeb`, `CPackRPM`) or `nfpm` | CPack is already available from CMake; no new build dependency. |
| OCI image | `podman build` (docker-compatible) | `--device=/dev/kfd --device=/dev/dri --group-add video --group-add render`. |

- The `.hsaco` bundle is installed with a `SHA256SUMS` manifest; `install.sh`
  and the loader run `sha256sum -c` before the first launch. The same digest
  set goes into the package `%files`/`debian` metadata and the OCI layer.
- Zero ROCm at runtime: packages depend on libc/libstdc++/libdrm only; the
  build host needs clang/lld for `.hsaco`. Do not add HIP to `Requires`.
- Exact commands:

```sh
cmake -S . -B build -G Ninja -DVEGAJET_CPU_ONLY=OFF && cmake --build build
cpack --config build/CPackConfig.cmake -G DEB
cpack --config build/CPackConfig.cmake -G RPM
linuxdeploy --appimage-extract-and-run --executable build/vegajet --output appimage
podman build -t vegajet:0.2.0 -f packaging/Containerfile .
podman run --rm --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render vegajet:0.2.0 vegajet doctor
```

- Acceptance: installs and `vegajet doctor --os` passes on fresh Ubuntu 24.04,
  Ubuntu 26.04 and Fedora containers; the rig run adds the GPU path.

## 5. VJ-218 — setup wizard, doctor --fix, models, service

- `vegajet setup` state machine: kernel release → amdgpu/KFD → groups → udev
  rule (asks consent) → calibration (`hw_profile.json`) → advisor (`fit`) →
  model download (resume + SHA-256) → `serve`. Each step is idempotent and
  prints the `VJ-E` code on failure.
- `doctor --fix` allow-list: add the user to `render,video` (prints the exact
  command, applies only with `--yes`), install the udev rule, fix file modes
  on the binary/hsaco bundle. Forbidden: VBIOS, power caps, `pp_table`,
  `amdgpu` module parameters, kernel command line, reboots.
- Model download: HTTPS with `Range` resume, streamed SHA-256, write to
  `.part`, verify, atomic rename. The CLI may link libcurl; the runtime path
  must not. `vegajet models list|pull|rm` reads the same catalog.
- systemd user unit `vegajet.service`: `ExecStart=vegajet serve`,
  `Restart=on-failure`, `LimitMEMLOCK=infinity`, `NoNewPrivileges=yes`,
  `ProtectSystem=strict`, `ProtectHome=read-only` with an explicit writable
  cache path; `loginctl enable-linger` documented for boot-time start.
- Acceptance: fresh box to first token < 10 min, timed in CI on the rig's
  1-card lane.

## 6. VJ-219 — bench, error catalogue, auto defaults

- [x] Error catalogue: `docs/errors.json` (machine) + `docs/ERRORS.md`
  (human), 40 stable codes, each with cause and one-line fix.
- [ ] `vegajet bench`: JSON scorecard (reuse `tools/bench_compare.py`
  schema), shareable markdown/PNG card (render text in C++, PNG optional).
- [ ] Wire the catalogue into C++: a `vj::err::Code` enum next to each
  user-facing `*err =` site; the generator checks every message has a code.
- [ ] Auto defaults:
  - TP degree = number of same-ISA cards.
  - KV quant by free VRAM after weights (q8_0 default, q4 when < 10% headroom).
  - Context cap = largest power-of-two that fits KV + workspace.
  - Speculation on when measured acceptance ≥ 0.6, off otherwise.
- Acceptance: every KFD/ioctl/mmap failure maps to a code + fix; bench JSON
  round-trips; defaults reproduce the reference plan on 1/3/8-card rigs.

## 7. VJ-220 — Quickstart and Troubleshooting on three distros

- Quickstart: install → `vegajet setup` → `vegajet fit` → `vegajet serve` →
  first request. Troubleshooting is indexed by `VJ-E` code and by `doctor`
  check name.
- Test matrix in containers (CPU/install path), no GPU required:
  Ubuntu 24.04, Ubuntu 26.04, Fedora 42 (`podman run --rm -v $PWD:/src`).
  The script runs `install.sh`, `vegajet --version`, `vegajet doctor --os`,
  `vegajet fit --cards mi50-32:3 --catalog <fixture>` and asserts exit 0.
- GPU path is recorded once on the rig (1-card lane), with the time-to-first-
  token number and the exact `doctor` output pasted into the doc.
- Acceptance: scripted test passes on all three distros; the rig lane records
  download-to-first-token.

## 8. CPU vs rig test plan

| Check | CPU / CI | Rig (nightly or 1-card lane) |
|---|---|---|
| `vegajet fit` ranking + JSON contract | yes (this lane) | ±10% tok/s spot check |
| Catalog manifest / tamper rejection | yes | — |
| Error catalogue sync + codes | yes | — |
| Installer on 3 distros (container) | yes | package install smoke |
| `doctor --os` / mock sysfs | yes | real `doctor`, `doctor --fix` |
| `setup` wizard CPU steps | yes | calibration + model download |
| `vegajet bench`, auto defaults | JSON schema only | measured scorecard |
| First-token time | — | required acceptance |

Never open `/dev/kfd` directly: every rig job goes through
`tools/rig_queue.sh --cards 0 -- <cmd>` and attaches the queue JSON.

## 9. Iteration loop

1. Claim from `tools/board.py` (90-min lease); keep each unit ≤ 1 day and
   ≤ 600 changed lines.
2. CPU loop per PR: `python3 -m unittest discover -s tests/python -p
   'test_vegajet_fit*.py'`, `cmake -S . -B build-lane -G Ninja`, `ctest -R
   test_vegajet_fit`, `tools/privacy_audit.sh`. All four must be green.
3. Packaging loop: container matrix on every packaging PR; no rig time.
4. Rig loop: queue a 1-card smoke (doctor + fit spot check + bench), gate the
   night, bisect and auto-revert a regression before 08:00.
5. Every failure that reaches a user gets an existing `VJ-E` code or a new one
   in the same PR; the test refuses duplicate or skipped codes.

## 10. Open issues / risks

- Python `vegajet fit` vs the C++ subcommand: keep one JSON contract and a
  golden diff; do not fork the ranking rule.
- Ed25519 is deferred; SHA-256 alone detects corruption, not a compromised
  mirror that can rewrite the manifest. Pin the trust root before the catalog
  goes live.
- `hw_profile.json` has no host RAM/bandwidth fields; `vegajet fit` needs
  `--ram-gb/--ram-bw` until calibration records them (small schema-1
  extension, contract PR).
- Catalog scores are public-benchmark placeholders until `vj-eval` community
  results exist; never present them without `est`/`meas` and source/date.
- `doctor --fix` must stay inside the allow-list; any new fix needs a test and
  an explicit "never touches" note in the docs.
