<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Technical plan — Advisor + easy-run QoL (VJ-214, VJ-217, VJ-218, VJ-219, VJ-220)

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.

Status: **CPU half of VJ-214, the VJ-219 error catalogue and the CPU halves of
VJ-217 (packaging, plus the CI workflow and its install test) and VJ-218 (setup
wizard, user unit, `doctor --fix`, verified model download) are done.** The GPU
bench, the distro acceptance runs, the AppImage/OCI builds and the interactive
parts of the wizard below are planned, not claimable as done until their
acceptance evidence exists. Sections 4.3, 5.3 and 5.4 list the exact next commands.

## 1. What is already done (this branch)

- [x] `tools/vegajet_fit.py` — `vegajet fit` advisor: hw profile (schema 1) or
  `--cards mi50-32:3`, catalog JSON, ranked table and `--json`; imports the
  solver from `tools/vegajet_plan.py` (no copy); explains every non-fit.
- [x] Catalog integrity and authenticity: detached SHA-256 manifest
  (sha256sum line or JSON `files` map), `--sha256`, `--require-signature`, and
  a detached Ed25519 signature (`--sig`, or `<catalog>.sig` next to the file)
  against the pinned keyring `catalog/keys/pinned.json`. Stdlib only
  (Section 3.2).
- [x] Stable error codes `VJ-E0001..VJ-E0046` in `docs/errors.json` plus
  generated `docs/ERRORS.md`; messages collected from `core/` and `cli/`.
- [x] CPU tests `tests/python/test_vegajet_fit.py` (20 cases, fixtures in
  `tests/fixtures/fit/`), registered as `test_vegajet_fit` by
  `cmake/lanes/fit.cmake`; `tests/python/test_catalog_sign.py` (42 cases,
  RFC 8032 vectors + jobs) as `test_catalog_sign` by `cmake/lanes/vj214.cmake`.
- [x] Catalog publishing pipeline: `catalog/` (schema, families, pinned keys,
  `tools/discover.py`, `tools/scores.py`) and
  `.github/workflows/catalog.yml` — hourly discovery and daily scores, both
  opening a PR to the catalog repo and signing with a repository secret.
- [x] `vegajet fit` handles catalog entries that are not in the planner's
  built-in table by registering their dimensions from the catalog.

Not done yet: the C++ `vegajet fit` subcommand, the live catalog repo, the
real signed catalog (the pinned key is still a placeholder), the GPU package and
the AppImage/OCI builds, the C++ `vegajet setup` command, the wizard's interactive
consent prompts, `vegajet bench`, auto defaults, docs runs.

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
   developed against the mock sysfs/doctor backend without a GPU. *CPU skeleton
   landed in `w2/packaging`: host checks, card detection, advisor call, config
   file and the user unit; `--fix`, download and prompts are still open.*
4. **VJ-217 packaging** — install script and OCI image first (they exercise
   the same file layout and SHA-256 hsaco bundle), then AppImage, then
   deb/rpm. Everything is CPU-buildable; the GPU path is only exercised on
   the rig. *Lane, CPack config, hsaco manifest tool and the AppImage/OCI
   recipes landed in `w2/packaging`; the TGZ/DEB/RPM runs, the clean-container
   install test and the hsaco bundle CI job landed in `p/vj217-ci` (4.4). The
   GPU package from the J0 build is a MANUAL_RUN step (4.3).*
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

- Integrity: SHA-256 over the exact catalog bytes. The manifest is detached
  (`.sha256`), so a compromised mirror must also replace the manifest, which
  the client only accepts from the pinned trust root. `sha256sum -c` can
  verify the same file out of band.
- Authenticity (done): detached Ed25519 (RFC 8032) over the **canonical JSON
  bytes** (sorted keys, `","`/`":"` separators, UTF-8). Implemented in
  `tools/catalog_sign.py` with `hashlib.sha512` only — the repo still has no
  `cryptography` dependency, and the verifier is ~100 lines of group
  arithmetic, so the C++ client can port it or link libsodium without
  changing the runtime path.
  - Detached envelope `catalog.json.sig`
    (`vegajet-signature/1`): `key_id`, `alg`, `signed_at`,
    `catalog_sha256` of the canonical bytes, 128 hex chars of signature.
  - The client pins key ids in `catalog/keys/pinned.json`; `vegajet fit`
    verifies `<catalog>.sig` automatically, refuses any pinned-key failure
    with `VJ-E0041`, and `--require-signature` now accepts either a manifest
    or a signature (`VJ-E0039` when neither is supplied).
  - Key rotation: add the new id to the keyring in a client release, then sign
    with it. The shipped keyring is a **placeholder** until the release key
    is pinned; while it is, every signature is refused (fail closed).
  - Rotation/placeholder/mismatch/unknown-id cases and RFC 8032 section 7.1
    tests 1–3 are in `tests/python/test_catalog_sign.py`.
- Publishing pipeline (done, `.github/workflows/catalog.yml`):
  - hourly (`:23`) `catalog/tools/discover.py` queries the Hugging Face API
    for tracked orgs/families (`catalog/families.json`), records candidate
    entries with file sizes, pinned revisions and LFS SHA-256s, and opens or
    updates a candidates PR; candidates are never signed.
  - daily (`04:41 UTC`) `catalog/tools/scores.py` merges a vj-eval score feed,
    refusing any number without source + date and any `measured` cell without
    a community `vj_eval` entry, then re-signs `catalog.json` and opens a PR.
  - signing uses the `CATALOG_SIGNING_KEY` repository secret piped into
    `catalog_sign.py sign --key -` on stdin; no private key is written to the
    checkout (the job greps both trees for the secret and fails if it leaks).
  - one human + bot review still gates `status: recommended`; the signature
    protects the published values, not the review decision.
- Next step (owner): generate the real key offline, pin its public half, and
  create the catalog repo — then delete `"placeholder": true` from
  `catalog/keys/pinned.json` and set the two secrets
  (`CATALOG_REPO_TOKEN`, `CATALOG_SIGNING_KEY`) plus the `CATALOG_REPO` /
  `CATALOG_SCORE_FEED` variables.

### 3.3 Acceptance

- Signature/manifest verified in tests (done): RFC 8032 vectors, tamper,
  rotation, placeholder-key refusal, and the `vegajet fit` CLI refusing a
  bad catalog with `VJ-E0041`.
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
- Zero ROCm at runtime: packages depend on libc/libstdc++/libgomp only; the
  build host needs clang/lld for `.hsaco`. Do not add HIP to `Requires`.
  (`libdrm` is *not* a dependency: `readelf -d` on the built binary lists only
  libstdc++/libm/libgcc_s/libc, and the runtime reads sysfs, not a DRM node.)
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

### 4.1 Done in branch `w2/packaging` (CPU, verified here)

- [x] `cmake/lanes/packaging.cmake` — install rules and the CPack configuration,
  active only when the `vegajet` target exists and `-DVEGAJET_ENABLE_PACKAGING=ON`
  (default):
  - `install()` for `bin/vegajet`, `lib/systemd/user/vegajet.service`,
    `share/doc/vegajet` (`README.md`, `LICENSE`, `THIRD_PARTY_NOTICES.md`,
    `docs/ERRORS.md`, `release/docs/*`) and — GPU builds only —
    `share/vegajet/hsaco/*.hsaco` plus a `SHA256SUMS` written at install time
    over the staged files by `tools/hsaco_manifest.py` (DESTDIR-aware).
  - `CPACK_GENERATOR "TGZ;DEB;RPM"`, `CPACK_PACKAGING_INSTALL_PREFIX /usr`,
    version/contact/summary/license from `project()`, `DEB-DEFAULT`/`RPM-DEFAULT`
    file names, section `utils`, priority `optional`.
  - Runtime dependencies only: DEB `libc6 (>= 2.35), libstdc++6 (>= 12), libgomp1`;
    RPM `glibc >= 2.35, libstdc++, libgomp`. No HIP, no ROCm — asserted by a test.
  - `cpack --config build-lane/CPackConfig.cmake -G TGZ` in a lane without a
    built binary reaches the install step and stops at
    `file INSTALL cannot find build-lane/vegajet`; with a built binary all three
    generators run (4.4, `cpu-release` and the CI `packages` job).
- [x] `tools/hsaco_manifest.py` — writes and verifies the manifest the loader
  already parses (`<sha256> <bytes> <name>`, `core/hsaco_bundle.cpp`
  `parse_manifest`) and a `sha256sum -c` form (`--format sha256sum`);
  `--verify`, `--strict-extra`, `--json`, stdlib `hashlib` only. Fail-closed on
  missing/resized/modified files, unsafe paths, duplicate lines, bad hex.
- [x] `packaging/appimage/` — `build-appimage.sh` (linuxdeploy + appimagetool,
  `--appimage-extract-and-run` for FUSE-less hosts, hsaco manifest staged into
  the AppDir) with `vegajet.desktop` and `vegajet.svg`. Recipe only; not run here.
- [x] `packaging/oci/README.md` — build/verify/run commands (`--device=/dev/kfd
  --device=/dev/dri --group-add video --group-add render`) and the published
  `runtime` stage in the repo `Dockerfile`: binary + verified code objects +
  user unit, no ROCm, no toolchain. Image is unqualified until the rig run.
- [x] Tests (CPU, no target built): `test_packaging_hsaco_manifest` (13 cases),
  `test_packaging_cpack_config` (reads the generated `CPackConfig.cmake` and
  `cmake_install.cmake`; runs `cpack -G TGZ` and inspects the tarball only when
  a binary is present), `test_packaging_setup_wizard` (see 5.1). Registered in
  `cmake/lanes/packaging.cmake` with `Python3::Interpreter`.

### 4.2 Not done (needs a pack host / rig)

- The GPU package (`cpack` in the J0 build tree) is a MANUAL_RUN step, not yet
  executed; the AppImage build and `podman build --target runtime` are still
  unexecuted (no `linuxdeploy`, no GPU here). The CPU TGZ/DEB/RPM runs are done
  locally and in CI (4.4).
- `CPACK_DEBIAN_PACKAGE_SHLIBDEPS` stays OFF: the explicit dependency list is
  the contract, and CI now asserts the artifact matches it (4.4). Turning it on
  would need `dpkg-shlibdeps` on the pack host and would silently replace the
  reviewed list.
- `release/linux/install.sh` still writes its own `SHA256SUMS`; unify it on
  `tools/hsaco_manifest.py` when the bundle script is next touched.
- Distro acceptance is Debian 12 + Ubuntu 24.04 only (CPU, no GPU): Ubuntu 26.04
  and Fedora are not covered, and no installed tree has run on a card yet.

### 4.3 Exact next steps

```sh
# CPU packages the way CI builds them (the dependency floor needs gcc 12 / glibc 2.35):
docker run --rm -v "$PWD:/src:ro" -v "$PWD/dist:/dist" -v "$PWD/build-pkg:/work" -w /work \
  ubuntu:22.04 sh -c 'apt-get update && apt-get install -y cmake ninja-build g++ python3 rpm \
  && cp -a /src /work/src && cmake -S /work/src -B /work/b -G Ninja -DVEGAJET_CPU_ONLY=ON \
  -DCMAKE_BUILD_TYPE=Release && cmake --build /work/b --target vegajet -j"$(nproc)" \
  && cpack --config /work/b/CPackConfig.cmake -G TGZ -B /dist \
  && cpack --config /work/b/CPackConfig.cmake -G DEB -B /dist \
  && cpack --config /work/b/CPackConfig.cmake -G RPM -B /dist'
# GPU package (on the rig, after J0): MANUAL_RUN step VJ-217 does exactly this
python3 tools/hsaco_manifest.py --root build/gpu-gfx906/hsaco --verify
cpack --config build/gpu-gfx906/CPackConfig.cmake -G TGZ -B dist/gpu
# AppImage
packaging/appimage/build-appimage.sh --build-dir build/gpu-gfx906 --out dist
./dist/vegajet-*-x86_64.AppImage --appimage-extract-and-run --version
# OCI (runtime stage)
podman build --target runtime -t vegajet:0.2.0 -f Dockerfile .
podman run --rm --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  vegajet:0.2.0 vegajet doctor
```

Then record the GPU acceptance result (install + `vegajet doctor --os` on Ubuntu
24.04, Ubuntu 26.04, Fedora) and the rig GPU pass through
`tools/rig_queue.sh --cards 0 -- vegajet doctor`.

### 4.4 Done in branch `p/vj217-ci` (packaging CI + local CPU proof)

`packaging.yml` jobs, all `continue-on-error: true` until one green run is
recorded (flip to blocking then):

- `packages` — builds `vegajet` (CPU-only, Release) **inside `ubuntu:22.04`** and
  runs `cpack -G TGZ`, `-G DEB`, `-G RPM` (`rpmbuild` from the `rpm` package);
  asserts the DEB/RPM contents (`usr/bin/vegajet`, the user unit, `share/doc`),
  asserts the packaged unit's `ExecStart`, and checks the linked symbol floor
  (`GLIBC` <= 2.35, `GLIBCXX` <= 3.4.30) against the declared `Depends`.
  Uploads the three packages plus `SHA256SUMS`.
- `install-deb` — installs that DEB in clean `debian:12` and `ubuntu:24.04`
  containers (no ROCm repo, no GPU) and runs `vegajet --version`,
  `vegajet --help`, `vegajet doctor --dry-run --json`; `doctor` exits 1 there
  (no gfx906 card), which the step allows, and the JSON must be non-empty.
- `hsaco-bundle` — upstream LLVM 21 (the `hsaco-upstream-gfx906` preset and the
  `hsaco_upstream` target from `ci.yml`), then `tools/hsaco_manifest.py` write +
  `--verify --strict-extra` (loader form), a `sha256sum -c` form
  (`SHA256SUMS.sha256sum`), a `vegajet-hsaco-gfx906-<version>.tar.gz` holding
  `hsaco/*.hsaco` + both manifests, its own `.sha256`, and an end-to-end check
  that re-extracts the tarball and re-verifies the manifest.

Two packaging bugs this surfaced, both fixed in `cmake/lanes/packaging.cmake`,
plus one in the workflow itself:

1. **The packaged unit started the wrong binary.** `packaging/systemd/vegajet.service`
   is written for an unprivileged install (`ExecStart=%h/.local/bin/vegajet`); the
   package installs `/usr/bin/vegajet`, so `systemctl --user enable vegajet` from a
   package pointed at a path it never creates. The build now rewrites that one
   token into `build/packaging/vegajet.service` and installs that copy;
   `test_packaging_cpack_config` asserts it.
2. **The declared dependency floor was untrue for a host build.** A binary built
   on Ubuntu 24.04 needs `GLIBC_2.38` and `GLIBCXX_3.4.32`: the DEB installs on
   Debian 12 (libc 2.36) and then dies with "GLIBC_2.38 not found" even though
   `Depends` says `libc6 (>= 2.35)`. The package is therefore built in
   `ubuntu:22.04` (gcc 12) and CI asserts the floor. `libgomp1` stays: the GPU
   build links it via the OpenMP pragmas in `models/ornith/ornith_gpu.cpp`
   (the CPU-only binary drops it through `--as-needed`). `libdrm` is *not* linked
   — the plan's table mentions it but the runtime only reads sysfs — so it stays
   out of `Depends`.
3. **`CPACK_DEBIAN_FILE_NAME DEB-DEFAULT` writes `vegajet_<version>_<arch>.deb`**
   (underscores), not `vegajet-*.deb` like the TGZ and RPM. Running the workflow's
   steps by hand caught `ls dist/vegajet-*.deb` finding nothing; every DEB pattern
   is now `dist/vegajet_*.deb`.

Local proof on this branch (no GPU, host `x86_64`, `cmake 3.28`):

- `cmake --preset cpu-release && cmake --build --preset cpu-release --target vegajet -j2`
  → `build/cpu-release/vegajet`, `--version` prints `vegajet 0.1.2`,
  `--help` exits 0.
- `cpack --config build/cpu-release/CPackConfig.cmake -G TGZ -B build/cpu-release/dist`
  → `vegajet-0.1.2-x86_64.tar.gz` with `usr/bin/vegajet`,
  `usr/lib/systemd/user/vegajet.service`, `usr/share/doc/vegajet/*`.
- Host-built DEB: installs in `debian:12` but **fails to start** (`GLIBC_2.38`),
  which is the finding above.
- `ubuntu:22.04` build (`cpack -G TGZ -G DEB -G RPM`) → `GLIBC_2.34` /
  `GLIBCXX_3.4.30`, `Depends: libc6 (>= 2.35), libstdc++6 (>= 12), libgomp1`;
  installed in `debian:12` and `ubuntu:24.04`: `vegajet --version` = `vegajet 0.1.2`,
  `--help` lists the subcommands, `doctor --dry-run --json` returns
  `{"summary": {"pass": 1, "warn": 6, "fail": 3}}` with an empty `gpus` list and
  exit code 1 (no card) in both images; the unit and `/usr/share/doc/vegajet`
  are installed. RPM shows `glibc >= 2.35, libgomp, libstdc++`.
- `ctest --test-dir build/cpu-release -R '^test_packaging'` → 3/3 passed;
  `test_packaging_cpack.py` run standalone → 6 tests OK (the TGZ test executed
  for real because the binary exists).
- The bundle half of `hsaco-bundle` was exercised end to end on synthetic
  `.hsaco` files (no LLVM 21 here): write → verify → `sha256sum -c` → tar →
  `.sha256` → extract → verify, all pass. The real code objects come from the
  workflow job.
- Every shell `run:` block of `packages`, `install-deb` (both images) and
  `hsaco-bundle` was executed verbatim in a simulated workspace (a source copy
  with `dist/`, `build-pkg/` and a fake `build/hsaco-upstream-gfx906/hsaco/gfx906`).
  That is how findings 2 and 3 were found; the only steps not run here are the
  GitHub actions themselves and the LLVM 21 compile.

Exact next step: push `p/vj217-ci`, watch the first `packaging` run, and flip the
three `continue-on-error` lines to `false` once it is green; then run the
MANUAL_RUN `VJ-217` step on the rig for the GPU package (code objects + manifest).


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

### 5.1 Done in branch `w2/packaging` (CPU, verified here)

- [x] `packaging/systemd/vegajet.service` — systemd **user** unit:
  `ExecStart=%h/.local/bin/vegajet serve --config %h/.config/vegajet/vegajet.toml`,
  `EnvironmentFile=-%h/.config/vegajet/vegajet.env` (holds `VEGAJET_API_KEY`),
  `Restart=on-failure`, `RestartSec=2`, `LimitMEMLOCK=infinity`,
  `NoNewPrivileges=yes`, `ProtectSystem=strict`, `ProtectHome=read-only`,
  `CacheDirectory=vegajet`, `PrivateTmp=yes`. No `PrivateDevices=` (the runtime
  needs `/dev/kfd`), no `0.0.0.0` in any active directive: the bind default stays
  `127.0.0.1` in the config file.
- [x] `tools/vegajet_setup.py` — the wizard's CPU paths, ordered and idempotent:
  host checks from `vegajet doctor --json` (`host.kernel`, `host.amdgpu_kfd`,
  `kfd.access`, `dri.render_access`, `kernel.cmdline.unsafe_vm`, each with the
  `VJ-E` code and the exact fix command) → cards (`--cards`, else
  `hw_profile.json` schema 1, else the doctor JSON device ids) → model
  (`tools/vegajet_fit.py`, `--model-id` must fit) → config file in the
  `core/config.cpp` flat subset (`host`, `port`, `log_level`; **no** `api_key`)
  → optional unit install (`--install-unit`, `--binary` rewrites `ExecStart`).
  Dry run by default; `--yes` is the non-interactive apply path; refuses to
  overwrite an existing config without `--force`; `--json` for machine output.
  Exit 0 plan/apply, 2 input/write failure (`E_USAGE`/`E_INPUT`/`E_EXISTS`/…),
  3 when a host check fails (the config is still written).
- [x] `tests/python/test_vegajet_setup.py` — 18 cases in `tempfile` sandboxes
  (`HOME`/`XDG_CONFIG_HOME` redirected): dry run writes nothing, `--yes` writes
  a loader-valid config without a key, no clobber without `--force`, unit
  install and `--binary` rewrite, doctor/hw-profile/`--cards` precedence,
  unknown device id (`VJ-E0036`), no card source (`VJ-E0003`), failing check
  (`VJ-E0001` + `usermod -aG render,video`) exit 3, unknown `--model-id`
  (`VJ-E0040`), and the committed unit's directives.

### 5.2 Done in branch `p/vj218` (CPU, verified here)

- [x] `core/doctor_fix.{hpp,cpp}` + `vegajet doctor --fix [--yes] [--root DIR]`:
  the allow-list is a mapping from failed rules to exact fixes — `kfd.device_node`
  → `sudo modprobe amdgpu` (`VJ-E0002`); `kfd.access` → `sudo usermod -aG
  <owning-group> "$USER"` + re-login (`VJ-E0001`) when the node grants group
  read+write, else the exact `/etc/udev/rules.d/70-vegajet-kfd.rules` content
  and the `udevadm` reload; missing user config / cache directory / systemd
  user unit → `VJ-E0046`. Dry run by default. `--yes` applies only user-level
  files (atomic write, never overwriting an existing config/unit; cache dir
  0700) and still prints root-level fixes as `run as root: ...`; nothing runs
  `sudo`, `modprobe`, `udevadm` or `systemctl`. Kernel command-line checks
  (`VJ-E0033`) are listed as manual-only and never edited, as are VBIOS, power
  caps, `pp_table` and module parameters. `--root DIR` runs it against a fixture
  tree; `--json` emits `vegajet-doctor-fix/1`. Exit 0 when nothing is left,
  1 while a fix is pending or a write failed.
- [x] `tests/test_doctor_fix.cpp` — fixture roots and an injected access
  identity: missing node (modprobe), non-member on a group-rw node (usermod),
  group bits absent (udev rule), unsafe cmdline manual-only, and `--yes`
  applying config + cache + unit under the fixture root while the root fix
  stays pending; a second plan is empty (idempotent).
- [x] `tools/vegajet_models.py` — `list`, `pull <catalog-key>`, `verify <file>`.
  The catalog must carry a detached Ed25519 signature: unsigned is refused
  (`VJ-E0039`), tampered is refused (`VJ-E0041`/`VJ-E0038`). URLs must be HTTPS
  (plain HTTP only on loopback), free disk space is checked before the first
  byte (`VJ-E0042`), downloads resume with an HTTP `Range` request into
  `<file>.part`, the catalog SHA-256 and byte size are verified (`VJ-E0043`
  deletes the partial file so a bad transfer is never resumed), then the file
  is renamed atomically. `VJ-E0044` covers network/HTTP failure, `VJ-E0045` a
  key that is not in the catalog. Exit 0/1/2/3 (ok, IO, usage, refused).
- [x] `tests/python/test_vegajet_models.py` — 12 cases against a local HTTP
  server with real Range support: unsigned and tampered catalogs, dry-run,
  full download + atomic rename, a pre-seeded `.part` resuming at byte 5,
  SHA mismatch deleting the part, `verify`, non-loopback HTTP refusal, the
  disk-space guard and JSON output. No real model or network is used.
- [x] `tools/vegajet_setup.py` wiring — `--doctor-fix/--no-doctor-fix`
  (default on when a `vegajet` binary is found; `--vegajet-bin` overrides) runs
  `vegajet doctor --fix --json` and includes the plan; `--pull-model` plans the
  selected catalog artifact (with `--pull-quant`, `--models-dir`, `--keys`,
  `--pull-sig`) and downloads it only with `--yes`. Four new sandboxed tests
  use a fake binary and a local server.
- [x] Docs: `QUICKSTART.md` (doctor --fix and the models commands),
  `TROUBLESHOOTING.md` (`VJ-E0042`…`VJ-E0046`), `CLI_REFERENCE.md` (`--fix`,
  `--yes`, `--root`, `XDG_CONFIG_HOME`), `docs/errors.json` (five new codes).

### 5.3 Not done (needs C++ setup work, a network path or the rig)

- No consent prompt / udev **installer** inside the wizard: `doctor --fix` prints
  the exact rule, the wizard has no tty step that asks before a root install.
- No calibration call inside the wizard (it reads the existing `hw_profile.json`
  instead of running `vegajet doctor --calibrate`).
- No `vegajet models rm`; `list|pull|verify` shipped, removal stays manual.
- No interactive (tty) prompts: the plan is computed first, so prompts are a
  presentation layer over the same structure.
- `vegajet setup` is not yet a C++ subcommand: the Python tool is the reference
  implementation and the flag names above are the contract to port.
- No `systemctl --user` acceptance run (needs a real user session).

### 5.4 Exact next steps

```sh
# the wizard's CPU path, as verified in this branch
python3 tools/vegajet_setup.py --doctor-json doctor.json --vegajet-bin ./build-lane/vegajet --json
python3 tools/vegajet_setup.py --doctor-json doctor.json --yes --install-unit
# a signed-catalog download, verified against the catalog SHA-256
python3 tools/vegajet_models.py list --catalog catalog.json --keys catalog/keys/pinned.json
python3 tools/vegajet_models.py pull <catalog-key> --catalog catalog.json --keys catalog/keys/pinned.json
# acceptance on the 1-card rig lane
tools/rig_queue.sh --cards 0 -- vegajet doctor --json > doctor.json
tools/rig_queue.sh --cards 0 -- /usr/bin/time -f '%e s' vegajet serve --config "$HOME/.config/vegajet/vegajet.toml"
```

Then: add the wizard's consent prompt for the udev rule, call
`vegajet doctor --calibrate` from the wizard, implement `vegajet models rm`, and
time fresh-box→first-token on the rig (VJ-220 records it).

## 6. VJ-219 — bench, error catalogue, auto defaults

- [x] Error catalogue: `docs/errors.json` (machine) + `docs/ERRORS.md`
  (human), 41 stable codes, each with cause and one-line fix. Two bench
  codes were added in `p/vj219`: VJ-E0047 (report/compare I/O) and VJ-E0048
  (model file cannot be opened). They were written as VJ-E0042/E0043 on the
  branch and renumbered on the rebase because VJ-218 merged VJ-E0042..E0046
  first; merged codes keep their numbers.
- [x] `vegajet bench`: JSON scorecard (reuse `tools/bench_compare.py`
  schema) and `--report FILE` (same `vegajet.bench.v1` JSON + human summary).
  `--compare GOLDEN CANDIDATE` runs the CPU comparison only (throughput
  drop, KLD, TMem, spill, parity, first divergence, RAS) with no model or
  device, mirroring `tools/bench_compare.py`. A PNG card is still open.
- [x] Wire the catalogue into C++: `core/error_catalog.{hpp,cpp}` +
  `core/error_catalog_data.inc`, generated from `docs/errors.json` by
  `tools/gen_error_catalog.py` (`--check` is a ctest). The touched bench /
  serve / main paths print `err::line("VJ-Exxxx", ...)` with the one-line fix;
  `tests/python/test_error_catalog.py` proves every code the CLI prints exists
  in `docs/errors.json` and the generated fix text matches.
- [x] Auto defaults (`core/auto_defaults.{hpp,cpp}`), one function for both
  serve and bench modes:
  - TP degree = number of same-ISA cards, reduced until the planner fits.
  - KV quant by free VRAM after weights (q8_0 default, q4_0 when < 10% headroom).
  - Context cap = largest power-of-two tier that fits KV + workspace.
  - Batch/prefill chunk by context tier; speculation on with measured
    acceptance >= 60%, off otherwise.
  - Precedence flag > `VEGAJET_TP/CTX/BATCH/KV/SPEC` > auto; `vegajet plan`
    (`bench --dry-run`) and `vegajet serve --dry-run` print one "value -- why"
    line per field (serve mode keeps its 8192-token base and one slot).
  - CPU tests use estimated inventories (`mi50-32:3`, `mi50-16:1`) and a
    synthetic 30B budget; reproducing the reference plan on 1/3/8-card rigs
    is still a GPU check.
- Acceptance: every KFD/ioctl/mmap failure maps to a code + fix (catalogue);
  bench JSON round-trips; defaults reproduce the reference plan on 1/3/8-card
  rigs (**not yet measured**).

Next exact step: run `ops/rig_jobs/MANUAL_RUN.sh` (VJ-220 now uses
`bench --report`), then compare the auto-chosen TP/ctx/KV lines in the
`--dry-run` output with `tools/vegajet_fit.py` on the same 1/3/8-card
inventories.

## 7. VJ-220 — Quickstart and Troubleshooting on three distros

- Quickstart: hardware/kernel prerequisites → build from source (presets) → `vegajet doctor` →
  `vegajet doctor --report` → the fit advisor → `vegajet plan` → `vegajet serve` (localhost default,
  API key) → embedded web UI → Python client → router recipes link.
- Troubleshooting: one entry per `VJ-E` code in `docs/errors.json` (message, cause, check
  command, fix), grouped by area, plus the non-`VJ-E` 401 / bind-refusal answers.
- Test matrix in containers (CPU side, no GPU required): Ubuntu 24.04, Fedora 41, Debian 12
  (`tools/docs_distro_test.sh`; podman or docker, auto-detected). The script extracts the
  `<!-- run: cpu -->` blocks from the quickstart in document order and runs them in one container per
  distro: package install, `cmake --preset cpu-release`, `--target vegajet`, `vegajet --version`,
  `vegajet doctor` (expect 1 without cards), `vegajet doctor --report`, the fit advisor, `vegajet plan`
  against a miniature fixture, `vegajet serve --mock` with the API key, the `/` web UI and the Python
  client. GPU blocks are skipped, not faked.
- GPU path is recorded once on the rig (1-card lane), with the time-to-first-token number and the exact
  `doctor` output pasted into the doc.

### 7.1 Done in branch `p/vj220` (CPU, no GPU needed)

- `docs/QUICKSTART.md` — 14 tagged blocks (8 `cpu`, 6 `gpu`); the `cpu` ones are executed by the matrix.
- `docs/TROUBLESHOOTING.md` — one entry per code in `docs/errors.json` (41 at this commit), checked in both
  directions by `tests/python/test_docs_commands.py`. Code `VJ-E0041` (catalog Ed25519 signature
  verification) arrived with the signed-catalog lane while this branch was open; its entry was added
  when the branch was rebased onto `sprint/v0.2-base`.
- `tools/docs_distro_test.sh` — podman/docker detection, `--distro/--runtime/--jobs/--dry-run/--keep`,
  `SKIP` + instructions with exit 0 when neither runtime exists.
- `tests/python/test_docs_commands.py` + `cmake/lanes/vj220.cmake` — 13 tests: block tags, every
  `vegajet` subcommand/flag/environment variable against `release/docs/CLI_REFERENCE.md`, every code
  against `docs/errors.json` (both directions), entry completeness, titles.
- Two commands the plan names are **not** in this build and are documented as planned, not runnable:
  the C++ `vegajet fit` subcommand (ships as `tools/vegajet_fit.py`) and `vegajet doctor --fix`.
  The test keeps them in `PLANNED_SUBCOMMANDS` / `PLANNED_FLAGS` and fails when either lands in the
  CLI reference, so the docs get updated in the same PR.
- Deviation from the plan text above: the matrix is Ubuntu 24.04 / Fedora 41 / Debian 12 (not
  Ubuntu 26.04 / Fedora 42) and builds from source with the presets instead of running `install.sh`,
  because no installer is packaged for the CPU build.
- Portability fix the matrix found (five lines outside the lane's file list): `core/spec_engine.hpp`,
  `core/spec_policy.hpp`, `core/suffix_trie.hpp`, `core/spec_cascade.hpp` and `models/ornith/ornith_golden.hpp`
  used `size_t` without including `<cstddef>`. GCC 13 + libstdc++ 13 pull it in transitively, so Ubuntu 24.04
  and Fedora 41 built; Debian 12's GCC 12 did not. Nothing else in the `vegajet` CPU build failed there; the
  existing `test_spec_*` and `test_ornith_golden` tests still pass.
- Exact next step: record the GPU half on the rig — 1-card lane, `vegajet doctor` pasted verbatim plus
  time-to-first-token for `vegajet bench` (the only GPU path this release can execute, `serve
  <model-file>` still exits 3), then add the recorded numbers to §6 of the quickstart. The job list is
  `ops/rig_jobs/VJ-220.sh` (doctor output, `bench --tp 2 --ctx 8192` scorecard, and a one-token `run`
  under `time -p` for the time-to-first-token datapoint).

## 8. CPU vs rig test plan

| Check | CPU / CI | Rig (nightly or 1-card lane) |
|---|---|---|
| `vegajet fit` ranking + JSON contract | yes (this lane) | ±10% tok/s spot check |
| Catalog manifest / tamper rejection | yes | — |
| Error catalogue sync + codes | yes | — |
| Quickstart `cpu` blocks on 3 distros (container) | yes (`tools/docs_distro_test.sh`) | GPU blocks recorded once on the 1-card lane |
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
- Ed25519 and SHA-256 are both wired; SHA-256 alone detects corruption, not a
  compromised mirror that can rewrite the manifest, so the pinned Ed25519 key
  is the trust root. It is a placeholder until the owner generates the real
  key offline — the client refuses every signature while it is (fail closed).
- `hw_profile.json` has no host RAM/bandwidth fields; `vegajet fit` needs
  `--ram-gb/--ram-bw` until calibration records them (small schema-1
  extension, contract PR).
- Catalog scores are public-benchmark placeholders until `vj-eval` community
  results exist; never present them without `est`/`meas` and source/date.
- `doctor --fix` must stay inside the allow-list; any new fix needs a test and
  an explicit "never touches" note in the docs.
