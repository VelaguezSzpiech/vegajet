# Pluggable Domain Audit Checklists

`scripts/run_audit_panel.py` auto-detects applicable domain checklists from repository markers (or accepts `--domain <name>`) and appends the relevant checklist(s) to every worker's prompt.

---

## `web-frontend`
*Auto-detected from:* `package.json` with React/Vue/Svelte/Next/Nuxt/Vite/Angular, `*.tsx`/`*.jsx`/`*.vue`/`*.svelte`.
- **XSS & Injection:** Unsanitized `dangerouslySetInnerHTML`/`v-html`/`innerHTML`, unsafe URL schemes (`javascript:`), DOM-based XSS.
- **Auth & Token Handling:** Sensitive tokens stored in `localStorage` without mitigation, missing CSRF/SameSite protections, leaked client secrets in `NEXT_PUBLIC_*`/`VITE_*` bundles.
- **State & Hydration Races:** Stale closures, missing `AbortController` cleanup in `useEffect`/async fetches, out-of-order response overwrites, SSR/CSR hydration mismatches.
- **Performance & Bundle:** Accidental server-only imports in client bundles, unbounded re-render loops, large unvirtualized lists, missing error boundaries.

## `backend-api`
*Auto-detected from:* OpenAPI/FastAPI/Express/Django/Flask/Rails/Go HTTP/Actix/Axum/Spring/GraphQL/SQL migrations/Prisma/Alembic.
- **AuthN / AuthZ / IDOR:** Missing authentication middleware, broken object-level authorization (IDOR), privilege escalation, JWT validation flaws (`alg=none`, missing `aud`/`iss`/`exp`).
- **Injection & Input Validation:** Raw SQL interpolation (SQLi), SSRF on user-supplied URLs, command/template injection, mass assignment, missing request body size limits.
- **Data Integrity & Transactions:** Non-atomic multi-step writes, missing DB transactions/isolation levels, lost updates, non-idempotent POST/webhook handlers, unsafe schema migrations (table locks, non-null without defaults).
- **Resilience & Leaks:** Missing rate limiting/timeouts on outbound calls, stack traces or internal errors leaked in HTTP responses, PII/tokens in structured logs.

## `infra-devops`
*Auto-detected from:* `*.tf`/`*.tfvars`, `Dockerfile`, `docker-compose*.yml`, `k8s/`/`helm/`/`Chart.yaml`, `.github/workflows/`, `ansible/`, `Makefile` deploy targets.
- **IAM & Secrets:** Overly broad wildcard permissions (`*:*`), hardcoded credentials/keys, secrets baked into Docker layers or CI logs, unencrypted state/storage.
- **Destructive Diffs:** Terraform/IaC resources lacking `prevent_destroy` or triggering unintended replacements (DB/volume recreation), unsafe `kubectl apply`/force-delete patterns.
- **Container & CI Supply Chain:** Running containers as `root`, unpinned base images or third-party GitHub Actions (`@main` instead of commit SHA), `pull_request_target` script injection.
- **Rollback & Availability:** Missing health/readiness probes, zero-downtime rollout gaps (`maxUnavailable`, PDBs), missing resource limits/requests, no documented rollback path.

## `data-ml`
*Auto-detected from:* `*.ipynb`, PyTorch/TensorFlow/JAX/scikit-learn/pandas/polars/DuckDB/dbt/Airflow/Prefect/Ray configs.
- **Data Leakage:** Target leakage, fitting scalers/encoders/tokenizers before train/val/test split, time-series lookahead bias, duplicate entities across splits.
- **Numerical & Silent Failures:** Unchecked `NaN`/`Inf` propagation, silent broadcasting shape mismatches, integer/float16 underflow/overflow, loss masking bugs.
- **Schema & Pipeline Drift:** Implicit column ordering assumptions, unchecked nulls/joins (unexpected row multiplication), non-deterministic ordering/seeds, unvalidated external datasets.
- **Memory & Compute:** Unbounded in-memory dataframe/tensor copies (OOM), unbatched inference/IO, missing checkpointing/resume on long runs, GPU/CPU sync stalls.

## `systems-embedded`
*Auto-detected from:* `*.S`/`*.s`/`*.ld`, bare-metal/RTOS/firmware/kernel C/C++/Rust (`no_std`, `volatile`, linker scripts, `Cargo.toml` embedded targets, CMake cross-toolchains).
- **Memory & Addressing:** Physical RAM/ROM bounds, address aliasing, linker script section overlaps, stack overflow, unaligned access faults (e.g. strict `LDRD`/`STRD`/SIMD alignment).
- **Cache, DMA & Concurrency:** Missing D-cache clean/invalidate around DMA buffers (with exact hardware cache-line stride), missing I-cache/branch-predictor invalidation after code patching, missing `DSB`/`ISB`/memory barriers, IRQ/SMP/dual-core races.
- **ABI & Low-Level Correctness:** Stack alignment (`SP % 8 == 0` / `SP % 16 == 0`) across assembly trampolines, callee-saved register preservation, `volatile` qualification on MMIO/shared ISR state.
- **Irreversible Hardware Writes:** Accidental writes/erases to flash/SPI-NOR/EEPROM/fuses/boot sectors, missing hardware bypass/recovery paths, calling blocking RTOS/VFS APIs from IRQ or wrong task context.

## `cli-library`
*Auto-detected from:* `pyproject.toml`, `Cargo.toml`, `go.mod`, `setup.py`, `package.json` with `bin`/`exports`, SDKs/CLIs.
- **API & Semver Compatibility:** Accidental breaking changes to public signatures, CLI flags, exit codes, JSON output schemas, or config file formats.
- **Filesystem & Path Safety:** Path traversal (`../`), symlink following hazards, unsafe temp-file creation, non-atomic file writes, hardcoded OS/user paths.
- **CLI Ergonomics & Hygiene:** Wrong exit codes on partial failure, stdout/stderr mixing (breaking pipes/JSON consumers), missing `--help`/validation, unclosed subprocesses/zombies.
- **Packaging & Upstream Hygiene:** Missing files in package manifest, leaked local artifacts/caches, undeclared dependencies, failing lint/format/catalog checks.
