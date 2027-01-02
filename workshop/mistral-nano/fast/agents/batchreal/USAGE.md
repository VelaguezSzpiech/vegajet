# Usage — Real Legacy Regression Driver (`legacy_regression_driver.py`)

This driver compares the unchanged live `nano_delegate.py` against the staged `nano_delegate.py` on an **already-running** legacy `q8` or `turbo` Nano server (`127.0.0.1:8137`), inside an **existing** GPU lease.

It never starts servers, never touches `gpuq` (unless `--gpuq-verify` is passed), never modifies release/integration files, and keeps all `HOME`, `cwd`, XDG dirs, `TMPDIR`, logs, and reports inside a caller-provided private (`0700`) `--work-dir`.

## Prerequisites

1. A live legacy 10-slot server (`q8` or `turbo`) is already ready on `127.0.0.1:8137`.
2. You are inside the existing lease owning that server.
3. Create a private (`0700`) work directory outside `/srv/dev/projects/m5n-fast`, `/srv/dev-bulk/builds/m5n/release`, `/srv/dev-bulk/builds/m5n/fast/integration`, and outside `~/.local/state/nano-delegate`, `~/.local/bin`, `~/.pi`:
   ```bash
   umask 077
   mkdir -m 0700 -p /path/to/private/legacy-reg-work
   ```

## Commands

### Full regression on Q8
```bash
python3 -B /srv/dev-bulk/builds/m5n/fast/agents/batchreal/legacy_regression_driver.py \
  --work-dir /path/to/private/legacy-reg-work \
  --profile q8 \
  --sizes 8,9,10 \
  --seed 20261228 \
  --max-tokens 4096
```

### Full regression on Turbo
```bash
python3 -B /srv/dev-bulk/builds/m5n/fast/agents/batchreal/legacy_regression_driver.py \
  --work-dir /path/to/private/legacy-reg-work \
  --profile turbo \
  --sizes 8,9,10 \
  --seed 20261228 \
  --max-tokens 4096
```

### Lease-guarded run (optional)
```bash
python3 -B /srv/dev-bulk/builds/m5n/fast/agents/batchreal/legacy_regression_driver.py \
  --work-dir /path/to/private/legacy-reg-work \
  --profile q8 \
  --require-lease-env \
  --min-lease-sec 180 \
  --gpuq-verify
```

### Inspect generated batches without running clients
```bash
python3 -B /srv/dev-bulk/builds/m5n/fast/agents/batchreal/legacy_regression_driver.py \
  --work-dir /path/to/private/legacy-reg-work \
  --emit-batches-only \
  --seed 20261228 \
  --sizes 8,9,10
```

### Selective checks
`--checks` accepts any comma-separated subset of:
`status,batches,lease,slot_isolation,failures`

Example (zero-generation smoke check only):
```bash
python3 -B /srv/dev-bulk/builds/m5n/fast/agents/batchreal/legacy_regression_driver.py \
  --work-dir /path/to/private/legacy-reg-work \
  --profile q8 \
  --checks status,failures
```

## Generation Request Count (default `--sizes 8,9,10`)

- `status`: 0 completions (GET `/v1/models` only)
- `batches`: `(8 + 9 + 10) * 2 turns * 2 clients = 108` completions
- `lease`: 2 completions (sibling lane 10 alongside locked lane 9, once per client) + 2 GET `/v1/models` with synthetic `NANO_LEASE_END_MS`
- `slot_isolation`: 2 completions (single lane in alternate `cwd`, once per client)
- `failures`: 0 completions (all CLI, mismatch, corrupted-history, and single-lane lock cases fail before dispatch)

## Outputs (`<work-dir>/runs/<run-id>/`)

- `report.json` — full structured report including SHA-256 of both scripts, seed, lease env summary, all check results, recall/leak matrices, prompt-token growth, session hashes, and unchanged-vs-staged comparison
- `summary.txt` — human-readable PASS/FAIL summary
- `batches/manifest.json` and `batches/size-{8,9,10}-turn{1,2}.json` — reproducible input batches
- `logs/*.{stdout,stderr}` — raw client outputs
- `clients/{unchanged,staged}/{home,cwd,tmp}/` — isolated per-client state

## Exit Codes

- `0`: PASS (all requested checks passed)
- `1`: FAIL (one or more checks failed; see `report.json` and `summary.txt`)
- `2`: Usage, unsafe `--work-dir`, missing script, `--require-lease-env` / `--min-lease-sec`, or `--gpuq-verify` refusal

## Caveats

1. **Offline selftest ≠ live proof.** `selftest_driver.py` uses in-memory `HTTPConnection` mocks with zero sockets and zero ports. Live Tekken tokenization, real GPU scheduling, real server-side prefix caching, and actual model recall/slot isolation can only be proven when the coordinator runs this driver against the live server on `127.0.0.1:8137`.
2. **No live server-side lease expiry test.** Neither `nano_delegate.py` nor legacy `nano.py` reads `NANO_LEASE_END_MS`; `FastLease` is compiled only under `#ifdef M5N_FAST_ARENA`. The driver checks client-side `NANO_LEASE_END_MS` neutrality, optional `--min-lease-sec` gating, and per-lane `flock` lease contention, but does not force server-side lease expiry on a shared live lease.
3. **Greedy text equality is informational.** Because GPU batch shapes can change close greedy decisions, the driver fails on missing facts, cross-lane leaks, non-`stop` finish reasons, schema/key/rc mismatches, or broken session persistence—not on minor phrasing differences between two live calls.
4. **Max tokens budget.** Default `--max-tokens 4096` covers `reasoning_effort: low` plus short replies. If a model spends more reasoning tokens on a turn, raise `--max-tokens` (up to `65536`).
5. **Unchanged vs staged `--profile fast`.** Both exit `2` on a legacy server for `--profile fast --lane 1` (zero POSTs), for different reasons (`argparse` unrecognized argument on unchanged vs `Server is <profile>, requested fast` on staged). The `failures` check verifies both exit `2` with their expected stderr diagnostics.
6. **Turbo `--status` quirk (real `nano_delegate.py` behavior).** `nano_delegate.py` returns `int(a.turbo and info["profile"] != "turbo")` for `--status`, so `--status --turbo` exits `1` on a `q8` server while `--status` (no `--turbo`) exits `0` on a `turbo` server. Task invocations still fail with exit `2` on any mismatch in either direction.
7. **No performance claims.** `wall_ms` is recorded strictly for operational timeout diagnostics, not as a benchmark.
