# Independent Final Audit — `nano-fast` / `nano-swarm`

Scope: strictly offline, CPU-only read-only audit against `/srv/ai/nano-fast-goal.md` §9 and `/srv/dev/projects/m5n-fast/COMPACTION_ANCHOR.md` §6–10. No GPU, `gpuq`, network, subagents, service contact, installs, or edits outside `/srv/dev-bulk/builds/m5n/fast/agents/final-proof`. No performance claims are made here; this report audits documentary accuracy, evidence consistency, arithmetic, isolation, safety records, and release gates.

## Blocking Findings

- **P0:** None (`0`).
- **P1:** None (`0`).

## Audit Checks Verified

### 1. Document alignment and evidence presence
- Reviewed `/srv/ai/nano-fast-goal.md` (§9), `/srv/dev/projects/m5n-fast/COMPACTION_ANCHOR.md` (§6–10), `/srv/dev-bulk/builds/m5n/fast/final/FAST_RESULTS.md`, `/srv/dev-bulk/builds/m5n/fast/HANDOFF.md` (`495` words, under 600), `/srv/dev-bulk/builds/m5n/fast/path-a/TTA.md`, `/srv/dev-bulk/builds/m5n/fast/swarm4/Scoreboard.md`, and `/srv/dev-bulk/builds/m5n/fast/spec5/Scoreboard.md`.
- Confirmed all 47 referenced paths under `/srv/dev-bulk/builds/m5n/fast` exist (`0` missing), plus `/srv/dev-bulk/builds/m5n/SWARM.md` and `/srv/ai/models/mistral/nemochonk-nano-95b-heretic-q8-mxfp4/NemoChonk-Nano-95B-A7B-Heretic-Q8_0.gguf` (`55182847200` bytes).
- Confirmed `/srv/dev-bulk/builds/m5n/fast/DONE` does not yet exist; audit precedes final local documentation commit and `DONE`.
- Confirmed local commits exist and match cited checkpoints:
  - `m5n/fast`: `4d173047` (Track 1), `8191a94f` (Track 2), `459d1be0` (Track 3), `d824f4f1` (Track 4), `ad8dc7ff` (Track 5), tag `nano-swarm-golden` -> `3254e2a4c279237f067574639209ef4ae485df14`.
  - Uncommitted tracked diffs in `P`: `M COMPACTION_ANCHOR.md` and `M tools/m5n/SWARM.md` (expected pre-commit documentation state).
  - `$HOME/.agents/skills/nano-swarm`: commit `d75cd2c`, `SKILL.md` is `38` lines (`<= 45`).
  - `/srv/dev/projects/torchspec-nano-offline`: commit `a5eaf06`.

### 2. Arithmetic and gate cross-checks
- **Context growth (8K to 1M):** Recomputed all 12 cells for Fast Q8, Fast Turbo, and Fast Max at M=1, 4, 8, 12 against `path-b/MEASURED.md` and `path-c/MEASURED.md`; all match within `0.006` percentage points (rounding). Maximum observed difference is Turbo M=12 (`12.8181 -> 14.5556` computes `13.555%`, printed `13.55%`).
- **Speed-law miss table:** Recomputed `required = target * (verify + draft + host) / 1000` for all 9 rows; all match within `0.001`. Recomputed C=2 1M slowest-below-median gaps: `0.54%` (prose), `5.73%` (code), `3.41%` (edit), matching disclosed `0.5%`, `5.7%`, `3.4%` (`Mixed` against 3% limit).
- **MRI attribution (Track 1):** `path-b/MRI.md` 1M `packed_score + write_blocks + vote_blocks`:
  - M=4: `0.3444 + 0.1708 + 0.2556 = 0.7708 ms` (reported `about 0.77 ms`).
  - M=12: `0.7832 + 0.4318 + 0.5849 = 1.7999 ms` (reported `1.80 ms`).
- **Track 1/2/3 raw replay and Concise checks:**
  - `path-b/gate.log`: `45900` exact decode tokens (`fast: True`, `pathb: True`).
  - `path-c/gate.log`: `tail10` `623/640`, KL `0.008914`, `exact_match: True`, `12240` tokens; `turbo` `632/640`, KL `0.003078`.
  - `wave-j2/matched_quality.json`: `exact-batch-j2` vs `batch-j2` is `624/640`, KL `0.0037996`.
  - `path-a/timing.json`: replay `8244 + 9670 + 10628 = 28542` tokens; active Concise overhead at M=1/4/8/12 matches `+0.74% / +1.75% / +3.17% / +1.29%` (`Missed except M1`); 1M edit Concise `0.85` completions are `1677.70 ms` (`1.68 s`) and `2494.81 ms` (`2.50 s`).
  - `path-a/TTA.md`: 15 matched pairs weighted means match `548.9 -> 264.3` hidden IDs, `2.67 -> 1.36 s` first visible, `3.06 -> 1.74 s` complete (`-43.1%`), 5 unmatched caps disclosed.
- **Track 4 (`swarm4`):** Recomputed harmonic means for all 10 rows in `swarm4/promotion.json` and `swarm4/decision.log`; exact match (`0.00000` delta on full-precision entries). Verified `eligible: false` on `q8`, `turbo`, and `max`; `raw_checked` exact matches `5120/5120` (Q8, Turbo) and `53846/53846` (Max). Short native prompt 5 (`146` IDs) excluded and disclosed. No false promotion: golden `3254e2a4` remains default.
- **Track 5 (`spec5`):** Recomputed `vtps_pct` against mean of the two controls from `spec5/decision.json`: `prose1 +0.88%`, `code1 -1.52%`, `prose10 -0.29%`, `code10 -1.04%`. `spec5/qat.log` confirms `31.2288 s` total subprocess; `spec5/training.json` confirms `606` steps, `0` nonfinite, `772` updated / `763` rounded rows. `spec5/control-check.md` confirms C=1 raw/draft mismatch even on unmodified control and C=10 `50/50` (`17666/17666`). `decision: "DROP"`; no QAT overlay installed.
- **Fixture & soak:** `read1.log` cumulative segments sum to `1257.404851 s` for `1047552` tokens (`833.11 tok/s`). `wave-3/proof/installed-lease.log` confirms 5-min C=4 soak (`50` turns, `51200` generated, `0` pauses).

### 3. Real installed Pi 256-turn evidence, caveats, and growth timing
- Verified JSON reports, `NANO_METRICS` lines in `final/logs/*.log`, `pi-*.json`, `pi-*.stderr` (`Response was truncated: the model reached its output token limit.`), and `barrier*` metadata:
  - `fast`: `14` real Pi turns (`C=1/2` at `1M`, `C=4` at `250K`, 2 turns each), `8` thought-only (`vis=0`), `all_facts=21`. Prefill medians/slowest match `FAST_RESULTS.md`. `barrier*` metadata shows real `profile: "fast"`, `effort: "low"`, `tokens: 256` with unmodified system header.
  - `fast-turbo-concise`: `4` real Pi turns (`C=2` at `1M`), `1` thought-only, `all_facts=6`.
  - `fast-turbo-max-concise`: `8` real Pi turns (`C=4` at `250K`), `7` thought-only, `all_facts=12`.
- **Header test hook caveat verified and disclosed:** `final/sync.js` validates the full prompt and rewrites only `Nano fast-turbo` / `Nano fast-turbo-max` -> `Nano fast` in the displayed system header to match the pre-recorded Q8 prefix; `barrier*` JSON records both `sourceTitle` and `fixtureTitle`. The aborted Turbo uncached-header attempt is retained in `final/logs/turbo-header/` and `final/proof/turbo-header/` (stopped cleanly, `129 ms`, `0` errors). Normal-header preflight checks (`header-fast-turbo.log`, `header-fast-turbo-max.log`) passed before HTTP.
- **Growth timing and thermal pause attribution:** Verified directly from `final/logs/fast.log`:
  - Growth request `10` (`249984 -> 524160`, `prefill_ms: 300244.305`, `decode_ms: 55.218`, monotonic duration `546363.347 ms`, `request_wall_s: 547.819`, `hits: 3`).
  - Extra time `546363.347 - 300244.305 - 55.218 = 246063.824 ms` matches lease `thermal pause_ms=246011.0` within `52.8 ms` (`53 ms`).
  - Five long 8,192-token intervals (`40442`, `49788`, `48867`, `51624`, `54356 ms` vs `8925.0 ms` median normal) plus final partial interval (`54313.5 ms`) account for the cooling pause inside request `10`.
  - Checked monotonic intervals (`sent_ns..done_ns`) of all `14` Q8 Pi turns against request `10`: `overlap_growth=False` for every single turn.
  - Original `final/proof/fast-health-original.json` is preserved alongside `final/proof/fast-health.json` (which differs only in `growth_attributed`, `lease_pause_ms`, `t1`, and `timed_no_observed_pause`).

### 4. Hardware peaks, stale latch recovery, protection, clients, and idle state
- **Hardware table:** Cross-checked all 6 rows in `FAST_RESULTS.md` against `final/proof/*-health.json` (max of `cards` and `guard`): exact match for GiB, junction °C, HBM °C, VrMem1, request count, `0/0` UE/DE, and release ms (`117–129 ms`).
- **Stale latch handled once:** `final/logs/fast.log` confirms `SystemExit: FAIL VrMem1 out of range or stale` after clean release (`122 ms`, `3 queues`, `3442 blocks`, `0 errors`). `final/proof/stop-status.json` (`closed: HOLD: safety latch`), `stop-recovery-check.json` (`clearable`, `stale or invalid heartbeat`), `stop-recovery.log` (`audit HOLD.cleared-1798516230`), and `stop-after.json` (`mode: managed`, `jobs: []`, `queue_clear_cards: [0, 1, 2]`) confirm single audited transient recovery. `final/proof/fast-tool.log` failure on Q8 is retained and NOT claimed as passing.
- **Original protection (independent check):** Executed read-only `sha256sum -c --quiet /srv/dev-bulk/builds/m5n/fast/PROTECTED.sha256` -> `PROTECTED_SHA256_OK: 1737 files`. Checked `ls -l $HOME/.local/bin/nano-*`: `nano-swarm`, `nano-swarm-turbo`, and `nano-swarm-golden` point to the protected golden release; `nano-fast*` and `nano-swarm-stage*`/`-turbo-max*`/`-concise` are additive symlinks.
- **Clients & skill discovery:** Verified logs `fast-delegate.log`, `fast-turbo-delegate.log`, `fast-turbo-max-delegate.log`, `fast-turbo-tool{,-agy1,-agy2}.log`, `fast-turbo-max-tool.log`, `legacy-installed.log`, `pi-tool-golden.log`, `swarm-turbo-max-{heretic,tool,toggle}.log`, `fast{,-turbo,-turbo-max}-toggle.log`, `shells.log`, `acp.log` (both `agy` and `agy1` discover `nano-swarm`), `verify-installed-final.log` (`13/13` routes, `38` lines), `tests-nano.log`, `tests-delegate.log` (`15/15`), and `tests-pi.log` (`7/7`).
- **Recorded idle state:** `final/proof/preaudit-queue.json` (`mode: managed`, `jobs: []`, `queue_clear_cards: [0, 1, 2]`, `TRIPPED: false`, `owned_workers: []`, `nano_servers: []`, `listening: false`, `ue: 0`, `de: 0`, `swap_kib: [0, 0]`) and `final/proof/preaudit-ras` (`0` UE/DE on `0c`, `45`, `48`) match. Read-only check of `/proc/net/tcp` confirmed `0` sockets on port `8137` (`:1FC9`).

## Non-Blocking Notes (P2)
1. `P` currently has uncommitted doc changes (`COMPACTION_ANCHOR.md`, `tools/m5n/SWARM.md`) awaiting the post-audit final local documentation commit and `DONE`.
2. Fast Turbo M=12 context growth (`12.8181 -> 14.5556`) rounds to `13.56%` half-up vs `13.55%` reported (`0.005%` rounding edge).
3. Functional 4-worker smoke logs `fast-turbo-delegate.log` (`13.676 s`) and `fast-turbo-max-delegate.log` (`4.168 s`) took longer wall time than `fast-delegate.log` (`0.387 s`); they are smoke/correctness checks and are not cited as speed results.

VERDICT: PASS
