# Track 4 Offline Schedule Simulator Screen — `RESULT.md`

**Strictly offline CPU-only deliverable. Zero GPU, `gpuq`, network, CMake, install, live edit, or promotion. No performance claims: all outputs are simulator screen results, not hardware measurements.**

## Deliverables (under `/srv/dev-bulk/builds/m5n/fast/agents/s4plan`)

| File | Purpose |
|---|---|
| [extract_calibration.py](file:///srv/dev-bulk/builds/m5n/fast/agents/s4plan/extract_calibration.py) | Deterministic extractor reading `R/work/goal130` (`sparse7.log`, `lex8.log`, `map9.log`, `merit.log`, `checks/suffix/phase.log`, `deliver/scoreboard.md`) and golden regression metadata (`protected3254e2a4/report.json`). |
| [calibration.json](file:///srv/dev-bulk/builds/m5n/fast/agents/s4plan/calibration.json) | Extracted calibration bundle (1,385,991 bytes) with SHA-256 provenance, measured-vs-interpolated verify knots, draft batch timings, 160-round `merit.log` `ODDS` traces for Q8 & Turbo, `checks/suffix/phase.log` counts, 6 W7 target cohorts, and `promoted: false`. |
| [screen.py](file:///srv/dev-bulk/builds/m5n/fast/agents/s4plan/screen.py) | `vegajet-ops/sweep.py`-compatible CPU schedule simulator sweeping `K` (`1, 2`), `conf` (`[0, 1]`), and `suffix` (`0, 1`), with optional `gate` (`0, 3, 4, 5`, default `5`), `max_rows` (hard bound `<= 30`), `suffix_rule` (`L4`, `T2`, default `L4`), and `c8_conf_mode` (`baseline`, `sweep`). Requires passing calibration by default, emits `promoted: false` unconditionally, and discloses all estimates per row. |
| [space.json](file:///srv/dev-bulk/builds/m5n/fast/agents/s4plan/space.json) | Ready-to-run `vj sweep --space` file: `K={1,2}`, `conf={0.60,0.70,0.75,0.80,0.85,0.90,0.95}`, `suffix={0,1}` with constraint `K == 2 or conf == 0.8` (16 unique non-redundant configs). |
| [RAW_INPUT_MAPPING.md](file:///srv/dev-bulk/builds/m5n/fast/agents/s4plan/RAW_INPUT_MAPPING.md) | Complete source file map, SHA-256 prefixes, C++ logic port map, field rules, measured-vs-estimated breakdown, and `estimates` tag glossary. |

Verification logs (kept outside `tmp/`):
- [protected_check.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4plan/protected_check.log) — `1737/1737 OK (read-only check)` (checked `sha256sum --quiet -c PROTECTED.sha256` directly instead of calling `B/verified-build`, because `B/protect` appends to `B/protected-checks.tsv` and `B` is strictly read-only for this worker).
- [calibration_extract.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4plan/calibration_extract.log) — calibration extraction summary.
- [calibration_check.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4plan/calibration_check.log) — JSON report from `screen.py --calibrate-only`.
- [sweep_dry_run.json](file:///srv/dev-bulk/builds/m5n/fast/agents/s4plan/sweep_dry_run.json) — `sweep.py --dry-run` plan.
- [sweep_smoke_report.json](file:///srv/dev-bulk/builds/m5n/fast/agents/s4plan/sweep_smoke_report.json) — full 16-config offline `sweep.py` report (`1.099 s`, 0 pruned).
- [sweep_smoke_stderr.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4plan/sweep_smoke_stderr.log) — stderr log (empty).
- [screen_details_16.jsonl](file:///srv/dev-bulk/builds/m5n/fast/agents/s4plan/screen_details_16.jsonl) — full per-spec, per-case JSONL outputs including all `estimates` disclosures, `k_hist`, `d1_rows_observed_real`/`estimated`, and `max_M_seen`.
- [negative_tests.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4plan/negative_tests.log) — 8/8 fail-closed negative & invariant checks PASS.

## Calibration check (against 6 real W7 `sparse7.log` 250K `C=10` cohorts)

Default tolerance: `max_abs_rel_err <= 0.05` (5%). All 7 source SHA-256 digests verified. **Result: PASS** (`max_abs_rel_err = 0.025045`, `rmse_rel_err = 0.015081`, `promoted = false`).

| Arm (`C=10`, 250K, `suffix=0`) | Real `ms/lane_tok` | Sim `ms/lane_tok` | Rel err | Real `M` | Sim `M` | Real `d1_frac` | Sim `d1_frac` | Real yield | Sim yield |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q8_K1_p0` | 11.1601 | 11.4396 | +2.50% | 16.76 | 15.09 | 0.000 | 0.000 | 15.24 | 14.12 |
| `q8_K2_p0` | 11.3341 | 11.4951 | +1.42% | 18.00 | 17.75 | 0.961 | 0.981 | 16.27 | 15.95 |
| `q8_K2_p5` | 11.1854 | 11.3133 | +1.14% | 17.02 | 16.41 | 0.132 | 0.125 | 15.51 | 15.04 |
| `turbo_K1_p0` | 10.8233 | 10.9350 | +1.03% | 15.92 | 15.09 | 0.046 | 0.000 | 14.68 | 14.18 |
| `turbo_K2_p0` | 10.8577 | 11.0219 | +1.51% | 18.11 | 18.03 | 0.967 | 0.969 | 16.23 | 16.02 |
| `turbo_K2_p5` | 10.6843 | 10.7735 | +0.83% | 17.16 | 16.75 | 0.182 | 0.156 | 15.53 | 15.29 |

*Residual notes:*
- Relative errors are uniformly +0.83% to +2.50% across all 6 cohorts (conservative bias: simulator slightly overestimates `ms/lane_tok`).
- `q8_K1_p0` and `turbo_K1_p0` sit near `M=15.09` in sim vs `16.76` / `15.92` in `sparse7.log` because the faithful C++ `INITIAL_PACKED_CURVE` warm start (`M=20: 20.3 ms`) leaves `curve_ms[20]` stale once early rounds settle at `M=15`.
- The same stale-prior effect produces a sensitivity cliff in `turbo_C10_250k` at `conf >= 0.85` (`M=16.75 -> 15.28`, `+0.135 ms/lane_tok` simulated). Worth checking on real hardware if sweeping `conf` above `0.80`.

## Offline `sweep.py` smoke summary (16 configs, `direction=lower`, `ms_per_lane_tok`)

Base: `K=2 conf=0.8 suffix=0` (baseline gate policy `5`, `max_rows=30`). All 16 configs exact, 0 pruned, `elapsed_s=1.099`, `promoted=false` on every row, `max_M_seen <= 30` on every case.

- **Without suffix (`suffix=0`)**: baseline `K=2 conf=0.8 suffix=0` ranks first among non-suffix configs (`mean=10.4608`, `q8_C10=11.3133`, `turbo_C10=10.7735`, `q8_C8=10.0933`, `turbo_C8=9.6631`). Lowering `conf` to `0.60–0.75` is flat within `0.004 ms/lane_tok` (and uses estimated unlogged `d=1` survival below `0.80`).
- **With suffix (`suffix=1`, `L4`)**: `K=1 conf=0.8 suffix=1` ranks lowest (`mean=10.2708`), **but only under optimistic replay assumptions** (`checks/suffix/phase.log` omits unobserved failed first-draft rows and assumes free CPU search/append). Existing artifact [REPORT.md](file:///srv/dev-bulk/builds/m5n/release/work/goal130/checks/suffix/REPORT.md) concludes literal `L4` suffix stays below the `0.5 ms/round` hardware screening bar.
- **No promotion**: do not promote any candidate from this CPU simulator alone.

## How to run `vj sweep` yourself

```bash
VJ_ALLOW_GPU=0 python3 -B /srv/dev/projects/vegajet-ops/sweep.py \
  --space /srv/dev-bulk/builds/m5n/fast/agents/s4plan/space.json \
  --base 'K=2 conf=0.8 suffix=0' \
  --strategy grid \
  --direction lower \
  --screen-batch 8 \
  --top-k 6 \
  --screen 'python3 -B /srv/dev-bulk/builds/m5n/fast/agents/s4plan/screen.py --calibration /srv/dev-bulk/builds/m5n/fast/agents/s4plan/calibration.json' \
  --out /srv/dev-bulk/builds/m5n/fast/agents/s4plan/tmp/user_sweep_report.json
```

(Or pass `vj sweep` with the same flags. To screen `C=10` only without the `C=8` subset estimate, append `--cases q8_C10_250k,turbo_C10_250k` to the `--screen` command.)
