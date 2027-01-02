# body-v8 prepared card run (evidence, no speed claim)

- Branch `iq1m/dspark` HEAD includes proof `dspark-body-u4-hc` (`aecdf12d`), `ar_post` Jacobi fix (`2d387b34`), and `dspark-attn-split` (`c0dbb135`).
- `dspark/work/mods/body_v8`: 13 modules strict-gate PASS (`work/build_body_v8_new.txt`); CPU emulator all 6 suites PASS (`work/cpu_body_v8.log`).
- Mock pointer audit with `VJ_DSPARK_MP_T=1 AUDIT_NO_COMPARE=1 ANCHORS=2`: `AUDIT PASS pointer_checks=39642 bad=0` (`audit_body_v8.log`).
- Preflight for the exact command below returned rc=0 (`preflight_body_v8.log`) using modules `body_v8`, `base_v8`, `head_accept` and binary `dspark/work/port_b/iq`.
- Command (queued only through `card.sh -p dspark-body-u4-hc`):
  `bash /srv/dev/projects/ds41-iq1m/dspark/work/run_body_v8_ab.sh body-v8-ab1`
- Arms `30,5` in one load (old vs new body), prose1+prose2, N=48; validates token exactness (row-width near ties expected at same margins), prose acceptance recovery, and draft/commit timing.
- Forecast: `dspark-body-u4-hc` 221 us/step (Q=2; 281 us raw Q=5) plus `dspark-attn-split` 208 us/step; no measured result yet (cards held; UPDATE136/137/138).
