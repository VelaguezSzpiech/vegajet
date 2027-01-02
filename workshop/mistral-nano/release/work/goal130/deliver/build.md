From `release/src`, use an empty absolute output directory on DEV_BULK. The two profiles use matched hosts, r30 objects and the original `freq64.ids` map. The reproducible build uses Git object `f2bb092f` for the inherited n32bank sources. Keep the existing banks intact. The commands below rebuild and compare to the installed releases without running a model.

```bash
set -euo pipefail
export JOBS=2 M5N_PACKED=1 M5N_FUSED_ROWS=1 M5N_MATCH_N32BANK=1
export M5N_STACKED_SELECT=1 M5N_PACKED_SCORE=1 M5N_FULL_CHUNK=1
work=$(realpath ../work)
for bank in n32sparse n32sparse-i8; do
    export M5N_INT8_ROWS=0
    if [ "$bank" = n32sparse-i8 ]; then export M5N_INT8_ROWS=1; fi
    out=$(mktemp -d "$work/$bank.rebuild.XXXXXXXX")
    TMPDIR="$out" tools/m5n/build_engine.sh "$out"
    (
        cd "$out"
        sha256sum --quiet -c "$work/$bank/SHA256SUMS"
        sha256sum vj_m5n_engine long20_*.co >SHA256SUMS
        cmp SHA256SUMS "$work/$bank/SHA256SUMS"
    )
done
```

The deployed manifests have 117 entries for Q8 and 119 for Turbo. The dispatcher selects the profile by the launcher name. Preserve the `nano-swarm-turbo` link when installing. Q8 uses `production/sessions` and Turbo uses `production/sessions-turbo` for engine checkpoints. Pi still uses the shared `nano-long` client profile. The coordinator and budget extension installed beside `pi-nano` are copies of `tools/m5n/nano-swarm.ts` and `tools/m5n/nano-budget.js`. Run `node --test tests/test_m5n_pi.mjs` with the local Node 24 and Pi SDK and `python3 -B tests/test_m5n_swarm_score.py` to test those contracts offline.
