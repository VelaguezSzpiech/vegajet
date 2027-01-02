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
