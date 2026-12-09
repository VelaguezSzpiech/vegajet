#!/usr/bin/env bash
# Compatibility entry point for the engineering directive; policy lives in vj_judge.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
if ! grep -q 'THE CORE LAW OF VEGAJET' docs/PERMANENT_DIRECTIVE.md; then
    printf '%s\n' 'stop_gate: missing or incomplete docs/PERMANENT_DIRECTIVE.md' >&2
    exit 1
fi
frozen=(ops/kernels/vj_qwen4exp.hip ops/qwen4exp_launch.hpp models/qwen4exp/)
if ! git diff --quiet 99cf071 HEAD -- "${frozen[@]}" ||
   [[ -n $(git status --porcelain -- "${frozen[@]}") ]]; then
    printf '%s\n' 'stop_gate: frozen reference files changed' >&2
    exit 1
fi
exec tools/vj_judge.py "$@" --tier 0
