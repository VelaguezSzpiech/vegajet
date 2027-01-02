#!/usr/bin/env bash
# Full native-context DeepSeek session; normal OMP tools, rules and project context.
# Start the resident endpoint separately: systemctl --user start strata-dsv41
set -euo pipefail
if ! curl --fail --silent --max-time 5 http://127.0.0.1:8081/health >/dev/null; then
  echo 'DeepSeek is not ready. Start it with: systemctl --user start strata-dsv41' >&2
  exit 1
fi
exec omp --model Local/deepseek-v4.1-flash-coder "$@"
