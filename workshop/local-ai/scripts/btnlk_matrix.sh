#!/usr/bin/env bash
# Bottleneck-table (d476e7) screen matrix: runs a list of arms back to back, unattended,
# with one server load per arm, then prints one markdown table with warm decode medians.
#
# Usage: btnlk_matrix.sh <plan-file> [--max-new N]
# Plan line format (one arm per line, '#' comments allowed):
#   label | config.json | target-tokens | baseline-label-or- | drop-cache 0/1 | purpose
# baseline-label refers to an EARLIER arm in the same plan; it is resolved to that arm's run id.
# Output: results/runs/<rid>/ per arm (full bench_record snapshot), plus
#   results/btnlk-matrix-<UTC>.tsv  (machine table) and the markdown table on stdout.
set -u
ROOT=$HOME/local-ai
cd "$ROOT" || exit 1
plan=${1:?plan file}
shift || true
export BTNLK_MAX_NEW=96
[ "${1:-}" = "--max-new" ] && export BTNLK_MAX_NEW=$2
TS=$(date -u +%Y%m%dT%H%MZ)
TSV="results/btnlk-matrix-${TS}.tsv"
: > "$TSV"
declare -A RIDOF

while IFS= read -r line; do
  case "$line" in ''|'#'*) continue ;; esac
  IFS='|' read -r label cfg depth base drop purpose <<< "$line"
  label=$(echo "$label" | xargs); cfg=$(echo "$cfg" | xargs); depth=$(echo "$depth" | xargs)
  base=$(echo "$base" | xargs); drop=$(echo "$drop" | xargs); purpose=$(echo "$purpose" | xargs)
  base_rid="-"
  [ "$base" != "-" ] && base_rid=${RIDOF[$base]:--}
  echo "### arm $label (cfg $cfg, depth $depth, baseline ${base_rid})"
  out=$(./scripts/btnlk_arm.sh "$label" "$cfg" "$depth" "$base_rid" "$drop" "$purpose" 2>&1)
  rid=$(printf '%s\n' "$out" | sed -n 's/^RUNID=//p' | tail -1)
  if [ -z "$rid" ]; then
    echo "ARM FAILED: $label"; printf '%s\n' "$out" | tail -15
    printf '%s\t%s\tFAILED\t\t\t\t\n' "$label" "$cfg" >> "$TSV"; continue
  fi
  RIDOF[$label]=$rid
  python3 - "$label" "$cfg" "$depth" "$rid" >> "$TSV" <<'PY'
import json, statistics, sys
label, cfg, depth, rid = sys.argv[1:5]
m = json.load(open(f"results/runs/{rid}/manifest.json"))
r = m.get("results") or {}
allv = [v for k, v in r.items() if k.startswith("decode_tps_")]
warm = [v for k, v in r.items() if k.startswith("decode_tps_") and not k.startswith("decode_tps_r1_p1")]
pre = r.get("prefill_tps_p1", "")
med = statistics.median(warm) if warm else ""
print(f"{label}\t{cfg}\t{depth}\t{rid}\t{med}\t{r.get('decode_tps_r1_p1','')}\t{pre}\t{(m.get('status') or '')}")
PY
done < "$plan"

python3 - "$TSV" <<'PY'
import csv, statistics, sys
rows = list(csv.reader(open(sys.argv[1]), delimiter="\t"))
base = next((float(r[4]) for r in rows if r[4]), None)
print("\n| arm | depth | warm decode t/s | first-turn t/s | prefill t/s | vs first arm | verdict |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    label, cfg, depth, rid, med, first, pre, st = (r + [""] * 8)[:8]
    medf = float(med) if med else None
    d = f"{medf / base:.2f}x" if (medf and base) else "-"
    v = "SMOKE" if st == "done" else (st or "SMOKE")
    print(f"| {label} | {depth} | {med or '-'} | {first or '-'} | {pre or '-'} | {d} | {v} |")
print(f"\nruns: results/runs/. table: {sys.argv[1]}")
PY
