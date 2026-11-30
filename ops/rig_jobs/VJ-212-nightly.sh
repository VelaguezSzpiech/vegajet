#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-212 nightly: compile the sprint/v0.2-base code objects on the rig with the stock
# llvm.org clang (no ROCm) and gate them against ops/hsaco_upstream_baseline.json, then
# archive the audit JSON for both arches.
#
# CI already runs this compile + gate blocking on every push (job `hsaco-upstream`). The
# nightly exists to run the same commands on the machine that owns the cards and the
# qualified toolchains, so a runner/toolchain drift is caught within a day, and to keep a
# dated record of private-segment bytes, VGPR ceilings and ISA flags per kernel. TheRock /
# ROCm 7.12 is used here only for the optional qualification build (J3), never as the
# source of the gate numbers.
#
# You set only:
#   VJ212_SRC         checkout to refresh with the sprint branch (default /data/vegajet/nightly/vj212-src)
#   VJ212_RESULTS     archive root (default /data/vegajet/rig-results/VJ-212)
#   VEGAJET_ROCM_PATH optional TheRock 7.12 prefix; without it J3 prints SKIP (a skip is not a pass)
# Optional: VJ212_BRANCH (default sprint/v0.2-base), VJ212_REMOTE (default origin).
#
# Run in tmux on the rig, from any directory:
#   tmux new -s vj212nightly 'bash ops/rig_jobs/VJ-212-nightly.sh 2>&1 | tee vj212-nightly.log'
# Never uses sudo, never pushes, never touches clocks/power/VBIOS. Results stay under
# $VJ212_RESULTS (no home-directory paths in the archive).
set -euo pipefail

SRC=${VJ212_SRC:-/data/vegajet/nightly/vj212-src}
BRANCH=${VJ212_BRANCH:-sprint/v0.2-base}
REMOTE=${VJ212_REMOTE:-origin}
DAY=$(date +%F)
OUT=${VJ212_RESULTS:-/data/vegajet/rig-results/VJ-212}/$DAY
ARCHES=(gfx906 gfx908)

# rig_queue.sh needs a shared, writable lock dir; say so instead of failing mid-job.
LOCK_DIR=${RIG_LOCK_DIR:-/var/lock/vegajet}
if [[ ! -d $LOCK_DIR || ! -w $LOCK_DIR ]]; then
    echo "STOP: $LOCK_DIR is missing or not writable. Run once, then start this script again:" >&2
    echo "  sudo mkdir -p $LOCK_DIR && sudo chown $(id -un) $LOCK_DIR" >&2
    exit 2
fi
[[ -d $SRC/.git ]] || { echo "STOP: $SRC is not a git checkout (set VJ212_SRC)" >&2; exit 2; }
# Run from any directory: the queue wrapper comes from the checkout this script lives in.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
QUEUE=$HERE/tools/rig_queue.sh
[[ -x $QUEUE ]] || { echo "STOP: $QUEUE not found or not executable" >&2; exit 2; }
command -v cmake >/dev/null || { echo "STOP: cmake not found" >&2; exit 2; }

# LLVM deb packages only symlink the compiler into /usr/bin; the lane needs the sibling
# clang-offload-bundler/llvm-objdump of the same install, so put the real bin dir first.
for cand in /usr/lib/llvm-22/bin /usr/lib/llvm-21/bin; do
    [[ -d $cand ]] && PATH=$cand:$PATH
done
export PATH
export RIG_RESULTS=$OUT/queue          # queue ledger lands in the archive, not in a home dir
mkdir -p "$OUT/queue" "$OUT/hsaco"

# J0 refresh the sprint checkout. No GPU, but it mutates the shared tree the compile jobs read,
# so it runs through the same queue. Pass: exit 0 and HEAD is the tip of $REMOTE/$BRANCH.
"$QUEUE" --cards 0 --priority 2 --timeout 600 --label VJ-212-nightly-sync -- \
    bash -c 'set -euo pipefail
        git -C "$1" remote get-url "$2" >/dev/null
        git -C "$1" fetch --prune --quiet "$2" "+refs/heads/$3:refs/remotes/$2/$3"
        git -C "$1" checkout --quiet --detach "refs/remotes/$2/$3"
        git -C "$1" log -1 --format="%H %s"' _ "$SRC" "$REMOTE" "$BRANCH" \
    | tee "$OUT/sync.txt"
COMMIT=$(git -C "$SRC" rev-parse HEAD)
echo "nightly commit: $COMMIT"

# J1/J2 compile + gate, one job per arch. The two steps stay in one queued command so the
# audit JSON always belongs to the objects just built. Pass: exit 0, build log reports 38
# targets, audit JSON exists with gate PASS (no new/growing finding, unchanged object count).
for arch in "${ARCHES[@]}"; do
    "$QUEUE" --cards 0 --priority 2 --timeout 5400 \
        --label "VJ-212-nightly-$arch" -- \
        bash -c 'set -euo pipefail
            cd "$1"
            cmake --preset "hsaco-upstream-$2"
            cmake --build --preset "hsaco-upstream-$2" --target hsaco_upstream
            cmake --build --preset "hsaco-upstream-$2" --target hsaco_upstream_audit' \
        _ "$SRC" "$arch" > "$OUT/build-$arch.log" 2>&1
    cp "$SRC/build/hsaco-upstream-$arch/hsaco/$arch/audit-$arch.json" "$OUT/hsaco/"
    cp "$SRC/build/hsaco-upstream-$arch/hsaco/$arch/targets.txt" "$OUT/hsaco/targets-$arch.txt"
    ( cd "$SRC/build/hsaco-upstream-$arch/hsaco/$arch" && sha256sum ./*.hsaco ) \
        > "$OUT/hsaco/sha256-$arch.txt"
    echo "OK $arch: $(grep -c 'Building upstream-clang' "$OUT/build-$arch.log") objects built, " \
         "gate: $(grep -o 'baseline gate.*' "$OUT/build-$arch.log" | tail -1)"
done

# J3 qualification build (optional). The same sources through the qualified TheRock 7.12
# toolchain, so a nightly can never claim the ROCm path still builds when only the upstream
# path does. Pass: exit 0. Without VEGAJET_ROCM_PATH this prints SKIP and is not a pass.
if [[ -n ${VEGAJET_ROCM_PATH:-} ]]; then
    "$QUEUE" --cards 0 --priority 3 --timeout 7200 \
        --label VJ-212-nightly-therock -- \
        bash -c 'set -euo pipefail
            cd "$1"
            cmake --preset gpu-gfx906 -DVEGAJET_ROCM_PATH="$2"
            cmake --build --preset gpu-gfx906 --target vegajet_hsacos' \
        _ "$SRC" "$VEGAJET_ROCM_PATH" > "$OUT/build-therock-gfx906.log" 2>&1
    echo "OK therock: qualification code objects built"
else
    echo "SKIP therock qualification: VEGAJET_ROCM_PATH unset (skip is not a pass)"
fi

# Archive summary: one verdict per arch plus the spill/VGPR/barrier counts, so a night can be
# compared against the next without re-reading the full tables. Pass: every arch gate PASS.
python3 - "$OUT" "$COMMIT" "$DAY" "${ARCHES[@]}" <<'PY'
import json, sys, pathlib
out, commit, day, archs = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
summary = {'date': day, 'commit': commit, 'schema': 'vegajet-hsaco-nightly/1', 'arches': {}}
failed = []
for arch in archs:
    path = out / 'hsaco' / f'audit-{arch}.json'
    if not path.exists():
        summary['arches'][arch] = {'error': 'audit JSON missing'}
        failed.append(arch)
        continue
    data = json.loads(path.read_text())
    rows = [k for c in data['code_objects'] for k in c['kernels']]
    gate = data.get('gate') or {}
    entry = {
        'code_objects': len(data['code_objects']),
        'kernels': len(rows),
        'private_segment_kernels': sum(1 for k in rows if k['private_segment_fixed_size']),
        'worst_private_segment_bytes': max((k['private_segment_fixed_size'] for k in rows), default=0),
        'vgpr_ceiling_kernels': sum(1 for k in rows if 'VGPR ceiling' in k['failures']),
        'barrier_rule_kernels': sum(1 for k in rows if any('barrier' in f for f in k['failures'])),
        'pinned': gate.get('pinned', 0),
        'regressions': gate.get('regressions', []),
        'improved': gate.get('improved', []),
        'strict_ok': data.get('strict_ok', False),
        'gate_ok': data.get('ok', False),
    }
    summary['arches'][arch] = entry
    if not entry['gate_ok']:
        failed.append(arch)
summary['ok'] = not failed
(out / 'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
for arch, entry in sorted(summary['arches'].items()):
    if 'error' in entry:
        print(f'{arch}: FAIL ({entry["error"]})')
    else:
        print(f'{arch}: gate {"PASS" if entry["gate_ok"] else "FAIL"}, '
              f'{entry["code_objects"]} objects, {entry["kernels"]} kernels, '
              f'{entry["private_segment_kernels"]} with private segment '
              f'(worst {entry["worst_private_segment_bytes"]} B), '
              f'{entry["vgpr_ceiling_kernels"]} over VGPR ceiling, '
              f'{entry["pinned"]} pinned, {len(entry["regressions"])} regression(s)')
        for line in entry['regressions']:
            print('  regression: ' + line)
print(f'nightly archive: {out}/summary.json')
sys.exit(0 if summary['ok'] else 1)
PY
