#!/bin/bash
# backup.sh            save to Git, then back up histories, tools, notes and installed engines (no models)
# backup.sh check      verify the repository and restore a sample into an empty folder
# Target until /srv/backup exists: a folder on the INTENSO drive, a different physical disk than the originals.
# The key lies beside the repository on purpose: this guards against a dead disk or a deletion, not against a thief. A copy is in ~/.config/vegajet-backup.
set -euo pipefail
export RESTIC_REPOSITORY=${VEGAJET_BACKUP:-/srv/ai/hot/LocalAI/vegajet-backup/repo}
top=$(dirname "$RESTIC_REPOSITORY"); export RESTIC_PASSWORD_FILE=$top/key.txt
REAL_HOME=${REAL_HOME:-$([ -d $HOME/.agents ] && echo $HOME || echo "$HOME")}
P=/srv/dev/projects; GITS=($P/hy41-flash/main/.git $P/hy41-flash/gate/.git $P/hy41-flash/unbound/src/.git $P/vegajet-m5n/.git $P/ds41-iq1m/main/src/.git
  $P/ds41-iq1m/main/work/srcv3/.git $P/vegajet-v011-integration/git $P/vegajet-public-release/.git $P/torchspec-vegajet/.git $P/vegajet-spine/.git
  /srv/dev-bulk/vj-ds41-swarm/repo/.git "$REAL_HOME/src/vegajet/.git")
REST=($P/hy41-flash $P/qwen4-race $P/ds41-iq1m $P/irongate $P/gpuq-web $P/gpuq-coordinator $P/gpuq-batch $P/gpuq-hyper $P/gpuq-noreset $P/gpu-broker $P/mi50-diagnostics
  $P/agent-reboot $P/vegajet-universal $P/vegajet-ops $P/vegajet-audit-20261228 $P/vegajet-agent-docs $P/torchspec-vegajet $P/vegajet-spine
  /srv/dev-bulk/irongate /srv/dev-bulk/vj-ds41-swarm/live_ds41
  /srv/dev-bulk/builds/m5n/{HANDOFF.md,TRIALS.md,nano} /srv/dev-bulk/builds/m5n/release/{src,work}
  /srv/dev/opt/vegajet-{hy41,qwen4,qwen4exp,universal} "$REAL_HOME/.agents" "$REAL_HOME/.claude/projects/-srv-ai/memory" /etc/workstation /usr/local/sbin /usr/local/bin)   # one root-only file, gpuq-hold-recover, cannot be read and is skipped
have() { for x in "$@"; do if [ -e "$x" ]; then readlink -f "$x"; else echo "missing, skipped: $x" >&2; fi; done; }
if [ "${1:-}" = check ]; then
  restic check --read-data-subset=20%
  out=$(mktemp -d); echo "restore into $out"
  restic restore latest --tag git --target "$out" --include "$(readlink -f $P/hy41-flash/main/.git)"; restic restore latest --tag files --target "$out" --include "$(readlink -f $P/irongate)"
  g=$out$(readlink -f $P/hy41-flash/main/.git); git -C "$g" fsck --connectivity-only --no-dangling 2>&1 | tail -3
  [ "$(git -C "$g" rev-parse hy41/prod)" = "$(git -C $P/hy41-flash/main rev-parse hy41/prod)" ] && echo "GIT OK: same newest commit"
  diff -r --no-dereference -x __pycache__ "$out$(readlink -f $P/irongate)" "$(readlink -f $P/irongate)" && echo "IRONGATE OK: identical"
  exit
fi
python3 -B "$(dirname "$(readlink -f "$0")")/save.py"
if [ ! -e "$RESTIC_REPOSITORY/config" ]; then
  mkdir -p "$top" "$HOME/.config/vegajet-backup"; umask 077; [ -e "$RESTIC_PASSWORD_FILE" ] || head -c 24 /dev/urandom | base64 > "$RESTIC_PASSWORD_FILE"
  cp "$RESTIC_PASSWORD_FILE" "$HOME/.config/vegajet-backup/key.txt"; restic init
fi
free=$(df --output=avail -BG "$top" | tail -1 | tr -dc 0-9); [ "$free" -ge 12 ] || { echo "only $free GB free on the backup drive"; exit 3; }
mapfile -t g < <(have "${GITS[@]}"); mapfile -t r < <(have "${REST[@]}")
nice restic backup --quiet --tag git "${g[@]}"
nice restic backup --quiet --tag files --exclude-larger-than 64M --exclude __pycache__ --exclude .venv --exclude node_modules --exclude '*.o' --exclude '*.a' --exclude 'CMakeFiles' \
  --exclude '*.safetensors' --exclude '*.gguf' --exclude '*.bin' --exclude '*.npy' --exclude '*.f32' --exclude '/srv/dev-bulk/irongate/traces' "${r[@]}" || [ $? = 3 ]
restic snapshots --compact; du -sh "$RESTIC_REPOSITORY"; df -h "$top" | tail -1
