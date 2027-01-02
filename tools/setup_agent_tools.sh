#!/usr/bin/env bash
# Link VegaJet's skills and agent commands into a home folder. Existing files and links are never replaced.
# Usage: tools/setup_agent_tools.sh [--dry-run]
# Installs no service, starts nothing and needs no GPU.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
dry=0
case "${1:-}" in
  '') ;;
  --dry-run) dry=1 ;;
  *) sed -n '2,4s/^# //p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
new=0 same=0 kept=0
link() { # target, link path
  [ -e "$1" ] || { echo "missing in this checkout: $1" >&2; exit 1; }
  if [ "$(readlink -f "$2" 2>/dev/null || true)" = "$(readlink -f "$1")" ]; then same=$((same + 1)); return; fi
  if [ -e "$2" ] || [ -L "$2" ]; then echo "kept your own: $2"; kept=$((kept + 1)); return; fi
  echo "link $2"
  new=$((new + 1))
  [ "$dry" = 1 ] || { mkdir -p "$(dirname "$2")"; ln -s "$1" "$2"; }
}
for skill in "$repo"/.agents/skills/*/; do
  skill=${skill%/}
  link "$skill" "$HOME/.agents/skills/$(basename "$skill")"
  link "$skill" "$HOME/.claude/skills/$(basename "$skill")"
done
while read -r name path; do
  [ -z "$name" ] || link "$repo/$path" "$HOME/.local/bin/$name"
done <<'LIST'
vegajet-run vegajet-run
vj tools/vj/vj
swarm tools/swarm/swarm_cli.py
swarm-delegate tools/swarm/swarm_delegate.py
swarm-router tools/swarm/swarm_wave_router.py
ds41-delegate tools/swarm/ds41_delegate.py
hy41-delegate tools/swarm/hy41_delegate.py
qwen4-delegate tools/swarm/qwen4_delegate.py
nano-delegate tools/swarm/nano/nano-delegate
nano-fast tools/swarm/nano/fast/nano-fast
nano-fast-turbo tools/swarm/nano/fast/nano-fast
nano-loop .agents/skills/nano-loop/scripts/nano_loop.py
nano-vibe-worker .agents/skills/nano-swarm/scripts/nano_vibe_worker.py
nano-vibe-fast tools/swarm/vibe/nano-vibe-launcher
nano-vibe-fast-turbo tools/swarm/vibe/nano-vibe-launcher
pi-nano tools/swarm/nano/pi-nano
pi-swarm tools/swarm/nano/pi-swarm
pi-ds41 tools/swarm/pi-ds41
pi-hy41 tools/hy41/pi/pi-hy41
gpuq tools/gpuq/gpuq
gpuq-batch tools/gpuq/batch/gpuq_batch.py
gpuq-hyper tools/gpuq/hyper/hyper.py
gpuq-web tools/gpuq/web/gpuq-web
LIST
echo "$new new, $same already linked, $kept kept"
