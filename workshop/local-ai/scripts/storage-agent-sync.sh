#!/bin/bash
# storage-agent-sync.sh — write/refresh the "storage layout" block in every AI harness's global instructions,
# so Hermes, OMP, Claude Code, Codex, OpenCode and Gemini all place files by /etc/workstation/STORAGE.md.
# Idempotent: the block sits between markers and is replaced on every run. Run again after STORAGE.md changes.
set -euo pipefail
B='<!-- workstation-storage:begin -->'; E='<!-- workstation-storage:end -->'
read -r -d '' BLOCK <<'EOF' || true
<!-- workstation-storage:begin -->
## Storage layout of this PC (mandatory for every file you create)
This PC has dedicated drives per purpose. Before downloading, installing, cloning or saving anything larger than
a config file, read `/etc/workstation/STORAGE.md` (also `~/STORAGE.md`) and use its stable paths/env vars:
- AI models → `$AI_MODELS` = `/srv/ai/models/<family>/<model>-<quant>/` (download/convert first in `$AI_WORK` =
  `/srv/ai/work`, verify sha256, then move). Never put model files in home, a repo, `/data` or `/srv/dev`.
- Coding projects → `$DEV_PROJECTS` = `/srv/dev/projects/<name>`; toolchains → `/srv/dev/opt`; Docker and
  databases live on `/srv/dev` automatically. Build trees, caches, dumps, datasets → `$DEV_BULK` = `/srv/dev-bulk`.
- Everyday files and side projects → normal folders in `$HOME`; personal archive → `~/Archive`; games → `~/Games`.
- Never use raw `$MNT/<letter>` or `/dev/sdX` paths, never create folders on drive roots, never mount, format or
  repartition drives, never delete backups in `/srv/backup`. If a listed path does not exist yet, the migration
  is still running: follow the "Status" column in STORAGE.md and say which path you used.
<!-- workstation-storage:end -->
EOF
upsert() {  # file
  local f=$1; mkdir -p "$(dirname "$f")"; touch "$f"
  if grep -qF "$B" "$f"; then
    awk -v b="$B" -v e="$E" -v blk="$BLOCK" 'BEGIN{s=0} $0==b{print blk; s=1; next} $0==e{s=0; next} !s' "$f" > "$f.tmp" && mv "$f.tmp" "$f"
  else
    { [[ -s $f ]] && printf '\n'; printf '%s\n' "$BLOCK"; } >> "$f"
  fi
  echo "synced $f"
}
TARGETS=(
  "$HOME/.claude/CLAUDE.md"                 # Claude Code (global)
  "$HOME/.codex/AGENTS.md"                  # Codex CLI (global)
  "$HOME/.config/opencode/AGENTS.md"        # OpenCode (global)
  "$HOME/.omp/agent/AGENTS.md"              # OMP (oh-my-pi) agent rules
  "$HOME/.gemini/GEMINI.md"                 # Gemini CLI (global)
  "$HOME/.hermes/SOUL.md"                   # Hermes default profile
)
for p in "$HOME"/.hermes/profiles/*/; do TARGETS+=("${p}SOUL.md"); done   # every Hermes profile
for f in "${TARGETS[@]}"; do upsert "$f"; done
