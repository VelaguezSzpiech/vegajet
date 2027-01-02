---
name: curated-docs-hub
description: "Build or refresh a single documentation hub folder whose entries are live symlinks to source docs, with an index stating reading order, precedence and refresh checks."
---

# Curated documentation hub

Use when a user asks for "one folder" holding many docs, or when a synthesis golden file needs a stable entry point without creating divergent copies.

## Design rules
- Hub folder holds one real file per synthesis; every other entry is a **relative symlink** to the original (repo or notes tree). Copies create two versions that silently disagree.
- Keep source ownership: repo docs are edited/committed in the repo, never through the hub.
- If a synthesis file moves into the hub, leave a symlink at the old path so existing references still resolve; verify with `readlink -f`.
- Inside documents use **absolute** paths for hub links; relative links break when opened through the old alias.
- Name entries `<numbered-prefix>-<slug>.md` so grouping and reading order survive `ls`.
- Never include operating rules, credentials or model weights in the hub.

## Index contents
1. Entry point and what it replaces / does not replace.
2. Precedence order for conflicts: live system state > pinned commit/tag + code > raw run artifacts with their pass rule > dated notes/plans > background archives.
3. Table of entries: link name, purpose, live source path.
4. Caveat: links follow the current working tree, not cited commits; for pinned text use `git --no-optional-locks -C <repo> show <commit>:<path>`.
5. Refresh commands.

## Create / verify
```bash
hub=~/local-ai/docs/<hub-name>; mkdir -p "$hub"
# link relative so the hub survives same-machine moves
ln -s "$(realpath --relative-to="$hub" "$src")" "$hub/20-slug.md"
find "$hub" -maxdepth 1 -type l ! -exec test -e {} \; -print   # must print nothing
```
Verify after edits: entry count, zero broken links, table count, preserved source/citation counts, and a checksum of the synthesis file.

## Editing the synthesis
If the hashline edit tool misbehaves on a plain Markdown file (e.g. "path is required"), use a pathlib read -> assert anchors -> insert -> write-back, then assert the new layout and unchanged sections (register/tables/citations) in the same call. Prefer the native edit tool when it works.
