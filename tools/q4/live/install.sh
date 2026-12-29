#!/bin/bash
# install.sh [ROOT]: builds the committed source from scratch, checks every kernel, and installs it as ROOT/<commit>. CPU only.
# Does not switch the live version: the last line shows the command for that.
set -euo pipefail
src=$(cd "$(dirname "$0")/../../.." && pwd); root=${1:-/srv/dev/opt/vegajet-qwen4}; c=$(git -C "$src" rev-parse --short=8 HEAD); d=$root/$c-swarm-ablit
[ -z "$(git -C "$src" status --porcelain)" ] || { echo "REFUSE: uncommitted changes in $src"; exit 1; }
[ ! -e "$d" ] || { echo "REFUSE: $d exists already"; exit 1; }
b=$(mktemp -d "${DEV_BULK:-/srv/dev-bulk}/builds/qwen4-install.XXXXXX"); trap 'rm -rf "$b"' EXIT
mkdir "$b/src" "$b/new"; git -C "$src" archive HEAD | tar -x -C "$b/src"
sh "$b/src/tools/q4/build_q4.sh" "$b/out"; sh "$b/src/tools/q4/build_serve.sh" "$b/out"
cp "$b"/out/*.co "$b"/out/vj_q4_serve "$b"/out/vj_q4_engine "$b"/out/test_q4_chat "$b/new/"
cp "$b"/src/tools/q4/live/{serve.sh,vegajet-qwen4,live_test.py} "$b/new/"; cp "$b/src/docs/models/QWEN4.md" "$b/new/README.md"
git -C "$src" archive --format=tar.gz -o "$b/new/source.tgz" HEAD; echo "$c" > "$b/new/COMMIT"
chmod 755 "$b/new/serve.sh" "$b/new/vegajet-qwen4" "$b/new/live_test.py"
( cd "$b/new" && sha256sum *.co vj_q4_serve vj_q4_engine serve.sh > live.sha256 )
mkdir -p "$root"; cp -r "$b/new" "$d.part"; mv "$d.part" "$d"
echo "INSTALLED: $d"; echo "make it live: ln -sfn $c-swarm-ablit $root/current (~/.local/bin/vegajet-qwen4 links to current/vegajet-qwen4)"
