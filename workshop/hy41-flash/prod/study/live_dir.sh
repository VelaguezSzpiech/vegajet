#!/bin/bash
# live_dir.sh   the folder that the launcher runs from, out of this tree and the last build
set -e; O=/srv/dev-bulk/builds/hy41/prod; S=/srv/dev/projects/hy41-flash/prod/src; L=$O/live; mkdir -p $L/mod $L/pmod; . /srv/dev-bulk/builds/hy41/merged/v1/merged_arm.sh; echo "$ARM" > $L/arm.txt
cp -f --remove-destination $S/tools/hy41_live/* $L/; cp -f --remove-destination $O/hy41_all $L/hy41_flash; cp -Lf --remove-destination $O/{one-base,k-attn,k-en3,k-walk,k-en3-rt,k-exp,k-one}.txt /srv/dev/projects/hy41-flash/current/unbound/overlay.so $L/
rsync -aL --delete $O/mod/ $L/mod/; rsync -aL --delete $O/pmod/ $L/pmod/
git -C $S rev-parse HEAD > $L/COMMIT; [ -z "$(git -C $S status --porcelain)" ] || echo "with changes that are not committed" >> $L/COMMIT
(cd $L && rm -rf __pycache__ live.sha256 && find . -type f ! -name live.sha256 -printf '%P\n' | sort | xargs sha256sum > live.sha256); $L/serve.sh check
