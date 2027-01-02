#!/bin/bash
# install.sh   prod/live, committed and checked, -> /srv/dev/opt/vegajet-hy41/COMMIT, link current, launcher in ~/.local/bin
set -e; O=/srv/dev-bulk/builds/hy41/prod; S=/srv/dev/projects/hy41-flash/prod/src; R=/srv/dev/opt/vegajet-hy41
[ "$(wc -l < $O/live/COMMIT)" = 1 ] || { echo "REFUSE: built from changes that are not committed"; exit 1; }
[ "$(cat $O/live/COMMIT)" = "$(git -C $S rev-parse HEAD)" ] || { echo "REFUSE: prod/live is not the last commit"; exit 1; }
c=$(cut -c1-8 $O/live/COMMIT); d=$R/$c; [ ! -e $d ] || { echo "REFUSE: $d is there already"; exit 1; }
mkdir -p $d; cp -a $O/live/. $d/; git -C $S archive --format=tgz -o $d/source.tgz HEAD
(cd $d && rm -rf __pycache__ live.sha256 && find . -type f ! -name live.sha256 -printf '%P\n' | sort | xargs sha256sum > live.sha256); $d/serve.sh check
ln -sfn $c $R/current; ln -sfn $R/current/vegajet-hy41 ~/.local/bin/vegajet-hy41; ls -la $R; ~/.local/bin/vegajet-hy41 --dry-run
