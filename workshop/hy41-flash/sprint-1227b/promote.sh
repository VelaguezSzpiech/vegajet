#!/bin/bash
# promote.sh  install the certified candidate beside 8c872fe2 and switch "current". Run only after full certification PASS. Rollback: ln -sfn 8c872fe2 /srv/dev/opt/vegajet-hy41/current
set -e; R=/srv/dev/opt/vegajet-hy41; C=/srv/dev-bulk/builds/hy41/s1227b/spd/live-candidate; S=/srv/dev/projects/hy41-flash/spd/src; d=$R/bab54646
[ "$(cat $C/COMMIT)" = "$(git -C $S rev-parse bab54646)" ] && (cd $C && sha256sum -c --quiet live.sha256) || { echo "REFUSE: candidate folder is not the certified one"; exit 1; }
[ ! -e $d ] || { echo "REFUSE: $d exists"; exit 1; }
mkdir $d; cp -a $C/. $d/; cp -f $R/8c872fe2/serve.sh $d/serve.sh; rm -f $d/cert_watch.py; git -C $S archive --format=tgz -o $d/source.tgz bab54646
(cd $d && rm -rf __pycache__ live.sha256 && find . -type f ! -name live.sha256 -printf '%P\n' | sort | xargs sha256sum > live.sha256); $d/serve.sh check
ln -sfn bab54646 $R/current; ls -l $R; vegajet-hy41 --dry-run
