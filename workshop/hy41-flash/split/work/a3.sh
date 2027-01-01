#!/bin/bash
# a3.sh   After a change of split_in2 / split_norm2: modules, checks, into split7 (no card job may wait on it). Through ../../light.sh.
set -e; cd /srv/dev/projects/hy41-flash/split/src; L=/srv/dev-bulk/builds/hy41/line O=/srv/dev-bulk/builds/hy41/split7; bash ../work/ka.sh; cp $L/mod/vj_hy41_split_{in2,norm2}{,_log}.hsaco $O/mod/
(cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
